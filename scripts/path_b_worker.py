"""Isolated replay, synchronized latency and structured errors for Path B."""
import math
import subprocess
import sys
import time
from pathlib import Path
from zipfile import ZipFile

import path_b_common as c
import streaming_memory_worker as frozen


def hardware(mode):
    import torch
    import transformers
    c.require(torch.cuda.device_count() == 1, "Expected exactly one CUDA GPU")
    gpu = torch.cuda.get_device_properties(0)
    mib = gpu.total_memory / 2**20
    c.check_device(mode, gpu.name, mib)
    with ZipFile(c.BASE/"run.zip") as z:
        import json
        pin = json.loads(z.read("run/preflight.json"))["hardware"]
    for name, want in pin["source_sha256"].items():
        src = Path(transformers.__file__).parent/name
        c.require(c.digest(src.read_bytes().replace(b"\r\n", b"\n")) == want, str(src))
    for k, v in (("torch", torch.__version__), ("transformers", transformers.__version__),
                 ("cuda", torch.version.cuda)):
        c.require(pin[k] == v, f"Runtime differs: {k}")
    driver = subprocess.check_output(["nvidia-smi", "--query-gpu=driver_version",
                                      "--format=csv,noheader"], text=True, timeout=4).splitlines()
    return dict(pin, gpu=gpu.name, total_MiB=mib, driver=driver, allocator=c.allocator(),
                uuid=str(getattr(gpu, "uuid", "unknown")))


class TokenClock:
    """The frozen token hook calls append immediately after greedy selection."""
    def __init__(self, sync, now=time.perf_counter):
        self.sync, self.now = sync, now
        self.tokens = []

    def stamp(self):
        self.sync()
        return self.now()

    def append(self, token):
        if not self.tokens:
            self.first = self.stamp()
        self.last = self.now()  # int(indices[0]) has already materialized the token
        self.tokens.append(token)

    def finish(self, arrival, qa):
        end = self.stamp()
        c.require(self.tokens and arrival <= qa <= self.first <= self.last <= end, "Bad token clock")
        return timing(arrival, qa, self.first, self.last, end, len(self.tokens))


def timing(arrival, qa, first, last, end, n):
    return dict(stream_ttft_ms=1000*(first-arrival), qa_ttft_ms=1000*(first-qa),
                answer_ms=1000*(end-arrival), decode_s=last-first if n > 1 else 0,
                decode_tps=(n-1)/(last-first) if n > 1 else None)


def latency(torch, job):
    import numpy as np
    from profile_streaming_gate0 import install_fifo
    from run_siglip_vision_diagnostic import limit_visual_logits
    model, processor = frozen.load_backbone(torch, job)
    install_fifo(model, torch)
    if job["arm"] == "all":
        limit_visual_logits(model)
    data = np.load(job["frames_path"], mmap_mode="r", allow_pickle=False)
    clock = TokenClock(torch.cuda.synchronize)
    frozen.capture_tokens(model, clock)
    for prompt, (_, length) in zip(job["prompts"], job["schedule"], strict=True):
        c.require(len(processor.tokenizer(prompt).input_ids) == length, "Prompt drift")

    def encode(start, stop):
        model.encode_video_chunk(torch.from_numpy(data[start:stop].copy()))
        model.predict_and_compress()

    def answer(i):
        clock.tokens.clear()
        return model.question_answering(dict(prompt=job["prompts"][i], question=job["questions"][i]),
                                        max_new_tokens=16)

    with frozen.use_fused_sdpa():
        model.encode_init_prompt()
        encode(0, 16)
        answer(0)
        torch.cuda.synchronize()
        model.clear_cache()
        model.encode_init_prompt()
        c.require(model.visual_start_idx == job["prefix"], "Prefix drift")
        cursor, rows = 0, []
        start = clock.stamp()
        for i, (cutoff, _) in enumerate(job["schedule"]):
            stop = math.ceil(cutoff/2)
            count = stop-cursor
            arrival = clock.stamp()
            while cursor < stop:
                end = min(cursor+16, stop)
                encode(cursor, end)
                cursor = end
            qa = clock.stamp()
            text = answer(i)
            metrics = clock.finish(arrival, qa)
            choice = text.strip().split(")", 1)
            rows.append(dict(question=i, frames=count, tokens=clock.tokens.copy(),
                             choice=choice[0][-1:] if len(choice) > 1 else None, **metrics))
        wall = clock.stamp()-start
    return dict(status="ok", answers=rows, replay_s=wall, frames_s=cursor/wall, answers_s=len(rows)/wall)


def guarded(torch, operation):
    try:
        return operation()
    except torch.cuda.OutOfMemoryError as exc:
        return dict(status="OOM", error=str(exc),
                    peak_allocated_MiB=torch.cuda.max_memory_allocated()/2**20,
                    peak_reserved_MiB=torch.cuda.max_memory_reserved()/2**20)
    except ValueError as exc:
        if str(exc) != c.GUARD:
            raise
        return dict(status="guard", error=str(exc))


def mock(job):
    if job["sample"] == 245 and job["arm"] == "native":
        return dict(status="OOM", error="SIMULATED CUDA OOM", peak_allocated_MiB=23000,
                    peak_reserved_MiB=23500)
    rows, prev, chunks = [], 0, []
    for i, (cutoff, _) in enumerate(job["schedule"]):
        end = math.ceil(cutoff/2)
        rows.append(dict(question=i, tokens=[32, 8], choice="A", frames=end-prev,
                         **timing(0, .1, .2, .3, .4, 2)))
        while prev < end:
            stop = min(prev+job["frames"], end)
            chunks.append([i, prev, stop])
            prev = stop
    if job["mode"] == "latency":
        return dict(status="ok", answers=rows, replay_s=2.1, frames_s=prev/2.1, answers_s=len(rows)/2.1)
    peak = job["predicted_peak_MiB"]+1
    stages = {k: dict(peak_allocated_MiB=v+1, peak_reserved_MiB=peak+100)
              for k, v in job["stages_MiB"].items()} if job["mode"] == "attribution" else {}
    return dict(status="ok", answers=rows, chunks=chunks, tensor_sha256="0"*64, stages=stages,
                peak_allocated_MiB=peak, peak_reserved_MiB=peak+100,
                peak_rope=dict(peak_allocated_MiB=peak))


if __name__ == "__main__":
    source, target = map(Path, sys.argv[1:])
    j = c.read(source)
    if j["dry"]:
        result = mock(j)
    else:
        import torch
        c.require(hardware(j["run_mode"]) == j["hardware"], "Changed hardware")
        with torch.inference_mode():
            operation = latency if j["mode"] == "latency" else frozen.replay
            result = guarded(torch, lambda: operation(torch, j))
    c.write(target, dict(result, cell=j["cell"], mode=j["mode"], job_sha=c.fingerprint(j)))
