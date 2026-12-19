"""G2: run each allocator arm or guard replicate in its own child process."""

import gc
import subprocess
import traceback
from contextlib import nullcontext
from unittest.mock import patch

import path_c_common as pc
import streaming_memory_worker as worker


def guard(torch, j):
    from inference.llavaov_hermes import LlavaOneVision_Hermes as Model

    events = []
    original = Model._share_qwen2_rope_tables

    def snapshot(rotaries, tag):
        stream = torch.cuda.current_stream()
        event = {"when": tag, "stream": stream.cuda_stream, "ready": stream.query()}
        torch.cuda.synchronize()
        event["synchronized"] = stream.query()
        for name in ("cos_cached", "sin_cached"):
            arrays = [getattr(r, name) for r in rotaries]
            ref = arrays[0]
            assert ref.dtype in (torch.float16, torch.bfloat16)

            def ranks(x):
                v = x.detach().cpu().contiguous().view(torch.int16).int()
                return torch.where(v < 0, -32768 - v, v)

            a = ranks(ref)
            event[name] = {
                "sha256": [
                    pc.digest(
                        x.detach()
                        .cpu()
                        .contiguous()
                        .view(torch.uint8)
                        .numpy()
                        .tobytes()
                    )
                    for x in arrays
                ],
                "dtype": str(ref.dtype),
                "shape": list(ref.shape),
                "ptrs": [x.data_ptr() for x in arrays],
                "max_ulp": [
                    int((ranks(x) - a).abs().max()) if x.shape == ref.shape else None
                    for x in arrays
                ],
            }
        events.append(event)

    def share(self):
        layers = self.language_model.model.layers
        snapshot([l.self_attn.rotary_emb for l in layers], "before_sharing")
        original(self)
        rotary = layers[0].self_attn.rotary_emb
        grow = rotary._set_cos_sin_cache

        def wrapped(*a, **kw):
            out = grow(*a, **kw)
            snapshot([l.self_attn.rotary_emb for l in layers], "after_growth")
            return out

        rotary._set_cos_sin_cache = wrapped

    with patch.object(Model, "_share_qwen2_rope_tables", share):
        try:
            candidate = worker.replay(torch, j)
        except ValueError as exc:
            if "Shared RoPE requires identical" not in str(exc):
                raise
            candidate = {"status": "guard", "error": str(exc)}
    gc.collect()
    torch.cuda.empty_cache()
    fallback = worker.replay(torch, dict(j, arm="capture"))
    # Compare against the independently recorded successful C2 lean receipt on a guard.
    reference = candidate.get("answers")
    if reference is None:
        import json
        import zipfile

        archive = next((pc.ROOT / "evidence/archives").rglob("path_c2_untargeted.zip"))
        with zipfile.ZipFile(archive) as z:
            names = [
                n
                for n in z.namelist()
                if j["source"] + "-lean/" in n
                and "/attempt" in n
                and n.endswith(".json")
            ]
            for n in names:
                r = json.loads(z.read(n))
                if r.get("status") == "ok":
                    reference = r["answers"]
                    break
    return {
        "status": candidate["status"],
        "candidate": candidate,
        "events": events,
        "fallback": fallback["answers"],
        "reference": reference,
        "parity": None if reference is None else reference == fallback["answers"],
    }


def run(j):
    import torch
    from path_c_c3_worker import track_stage_at_oom
    from torch.utils._python_dispatch import TorchDispatchMode

    # mem_get_info initializes CUDA. Use an independent process for the pre-init baseline.
    assert not torch.cuda.is_initialized()
    pre = subprocess.check_output(
        [
            "nvidia-smi",
            "--query-gpu=uuid,memory.free,memory.total",
            "--format=csv,noheader,nounits",
        ],
        text=True,
    )
    torch.cuda.init()
    cuda = torch.cuda
    info = {"before_init_smi_mib": pre, "after_init": cuda.mem_get_info()}
    pc.check_runtime_env("c3")
    if "source" in j:
        with torch.inference_mode():
            return guard(torch, j)
    total = cuda.get_device_properties(0).total_memory
    for limit in (2, 16, 24, j["cap"]):
        fraction = limit * 2**30 / total if limit else 1.0
        if fraction > 1:
            raise ValueError("Use a device with at least 24 GiB")
        cuda.set_per_process_memory_fraction(fraction)
        info[f"cap_{limit or 'none'}"] = cuda.mem_get_info()
    info["effective"] = cuda.mem_get_info()
    state = {"stage": "setup"}
    records = []
    peak = 0

    def capture(reason, op):
        stats = cuda.memory_stats()
        snap = cuda.memory._snapshot()
        failure = next(
            (e for e in reversed(snap["device_traces"][0]) if e["action"] == "oom"), {}
        )
        request = failure.get("size")
        stream = failure.get("stream", cuda.current_stream().cuda_stream)
        blocks = [
            b["size"]
            for seg in snap["segments"]
            if seg["stream"] == stream
            and (
                not request
                or seg["segment_type"] == ("large" if request > 2**20 else "small")
            )
            and not any(seg.get("segment_pool_id", (0, 0)))
            for b in seg["blocks"]
            if b["state"] == "inactive"
        ]
        records.append(
            {
                "reason": reason,
                "operator": op,
                "stage": state["stage"],
                "free_total": cuda.mem_get_info(),
                "stats": {
                    k: v
                    for k, v in stats.items()
                    if k.startswith(
                        (
                            "requested_bytes.",
                            "allocated_bytes.",
                            "active_bytes.",
                            "reserved_bytes.",
                            "inactive_split_bytes.",
                            "num_alloc_retries",
                        )
                    )
                },
                "failed_bytes": request,
                "largest_inactive_same_stream_pool": max(blocks, default=0),
                "failure": failure,
                "segments": [
                    {k: v for k, v in seg.items() if k not in ("frames", "blocks")}
                    | {
                        "blocks": [
                            {k: v for k, v in block.items() if k != "frames"}
                            for block in seg["blocks"]
                        ]
                    }
                    for seg in snap["segments"]
                ],
            }
        )

    class Events(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            nonlocal peak
            try:
                out = func(*args, **(kwargs or {}))
            except torch.OutOfMemoryError:
                capture("oom", str(func))
                raise
            now = cuda.max_memory_allocated()
            if now > peak and "warmup" in info:
                peak = now
                capture("new_peak_after_op", str(func))
            return out

    reset = cuda.reset_peak_memory_stats

    def warm(*a, **kw):
        info["warmup"] = cuda.mem_get_info()
        return reset(*a, **kw)

    if j["hooks"]:
        cuda.memory._record_memory_history(max_entries=20000)
    with (
        torch.inference_mode(),
        patch.object(cuda, "reset_peak_memory_stats", warm),
        track_stage_at_oom(state) if j["hooks"] else nullcontext(),
        Events() if j["hooks"] else nullcontext(),
    ):
        try:
            out = worker.replay(torch, j)
        except torch.OutOfMemoryError:
            if j["hooks"] and not any(e["reason"] == "oom" for e in records):
                capture("outside_dispatch", None)
            out = {
                "status": "oom",
                "stage": state["stage"],
                "trace": traceback.format_exc(),
                "peak_allocated_MiB": cuda.max_memory_allocated() / 2**20,
            }
    return dict(
        out, events=records, info=info, allocator=j["allocator"], hooks=j["hooks"]
    )


if __name__ == "__main__":
    from part3_g1_timing_causality import main

    main("g2")
