"""Isolated CUDA worker. The coordinator imports no CUDA libraries."""

import hashlib
import inspect
import json
import sys
import textwrap
from contextlib import contextmanager
from functools import wraps
from math import ceil
from pathlib import Path
from types import MethodType

from streaming_memory_model import ARMS, MIB, STAGES, prompt_text


def write_json(path, value):
    path = Path(path)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n",
                         encoding="utf-8")
    temporary.replace(path)


def use_fused_sdpa():
    from torch.nn.attention import SDPBackend, sdpa_kernel
    return sdpa_kernel([SDPBackend.FLASH_ATTENTION, SDPBackend.EFFICIENT_ATTENTION])


def hardware(torch):
    import subprocess
    import transformers

    if torch.cuda.device_count() != 1:
        raise ValueError("Expected exactly one visible CUDA GPU")
    device = torch.cuda.get_device_properties(0)
    try:
        driver = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
            text=True, stderr=subprocess.DEVNULL).splitlines()
    except (OSError, subprocess.CalledProcessError):
        path = Path("/proc/driver/nvidia/version")
        driver = path.read_text().splitlines() if path.is_file() else []
    checks = {
        "models/qwen2/modeling_qwen2.py": "88098010cc478561c667026fbb693b99712a3b04c0b1176bc6d270102f6ea805",
        "models/qwen2/configuration_qwen2.py": "ea02472b5612467a8fb9ae87a6f0546b4e5f73335cbcc0ffeeac644a96791e0c",
        "models/siglip/modeling_siglip.py": "5b5f8a7d17c04a5dd56a5e05949f32e989536e416afc64a7819aea5011412061",
        "models/llava_onevision/modeling_llava_onevision.py":
            "03e45399d4abc0f6821bc21b326eca8827337d5c3cc80cb02e580f4313f9c7d8",
    }
    for path, expected in checks.items():
        source = Path(transformers.__file__).parent / path
        if hashlib.sha256(source.read_bytes().replace(b"\r\n", b"\n")).hexdigest() != expected:
            raise ValueError(f"Pinned Transformers source differs: {path}")
    result = dict(gpu=torch.cuda.get_device_name(0), total_MiB=device.total_memory / MIB,
                  torch=str(torch.__version__), cuda=torch.version.cuda,
                  transformers=transformers.__version__, source_sha256=checks, driver=driver)
    if (result["total_MiB"] < 24000
            or (result["torch"], result["cuda"], result["transformers"])
            != ("2.10.0+cu128", "12.8", "4.45.0.dev0")):
        raise ValueError(f"Unexpected GPU/runtime: {result}")
    return result


def load_backbone(torch, job):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from inference.llavaov_hermes import load_model

    _, capture, share = ARMS[job["arm"]]
    model, processor = load_model(job["checkpoint"], kv_size=job["budget"],
                                  vision_capture_pre_norm=capture, share_rope_tables=share)
    config = model.language_model.config
    if ({p.device for p in model.parameters()} != {torch.device("cuda:0")}
            or model.dtype != torch.float16 or config._attn_implementation != "sdpa"
            or model.vision_tower.config._attn_implementation != "sdpa"
            or config.max_position_embeddings != 32768):
        raise ValueError("Expected pinned, fully resident FP16 and SDPA")
    language = model.language_model.model
    update_mask = language._update_causal_mask

    @wraps(update_mask)
    def aligned_mask(*args, **kwargs):
        return align_mask_storage(update_mask(*args, **kwargs))

    language._update_causal_mask = aligned_mask
    return model, processor


def align_mask_storage(mask):
    # Efficient SDPA requires aligned bias strides. Tail columns stay outside the view.
    if mask is None or mask.ndim != 4 or mask.stride(-2) % 8 == 0:
        return mask
    width = mask.shape[-1]
    backing = mask.new_empty((*mask.shape[:-1], ((width + 7) // 8) * 8))
    view = backing[..., :width]
    view.copy_(mask)
    return view


def capture_tokens(model, tokens):
    # Instrument only the existing greedy selection point.
    original = inspect.unwrap(model.question_answering)
    source = textwrap.dedent(inspect.getsource(original))
    source = source[source.index("def question_answering("):]
    anchor = "        output_ids.append(token)\n"
    if source.count(anchor) != 1:
        raise ValueError("Pinned greedy token selection point changed")
    source = source.replace(anchor, anchor + "        record_token(token)\n")
    scope = dict(original.__globals__, record_token=tokens.append)
    exec(compile(source, "<memory parity instrumentation>", "exec"), scope)
    model.question_answering = MethodType(scope["question_answering"], model)


class StageRecorder:
    def __init__(self, torch, model):
        self.cuda = torch.cuda
        self.rotaries = list(dict.fromkeys(layer.self_attn.rotary_emb for
                                          layer in model.language_model.model.layers))
        self.rows = {}
        self.stage = None
        self.location = None
        self.rope_trace = None
        for rotary in self.rotaries:
            grow = rotary._set_cos_sin_cache

            @wraps(grow)
            def record_growth(*args, grow=grow, **kwargs):
                if self.stage is None and self.rope_trace is None:
                    return grow(*args, **kwargs)
                mark = self.mark if self.stage is not None else self.mark_replay
                rows = self.rope_rows()
                mark()
                result = grow(*args, **kwargs)
                if self.stage is not None:
                    self.mark()
                else:
                    self.mark_replay(rows)
                return result

            rotary._set_cos_sin_cache = record_growth

    def rope_rows(self):
        return [module.cos_cached.shape[0] for module in self.rotaries]

    def mark_replay(self, previous_rows=None):
        peak = self.cuda.max_memory_allocated() / MIB
        if peak > self.rope_trace["peak_allocated_MiB"]:
            rows = self.rope_rows()
            self.rope_trace = dict(peak_allocated_MiB=peak, location=self.location,
                                   rope_rows_before=previous_rows or rows, rope_rows_after=rows,
                                   rope_rows_at_peak=rows if previous_rows in (None, rows) else None)

    def mark(self):
        self.cuda.synchronize()
        old_rows = self.before
        self.before = self.rope_rows()
        peak = self.cuda.max_memory_allocated() / MIB
        reserved = self.cuda.max_memory_reserved() / MIB
        previous = self.rows.get(self.stage)
        if previous is None or peak > previous["peak_allocated_MiB"]:
            self.rows[self.stage] = dict(peak_allocated_MiB=peak, peak_reserved_MiB=reserved,
                                         location=self.location,
                                         rope_rows_before=old_rows, rope_rows_after=self.before,
                                         rope_rows_at_peak=self.before if old_rows == self.before else None)
        elif reserved > previous["peak_reserved_MiB"]:
            previous["peak_reserved_MiB"] = reserved
        self.cuda.reset_peak_memory_stats()

    def call(self, stage, operation, *args, **kwargs):
        self.cuda.synchronize()
        self.cuda.reset_peak_memory_stats()
        self.stage, self.before = stage, self.rope_rows()
        try:
            return operation(*args, **kwargs)
        finally:
            self.mark()
            self.stage = None


def replay(torch, job):
    import numpy as np

    from profile_streaming_gate0 import install_fifo
    from run_siglip_vision_diagnostic import limit_visual_logits

    model, processor = load_backbone(torch, job)
    cap = job["frames"]
    logits, capture, _ = ARMS[job["arm"]]
    frames = np.load(job["frames_path"], mmap_mode="r", allow_pickle=False)
    if len(frames) < 16:
        raise ValueError("A real full-chunk tensor gate requires 16 staged frames")
    first_chunk = torch.from_numpy(frames[:16].copy()).permute(0, 3, 1, 2)
    pixels = processor.video_processor(first_chunk, return_tensors="pt").pixel_values_videos
    pixels = pixels.to(model.device, model.dtype)
    # Use the same real tensor gate on every arm, then release its temporary data.
    with use_fused_sdpa():
        gate = model.validate_vision_capture_pre_norm(pixels)
    tensor_sha256 = hashlib.sha256(gate.cpu().numpy().tobytes()).hexdigest()
    del gate, pixels, first_chunk
    install_fifo(model, torch)
    if logits:
        limit_visual_logits(model)
    tokens = []
    capture_tokens(model, tokens)
    phase = None
    qa_forward_count = 0

    def encode(start, stop):
        model.encode_video_chunk(torch.from_numpy(frames[start:stop].copy()))

    def answer(index):
        nonlocal phase, qa_forward_count
        tokens.clear()
        qa_forward_count = 0
        phase = "qa"
        ids = processor.tokenizer(job["prompts"][index]).input_ids
        if len(ids) != job["schedule"][index][1]:
            raise ValueError("Tokenizer schedule differs")
        text = model.question_answering(
            dict(prompt=job["prompts"][index], question=job["questions"][index]), max_new_tokens=16)
        phase = None
        text = text.strip()
        clipping = text.find(")")
        choice = text[clipping - 1] if clipping > 0 else None
        return dict(question=index, tokens=list(tokens), choice=choice)

    with use_fused_sdpa():
        model.encode_init_prompt()
        encode(0, cap)
        model.predict_and_compress()
        answer(0)
        if model.visual_start_idx != job["prefix"]:
            raise ValueError("Model prompt length differs from frozen predictor")
        model.clear_cache()
        recorder = StageRecorder(torch, model) if job["mode"] in ("attribution", "lean") else None
        attributed = job["mode"] == "attribution"
        if attributed:
            for module, stage, attr in ((model.vision_tower, "vision_tower", "forward"),
                                        (model.multi_modal_projector, "projector_pool", "forward"),
                                        (model, "projector_pool", "apply_pooling"),
                                        (model, "compression", "predict_and_compress")):
                original = getattr(module, attr)
                setattr(module, attr, wraps(original)(
                    lambda *a, original=original, stage=stage, **kw:
                    recorder.call(stage, original, *a, **kw)))
            original_forward = model.language_model.forward

            @wraps(original_forward)
            def measure_forward(*args, **kwargs):
                nonlocal qa_forward_count
                if phase == "chunk":
                    stage = "chunk_prefill"
                elif phase == "qa":
                    stage = "qa_prefill" if qa_forward_count == 0 else "qa_decode"
                    qa_forward_count += 1
                else:
                    return original_forward(*args, **kwargs)
                return recorder.call(stage, original_forward, *args, **kwargs)

            model.language_model.forward = measure_forward
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        if recorder and not attributed:
            recorder.rope_trace = dict(peak_allocated_MiB=-1)
        model.encode_init_prompt()
        answers, chunks = [], []
        cursor = 0
        for qi, (cutoff, _) in enumerate(job["schedule"]):
            stop = ceil(cutoff / 2)
            while cursor < stop:
                end = min(cursor + cap, stop)
                if recorder:
                    recorder.location = [qi, cursor, end]
                phase = "chunk"
                encode(cursor, end)
                phase = None
                positions = model._position_ids_cache
                before_lasts = torch.stack([p[-1] for p in positions]).tolist()
                before_slots = [p.numel() for p in positions]
                model.predict_and_compress()
                positions = model._position_ids_cache
                after_slots = [p.numel() for p in positions]
                lasts = torch.stack([p[-1] for p in positions]).tolist()
                if any(after != min(before, job["prefix"] + job["budget"])
                       for before, after in zip(before_slots, after_slots, strict=True)):
                    raise ValueError("Unexpected FIFO slot count")
                chunks.append([qi, cursor, end, before_slots, after_slots, before_lasts, lasts])
                if recorder and not attributed:
                    recorder.mark_replay()
                cursor = end
            if recorder:
                recorder.location = [qi, None, None]
            answers.append(answer(qi))
            if recorder and not attributed:
                recorder.mark_replay()
        torch.cuda.synchronize()
        allocated = torch.cuda.max_memory_allocated() / MIB
        reserved = torch.cuda.max_memory_reserved() / MIB
        stages = recorder.rows if attributed else {}
        if attributed:
            # EOS can legitimately produce no decode forward on an individual question.
            if set(stages) != set(STAGES):
                raise ValueError(f"Missing anchor or sweep stage: {set(STAGES) - set(stages)}")
            allocated = max(row["peak_allocated_MiB"] for row in stages.values())
            reserved = max(row["peak_reserved_MiB"] for row in stages.values())
        peak_rope = (stages[max(stages, key=lambda stage: stages[stage]["peak_allocated_MiB"])]
                     if attributed else recorder.rope_trace)
        return dict(status="ok", cell=job["cell"], mode=job["mode"], answers=answers, chunks=chunks,
                    tensor_sha256=tensor_sha256, peak_allocated_MiB=allocated,
                    peak_reserved_MiB=reserved, stages=stages, dtype=str(model.dtype),
                    peak_rope=peak_rope,
                    llm_backend=model.language_model.config._attn_implementation,
                    vision_backend=model.vision_tower.config._attn_implementation)


def probe(torch, job):
    """Compare ranges with identical 11-frame-equivalent inputs and short/long K/V."""
    from profile_streaming_gate0 import install_fifo

    model, processor = load_backbone(torch, job)
    hermes_scorer = model.pseudo_forward
    rows = []
    for length in (4013, 50013):
        c = model.language_model.config
        model.kv_size = length - 13

        def initialize():
            model.clear_cache()
            shape = (1, c.num_key_value_heads, length, c.hidden_size // c.num_attention_heads)
            model.kv_cache = [(torch.zeros(shape, device="cuda", dtype=torch.float16),
                               torch.zeros(shape, device="cuda", dtype=torch.float16))
                              for _ in range(c.num_hidden_layers)]
            model.visual_start_idx = 13
            model._position_ids_cache = [torch.arange(length, device="cuda")
                                         for _ in range(c.num_hidden_layers)]

        initialize()
        x = torch.zeros((1, 2156, c.hidden_size), dtype=torch.float16, device="cuda")
        p = torch.arange(length, length + 2156, device="cuda")[None, :]
        model._set_rotary_required_len(length + 2156)

        def prefill():
            return model.language_model(inputs_embeds=x, past_key_values=model.kv_cache,
                                        position_ids=p, use_cache=True, return_dict=True)

        def measure(name, operation):
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            entry = torch.cuda.memory_allocated()
            with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                                                    torch.profiler.ProfilerActivity.CUDA],
                                        profile_memory=True) as profile:
                result = operation()
                torch.cuda.synchronize()
            ops = profile.key_averages()
            kernels = sorted({event.name for event in profile.events() if
                              any(key in event.name.lower() for key in
                                  ("attention", "softmax", "fmha", "cutlass", "sdp"))})
            rows.append(dict(slots=length, stage=name, entry_MiB=entry / MIB,
                             peak_allocated_MiB=torch.cuda.max_memory_allocated() / MIB,
                             peak_reserved_MiB=torch.cuda.max_memory_reserved() / MIB,
                             kernels=kernels,
                             allocations=[dict(op=event.key, bytes=event.self_device_memory_usage)
                                          for event in ops if event.self_device_memory_usage > 0],
                             allocation_events=[
                                 [event.time_range.start, event.self_device_memory_usage]
                                 for event in profile.events()
                                 if event.name == "[memory]" and event.self_device_memory_usage
                             ]))
            write_json(job["partial"], rows)
            return result

        with use_fused_sdpa():
            if length == 4013:
                prefill()
            result = measure("visual_prefill", prefill)
            model.kv_cache = result.past_key_values
            del result
            model._append_position_ids([length] * c.num_hidden_layers, 2156)
            pruning = model.prune_kv_cache_by_attention
            shrink = model.apply_kv_cache_pruning_strict
            pending = []
            # Retain the real attention lists at the scorer/pruner boundary.
            model.prune_kv_cache_by_attention = lambda *a, **kw: pending.append((a, kw))
            model.apply_kv_cache_pruning_strict = lambda chosen: None
            try:
                local, global_ = job["probe_prompts"]
                expected = [65, 63, 128]
                counts = [len(processor.tokenizer(q).input_ids)
                          for q in (local, global_, local + "; " + global_)]
                if counts != expected:
                    raise ValueError(f"Archived scorer prompts differ: {counts}")
                measure("hermes_scoring", lambda: hermes_scorer(local, global_))
            finally:
                model.prune_kv_cache_by_attention = pruning
                model.apply_kv_cache_pruning_strict = shrink
            score_args, score_kwargs = pending.pop()
            rows[-1]["score_tensor_shapes"] = [[list(tensor.shape) for tensor in tensors]
                                               for tensors in score_args]
            write_json(job["partial"], rows)
            def prune():
                shrink(pruning(*score_args, **score_kwargs))
            measure("hermes_pruning", prune)
            del score_args, score_kwargs, x, p
    if any(not any("efficient_attention" in kernel or "flash_attention" in kernel
                   for kernel in row["kernels"]) for row in rows if row["stage"] == "visual_prefill"):
        raise ValueError("Probe could not verify fused SDPA dispatch at both sizes")
    return dict(status="ok", rows=rows, forced_backend="flash_or_efficient_sdpa")


def main():
    import torch

    job_path, target = map(Path, sys.argv[1:])
    job = json.loads(job_path.read_bytes())
    try:
        info = hardware(torch)
        with torch.inference_mode():
            result = probe(torch, job) if job["mode"] == "probe" else replay(torch, job)
        write_json(target, dict(result, hardware=info))
    except torch.OutOfMemoryError as exc:
        write_json(target, dict(status="cuda_oom", cell=job["cell"], mode=job["mode"],
                                error=str(exc)))
        raise SystemExit(42) from exc


if __name__ == "__main__":
    main()
