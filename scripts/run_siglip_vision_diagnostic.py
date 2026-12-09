"""Isolated sample 453 SigLIP diagnostic worker and evidence checks."""

import argparse
import hashlib
import json
import math
import random
from functools import wraps
from pathlib import Path
from types import SimpleNamespace

import profile_streaming_gate0 as gate

SAMPLE = 453
VIDEO = 81
CHUNK_INDEX = 24
START = 335
STOP = 351
ARMS = ("logits16", "encoder_capture")
SHAPE = [16, 729, 1152]
ESTIMATE_MIB = 691.98
CONFIG_SHA = "839a4fba0bd6949f0db22d4f840935cb0318f6ac28b29c9ce1a5b15735a4a740"
MODEL_REV = "74dd0bf867a4cda7950c17663794267c60cf4b40"


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False), encoding="utf-8")


def canonical_clip():
    clip = next(c for c in gate.inputs() if c["sample_id"] == SAMPLE)
    chunks = []
    start = 0
    for q in clip["conversations"]:
        stop = math.ceil(q["end_time"] * .5)
        chunks.extend((i, min(i + 16, stop)) for i in range(start, stop, 16))
        start = stop
    if (clip["video_id"], chunks[CHUNK_INDEX], len(chunks), start) != (VIDEO, (START, STOP), 29, 402):
        raise ValueError("Sample 453 no longer has the frozen visual schedule")
    return clip


def backend(model):
    tower = model.vision_tower
    actual = type(tower.vision_model.encoder.layers[0].self_attn).__name__
    implementation = tower.config._attn_implementation
    if {"eager": "SiglipAttention", "sdpa": "SiglipSdpaAttention"}.get(implementation) != actual:
        raise ValueError(f"Unexpected loaded vision attention: {implementation}, {actual}")
    return dict(attn_implementation=implementation, attention_class=actual)


def install_encoder_capture(tower):
    """Expose only the original pre-norm encoder tensor to the existing consumer."""
    forward = tower.forward
    encoder = tower.vision_model.encoder

    @wraps(forward)
    def capture(*args, **kwargs):
        if kwargs.get("output_hidden_states") is not True:
            return forward(*args, **kwargs)
        captured = []

        def record(module, inputs, output):
            captured.append(output.last_hidden_state)

        handle = encoder.register_forward_hook(record)
        try:
            result = forward(*args, **dict(kwargs, output_hidden_states=False))
        finally:
            handle.remove()
        if len(captured) != 1 or result.hidden_states is not None:
            raise ValueError("Encoder-only forward returned an unexpected hidden-state payload")
        # The unchanged HERMES consumer reads hidden_states[-1].
        result.hidden_states = (captured[0],)
        return result

    tower.forward = capture


def limit_visual_logits(model):
    forward = model.language_model.forward
    encode = model.encode_video_chunk
    in_visual = False

    @wraps(encode)
    def visual(*args, **kwargs):
        nonlocal in_visual
        previous, in_visual = in_visual, True
        try:
            return encode(*args, **kwargs)
        finally:
            in_visual = previous

    @wraps(forward)
    def limited(*args, **kwargs):
        if not in_visual:
            return forward(*args, **kwargs)
        result = forward(*args, **dict(kwargs, num_logits_to_keep=1))
        if result.logits.shape[-2] != 1:
            raise ValueError("Expected one visual logits row")
        return result

    model.encode_video_chunk = visual
    model.language_model.forward = limited


def run_worker(args):
    import numpy as np
    import torch
    import inference.llavaov_hermes as inference

    clip = canonical_clip()
    args.output_dir.mkdir(parents=True, exist_ok=False)
    if torch.cuda.get_device_name(0) != "NVIDIA GeForce RTX 4080 SUPER":
        raise ValueError("Expected RTX 4080 SUPER")
    if args.model_path.name != MODEL_REV or gate.sha256(args.model_path / "config.json") != CONFIG_SHA:
        raise ValueError("Expected pinned model configuration")
    load_model = inference.load_model

    def load(*a, **kw):
        random.seed(2024)
        np.random.seed(2024)
        torch.manual_seed(2024)
        model, processor = load_model(*a, **kw)
        if model.dtype != torch.float16 or {p.device for p in model.parameters()} != {torch.device("cuda:0")}:
            raise ValueError("Expected fully resident FP16 cuda:0 model")
        if model.config.vision_feature_layer != -1 or model.config.vision_feature_select_strategy != "full":
            raise ValueError("Unexpected vision selection")
        write_json(args.output_dir / "vision_backend.json", backend(model))
        limit_visual_logits(model)
        if args.arm == "encoder_capture":
            install_encoder_capture(model.vision_tower)
        return model, processor

    if args.phase == "profile":
        if args.tensor_gate is None:
            raise ValueError("Profiling requires a successful untimed tensor gate")
        verified = json.loads(args.tensor_gate.read_bytes())
        if verified["status"] != "BIT_EXACT" or set(verified["checks"]) != set(ARMS):
            raise ValueError("Profiling requires a successful untimed tensor gate")
        inference.load_model = load
        gate.run_arm(args, clip, "fifo784")
        return

    model, processor = load(model_path=str(args.model_path), kv_size=784, streaming=True, sample_fps=.5)
    frames = np.load(args.frames, mmap_mode="r", allow_pickle=False)
    pixels = torch.from_numpy(frames[START:STOP].copy()).permute(0, 3, 1, 2)
    with torch.inference_mode():
        prepared = processor.video_processor(pixels, return_tensors="pt").pixel_values_videos
        prepared = prepared.to(device=model.device, dtype=model.dtype)
        if list(prepared.shape) != [1, 16, 3, 384, 384]:
            raise ValueError("Unexpected real input shape")
        output = model.vision_tower(prepared.reshape(16, 3, 384, 384), output_hidden_states=True)
        if len(output.hidden_states) != (27 if args.arm == "logits16" else 1):
            raise ValueError("Unexpected state count")
        tensor = output.hidden_states[-1]
        if list(tensor.shape) != SHAPE or tensor.dtype != torch.float16:
            raise ValueError("Expected real FP16 pre-normalization tensor")
        projected = model.multi_modal_projector(tensor)
        pooled = model.apply_pooling(projected).reshape(1, 3136, 896)
        # A synchronous CPU copy is intentional here, outside all profiled runs.
        pre_norm = tensor.detach().contiguous().cpu().numpy().tobytes()
        path = args.output_dir / "pre_norm.f16"
        path.write_bytes(pre_norm)
        write_json(args.output_dir / "check.json", dict(
            sample_id=SAMPLE, chunk=CHUNK_INDEX, sampled_range=[START, STOP],
            shape=SHAPE, dtype="float16", tensor_sha256=hashlib.sha256(pre_norm).hexdigest(),
            input_sha256=hashlib.sha256(prepared.contiguous().cpu().numpy().tobytes()).hexdigest(),
            pooled_sha256=hashlib.sha256(pooled.contiguous().cpu().numpy().tobytes()).hexdigest(),
            states_returned=len(output.hidden_states)))


def compare_tensors(path):
    a, b = (path / arm for arm in ARMS)
    baseline, candidate = (json.loads((p / "check.json").read_bytes()) for p in (a, b))
    same_fields = ("sample_id", "chunk", "sampled_range", "shape", "dtype", "input_sha256",
                   "tensor_sha256", "pooled_sha256")
    if any(baseline[k] != candidate[k] for k in same_fields):
        raise ValueError("Real input, pre-normalization tensor, or pooled output differs")
    if (baseline["sample_id"], baseline["chunk"], baseline["sampled_range"], baseline["shape"], baseline["dtype"],
            baseline["states_returned"], candidate["states_returned"]) != (
            SAMPLE, CHUNK_INDEX, [START, STOP], SHAPE, "float16", 27, 1):
        raise ValueError("Unexpected real parity evidence")
    if (a / "vision_backend.json").read_bytes() != (b / "vision_backend.json").read_bytes():
        raise ValueError("Vision attention implementations differ")
    reference, observed = ((p / "pre_norm.f16").read_bytes() for p in (a, b))
    if (len(reference) != math.prod(SHAPE)*2 or reference != observed
            or hashlib.sha256(reference).hexdigest() != baseline["tensor_sha256"]):
        raise ValueError("The real FP16 pre-normalization tensors are not bit-identical")
    return dict(status="BIT_EXACT", checks=dict(zip(ARMS, (baseline, candidate), strict=True)),
                vision_backend=json.loads((a / "vision_backend.json").read_bytes()))


def summarize(path, tensor_gate):
    from statistics import median
    import csv

    if tensor_gate["status"] != "BIT_EXACT":
        raise ValueError("Untimed tensor gate did not pass")
    clip = canonical_clip()
    arms = {}
    folders = {arm: path / arm / str(SAMPLE) / "fifo784" for arm in ARMS}

    def rows(folder, name):
        with (folder / f"{name}.csv").open(encoding="utf-8", newline="") as f:
            return list(csv.DictReader(f))

    for arm, folder in folders.items():
        info = gate.validate_outputs(folder, clip, "fifo784")
        loaded_backend = json.loads((path / arm / "vision_backend.json").read_bytes())
        if loaded_backend != tensor_gate["vision_backend"]:
            raise ValueError("The measured vision backend differs from the tensor gate")
        vision = [r for r in rows(folder, "stages") if r["stage"] == "vision_tower"]
        arms[arm] = dict(provenance=info, backend=loaded_backend,
            choices=[r["choice"] for r in rows(folder, "parity")], latency=rows(folder, "latency"),
            vision_peak_allocated_mib=max(float(r["peak_allocated_mib"]) for r in vision),
            vision_peak_reserved_mib=max(float(r["peak_reserved_mib"]) for r in vision),
            replay_peak_allocated_mib=info["peak_allocated_mib"], replay_peak_reserved_mib=info["peak_reserved_mib"])
    a, b = (arms[arm] for arm in ARMS)
    for key in ("gpu", "pytorch", "cuda", "dtype", "model_config_sha256", "source_sha256",
                "archive_sha256", "media_sha256", "measurement_mode"):
        if a["provenance"][key] != b["provenance"][key]:
            raise ValueError(f"Measured arm provenance differs: {key}")
    if a["choices"] != b["choices"] or any(len(c) != 1 or c not in "ABCDEFGH" for c in a["choices"]):
        raise ValueError("Answer choices differ or contain an invalid letter")
    for name in ("cache.jsonl", "rope.jsonl"):
        if (folders[ARMS[0]] / name).read_bytes() != (folders[ARMS[1]] / name).read_bytes():
            raise ValueError(f"{name} differs")
    fields = [f"{scope}_peak_{metric}_mib" for scope in ("vision", "replay") for metric in ("allocated", "reserved")]
    delta = {key:b[key]-a[key] for key in fields}
    passed = dict(vision=delta["vision_peak_allocated_mib"] <= -128,
                  replay=delta["replay_peak_allocated_mib"] <= -64)
    paired = {k:[1000*(float(y[k])-float(x[k])) for x,y in zip(a["latency"],b["latency"],strict=True)]
              for k in ("ttft_s", "answer_s")}
    return dict(status="PASS" if all(passed.values()) else "MEMORY_NO_GO", arms=arms,
                memory_thresholds_pass=passed, candidate_minus_baseline_mib=delta,
                estimated_hidden_stack_mib=ESTIMATE_MIB,
                allocated_saving_minus_estimate_mib={scope:-delta[f"{scope}_peak_allocated_mib"]-ESTIMATE_MIB
                                                        for scope in ("vision","replay")},
                paired_latency_deltas_ms=paired,
                median_paired_latency_delta_ms={k:median(v) for k,v in paired.items()},
                exact_answer_and_cache_trace_parity=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", choices=("tensor", "profile"), required=True)
    parser.add_argument("--arm", choices=ARMS, required=True)
    parser.add_argument("--tensor-gate", type=Path)
    for name in ("frames", "timestamps", "model-path", "output-dir"):
        parser.add_argument("--" + name, type=Path, required=True)
    run_worker(parser.parse_args())


if __name__ == "__main__":
    main()
