"""Sample 453 host attribution and preregistered twelve-pair latency analysis."""

import argparse
import itertools
import json
import math
import random
import time
from contextlib import contextmanager
from functools import wraps
from pathlib import Path
from statistics import median
from types import SimpleNamespace

import profile_streaming_gate0 as gate
import run_siglip_vision_diagnostic as capture

ORDERS = (capture.ARMS, capture.ARMS[::-1]) * 6
QUESTIONS = (1, 2, 3, 4)
STAGES = ("preprocessing", "hook_setup_teardown", "tower", "projector", "pooling",
          "cache_update", "visual_prefill", "qa_first_token")


class HostClock:
    def __init__(self, sync):
        self.sync = sync
        self.active = False
        self.stack = []
        self.cache = None

    def begin(self):
        self.sync()
        self.started = time.perf_counter()
        self.buckets = dict.fromkeys(STAGES, 0.)
        self.active = True

    @contextmanager
    def segment(self, stage):
        if not self.active:
            yield
            return
        self.sync()
        start = time.perf_counter()
        self.stack.append(0.)
        try:
            yield
        finally:
            self.sync()
            elapsed = time.perf_counter() - start
            self.buckets[stage] += elapsed - self.stack.pop()
            if self.stack:
                self.stack[-1] += elapsed

    def open_cache(self):
        if self.active:
            if self.cache is not None:
                raise ValueError("Nested cache update intervals")
            self.cache = self.segment("cache_update")
            self.cache.__enter__()

    def close_cache(self):
        if self.cache is not None:
            interval, self.cache = self.cache, None
            interval.__exit__(None, None, None)

    def first_token(self):
        if not self.active:
            return
        self.sync()
        end = time.perf_counter()
        if self.stack or self.cache is not None:
            raise ValueError("An ingestion stage is still open at the first token")
        self.buckets["qa_first_token"] = end - self.qa_start
        ttft = end - self.started
        residual = ttft - sum(self.buckets.values())
        self.result = dict(total_ttft_s=ttft, stages_s=self.buckets.copy(),
                           residual_s=residual, residual_fraction=residual / ttft)
        self.active = False


def install_host_instrumentation(model, processor, method, clock):
    def timed(operation, stage):
        @wraps(operation)
        def call(*args, **kwargs):
            with clock.segment(stage):
                return operation(*args, **kwargs)
        return call

    tower = model.vision_tower
    if method == "encoder_capture":
        encoder = tower.vision_model.encoder
        register = encoder.register_forward_hook

        def instrumented_register(*a, **kw):
            with clock.segment("hook_setup_teardown"):
                handle = register(*a, **kw)
            return SimpleNamespace(remove=timed(handle.remove, "hook_setup_teardown"))

        encoder.register_forward_hook = instrumented_register
        capture.install_encoder_capture(tower)

    tower.forward = timed(tower.forward, "tower")
    model.multi_modal_projector.forward = timed(model.multi_modal_projector.forward, "projector")
    model.apply_pooling = timed(model.apply_pooling, "pooling")
    video_processor = processor.video_processor

    def prepare(*args, **kwargs):
        result = video_processor(*args, **kwargs)
        pixels = result.pixel_values_videos.to(model.device, model.dtype)
        return SimpleNamespace(pixel_values_videos=pixels)

    processor.video_processor = timed(prepare, "preprocessing")
    get_features = model.get_video_features

    @wraps(get_features)
    def features(*a, **kw):
        value = get_features(*a, **kw)
        clock.open_cache()
        return value

    model.get_video_features = features
    capture.limit_visual_logits(model)
    forward = model.language_model.forward

    @wraps(forward)
    def split_prefill(*a, **kw):
        if clock.cache is None:
            return forward(*a, **kw)
        clock.close_cache()
        with clock.segment("visual_prefill"):
            value = forward(*a, **kw)
        clock.open_cache()
        return value

    model.language_model.forward = split_prefill


def run_host(args):
    import numpy as np
    import torch
    from inference.llavaov_hermes import load_model
    from video_qa.hermes_vqa import HermesVQA

    tensor_gate = json.loads(args.tensor_gate.read_bytes())
    if tensor_gate["status"] != "BIT_EXACT":
        raise ValueError("Real FP16 tensor gate did not pass")
    if (torch.cuda.get_device_name(0) != "NVIDIA GeForce RTX 4080 SUPER"
            or args.model_path.name != capture.MODEL_REV
            or gate.sha256(args.model_path / "config.json") != capture.CONFIG_SHA):
        raise ValueError("Unexpected GPU or model")
    clip = capture.canonical_clip()
    random.seed(2024)
    np.random.seed(2024)
    torch.manual_seed(2024)
    model, processor = load_model(model_path=str(args.model_path), kv_size=784, streaming=True, sample_fps=.5)
    if (capture.backend(model) != tensor_gate["vision_backend"] or model.dtype != torch.float16
            or {p.device for p in model.parameters()} != {torch.device("cuda:0")}):
        raise ValueError("Unexpected model dtype, device or vision backend")
    gate.install_fifo(model, torch)
    clock = HostClock(torch.cuda.synchronize)
    install_host_instrumentation(model, processor, args.arm, clock)
    gate.instrument_answer(model, lambda token: clock.first_token())
    frames = np.load(args.frames, mmap_mode="r", allow_pickle=False)
    vqa = HermesVQA([clip], str(args.output_dir.parent), .5, model, processor)

    def encode(start, stop):
        with clock.segment("preprocessing"):
            pixels = torch.from_numpy(frames[start:stop].copy())
        model.encode_video_chunk(pixels)
        try:
            model.predict_and_compress()
        finally:
            clock.close_cache()

    def answer(q):
        choices = q["choices"]
        gold = "ABCDEFGH"[choices.index(q["answer"])]
        return vqa.video_close_qa(q["question"], choices, gold)["pred_choice"]

    evidence = []
    with torch.inference_mode():
        model.clear_cache()
        model.encode_init_prompt()
        encode(0, 16)
        answer(clip["conversations"][0])
        torch.cuda.synchronize()
        model.clear_cache()
        model.encode_init_prompt()
        cursor = 0
        for i, q in enumerate(clip["conversations"]):
            clock.result = None
            if i in QUESTIONS:
                clock.begin()
            stop = math.ceil(q["end_time"] * .5)
            while cursor < stop:
                end = min(cursor+16, stop)
                encode(cursor, end)
                cursor = end
            clock.qa_start = time.perf_counter()
            choice = answer(q)
            if i in QUESTIONS and clock.result is None:
                raise ValueError("No synchronized first-token evidence")
            evidence.append(dict(qa_index=i, choice=choice, timing=clock.result))
    capture.write_json(args.output_dir, dict(arm=args.arm, sample_id=453, rows=evidence))


def bootstrap(values):
    if len(values) != 6:
        raise ValueError("Expected six repeat pairs per order")
    draws = sorted(median(resample) for resample in itertools.product(values, repeat=6))

    def quantile(p):
        idx = p * (len(draws)-1)
        low, high = math.floor(idx), math.ceil(idx)
        return draws[low] + (draws[high]-draws[low])*(idx-low)

    return dict(median_ms=median(values), ci95_ms=[quantile(.025), quantile(.975)], pairs_ms=values)


def order_intervals(values):
    return dict(baseline_first=bootstrap(values[::2]), capture_first=bootstrap(values[1::2]))


def positive_both(result):
    return all(order["ci95_ms"][0] > 0 for order in result.values())


def validate_attribution(doc, arm, choices):
    if doc["arm"] != arm or doc["sample_id"] != 453:
        raise ValueError("Unexpected host replay identity")
    if ([r["qa_index"] for r in doc["rows"]] != list(range(5))
            or [r["choice"] for r in doc["rows"]] != choices
            or doc["rows"][0]["timing"] is not None):
        raise ValueError("Host replay answer parity or coverage failed")
    rows = {r["qa_index"]: r["timing"] for r in doc["rows"][1:]}
    for row in rows.values():
        if (set(row["stages_s"]) != set(STAGES)
                or any(not 0 <= x < math.inf for x in row["stages_s"].values())):
            raise ValueError("Invalid host stage measurements")
        total = row["total_ttft_s"]
        residual = total - sum(row["stages_s"].values())
        if (not 0 < total < math.inf
                or not math.isclose(residual, row["residual_s"], abs_tol=1e-8)
                or not math.isclose(residual / total, row["residual_fraction"], abs_tol=1e-8)):
            raise ValueError("Host residual arithmetic does not reconcile")
    return rows


def summarize(root, tensor_gate):
    lean, host, total, residuals = [], [], [], []
    for i, order in enumerate(ORDERS, 1):
        folder = root / f"pair-{i:02d}"
        profile = capture.summarize(folder, tensor_gate)
        lean.append({q:profile["paired_latency_deltas_ms"]["ttft_s"][q] for q in QUESTIONS})
        rows = []
        for arm in capture.ARMS:
            document = json.loads((folder / f"{arm}-host.json").read_bytes())
            by_q = validate_attribution(document, arm, profile["arms"][arm]["choices"])
            rows.append(by_q)
            residuals.extend(dict(pair=i, arm=arm, q=q, **r) for q,r in by_q.items())
        baseline, candidate = rows
        total.append(median(1000*(candidate[q]["total_ttft_s"]-baseline[q]["total_ttft_s"]) for q in QUESTIONS))
        host.append({s:{q:1000*(candidate[q]["stages_s"][s]-baseline[q]["stages_s"][s]) for q in QUESTIONS}
                     for s in STAGES})
    headline = order_intervals([median(q.values()) for q in lean])
    max_residual = max(abs(row["residual_fraction"]) for row in residuals)
    residual_pass = max_residual < .02
    stage_results = {s:order_intervals([median(pair[s].values()) for pair in host]) for s in STAGES}
    attributed_total = order_intervals(total)
    consistent_stages = [stage for stage, result in stage_results.items() if positive_both(result)]
    attribution_allowed = residual_pass and positive_both(headline) and positive_both(attributed_total)
    return dict(status="COMPLETE", headline_lean_ttft=headline,
                split_replay_total_ttft=attributed_total,
                lean_ttft_by_question={f"q{q}":order_intervals([row[q] for row in lean]) for q in QUESTIONS},
                headline_verdict="detectable slowdown" if positive_both(headline) else "not detectable at this noise level",
                attribution_allowed=attribution_allowed,
                stages_with_detectable_positive_delta=consistent_stages if attribution_allowed else [],
                residual_pass=residual_pass, max_absolute_residual_fraction=max_residual,
                host_stage_deltas_ms=stage_results, residuals=residuals)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--arm", choices=capture.ARMS, required=True)
    for k in ("frames", "model-path", "tensor-gate", "output-dir"):
        p.add_argument("--" + k, type=Path, required=True)
    run_host(p.parse_args())


if __name__ == "__main__":
    main()
