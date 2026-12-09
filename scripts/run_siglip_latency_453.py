"""Measure and audit the preregistered sample 453 CUDA-event diagnostic."""

import argparse
import csv
import itertools
import json
import math
from functools import wraps
from pathlib import Path
from statistics import median

import profile_streaming_gate0 as gate
import run_siglip_vision_diagnostic as capture

ORDERS = (capture.ARMS, capture.ARMS[::-1]) * 3
STAGES = ("vision_tower", "projector_pooling", "chunk_prefill")
FIELDS = ("qa_index", "chunk_index", "frames", "stage", "cuda_ms")
QUESTIONS = ("q0", "q1", "q2", "q3", "q4", "high_ingestion_q1_q4")
METRICS = (*STAGES, "ttft_ms", "answer_ms")


class EventRecorder:
    def __init__(self, cuda):
        self.cuda = cuda
        self.intervals = []
        self.projector_start = None

    def start(self):
        event = self.cuda.Event(enable_timing=True)
        event.record()
        return event

    def stop(self, stage, context, start):
        end = self.start()
        self.intervals.append((stage, context.copy(), start, end))

    def rows(self):
        if self.projector_start is not None:
            raise ValueError("Missing pooling event")
        self.cuda.synchronize()
        for stage, ctx, start, end in self.intervals:
            yield {k:ctx[k] for k in FIELDS[:3]} | dict(stage=stage, cuda_ms=start.elapsed_time(end))


def run_events(args):
    import torch
    import inference.llavaov_hermes as inference

    recorder = EventRecorder(torch.cuda)
    original_profiler = gate.Profiler
    original_loader = inference.load_model
    profiler = None

    class EventProfiler(original_profiler):
        def __init__(self, *args, **kwargs):
            nonlocal profiler
            super().__init__(*args, **kwargs)
            profiler = self

        def call(self, stage, operation, *args, **kwargs):
            if not self.enabled or stage not in ("vision_tower", "chunk_prefill"):
                return super().call(stage, operation, *args, **kwargs)

            def timed(*a, **kw):
                start = recorder.start()
                result = operation(*a, **kw)
                recorder.stop(stage, self.context, start)
                return result

            return super().call(stage, timed, *args, **kwargs)

    def load(*args, **kwargs):
        model, processor = original_loader(*args, **kwargs)
        project = model.multi_modal_projector.forward
        pool = model.apply_pooling

        @wraps(project)
        def measure_project(*a, **kw):
            if profiler is not None and profiler.enabled:
                if recorder.projector_start is not None:
                    raise ValueError("Overlapping projector events")
                recorder.projector_start = recorder.start()
            return project(*a, **kw)

        @wraps(pool)
        def measure_pool(*a, **kw):
            result = pool(*a, **kw)
            if profiler is not None and profiler.enabled:
                if recorder.projector_start is None:
                    raise ValueError("Pooling event has no projector start")
                recorder.stop("projector_pooling", profiler.context, recorder.projector_start)
                recorder.projector_start = None
            return result

        model.multi_modal_projector.forward = measure_project
        model.apply_pooling = measure_pool
        return model, processor

    gate.Profiler = EventProfiler
    inference.load_model = load
    try:
        args.phase = "profile"
        capture.run_worker(args)
    finally:
        gate.Profiler = original_profiler
        inference.load_model = original_loader
    with (args.output_dir / "cuda_events.csv").open("w", newline="", encoding="utf-8") as out:
        writer = csv.DictWriter(out, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(recorder.rows())


def event_totals(directory):
    arm = directory.name
    data = directory / str(capture.SAMPLE) / "fifo784"
    chunks = [json.loads(line) for line in (data / "cache.jsonl").read_text(encoding="utf-8").splitlines()]
    expected = {(s, c["qa_index"], c["chunk_index"]): c["sampled_stop"] - c["sampled_start"]
                for c in chunks for s in STAGES}
    totals = dict.fromkeys(((s, q) for s in STAGES for q in range(5)), 0.)
    with (directory / "cuda_events.csv").open(newline="", encoding="utf-8") as src:
        rows = csv.DictReader(src)
        if tuple(rows.fieldnames or ()) != FIELDS:
            raise ValueError(f"{arm} CUDA event columns differ")
        for row in rows:
            stage, q, chunk = row["stage"], int(row["qa_index"]), int(row["chunk_index"])
            frames = int(row["frames"])
            ms = float(row["cuda_ms"])
            if expected.pop((stage, q, chunk), None) != frames or not 0 < ms < math.inf:
                raise ValueError(f"{arm} CUDA event does not match streamed chunk")
            totals[stage, q] += ms
    if expected:
        raise ValueError(f"{arm} CUDA events missing for {len(expected)} stage/chunk pairs")
    return totals


def bootstrap_interval(values):
    if len(values) != 3:
        raise ValueError("Preregistered bootstrap requires three pairs per order")
    boot = sorted(median(sample) for sample in itertools.product(values, repeat=len(values)))

    def percentile(fraction):
        i = fraction * (len(boot) - 1)
        lo = math.floor(i)
        hi = math.ceil(i)
        return boot[lo] + (boot[hi] - boot[lo]) * (i-lo)

    return dict(median=median(values), bootstrap_95=[percentile(.025), percentile(.975)], pairs=values)


def by_order(values):
    return {"baseline_first":bootstrap_interval(values[::2]),
            "capture_first":bootstrap_interval(values[1::2])}


def slowdown(order_stats):
    return ("detectable slowdown" if all(v["bootstrap_95"][0] > 0 for v in order_stats.values())
            else "not detectable at this noise level")


def summarize(root, tensor_gate):
    pairs = []
    for index, order in enumerate(ORDERS, 1):
        folder = root / f"pair-{index:02d}"
        measurements = capture.summarize(folder, tensor_gate)
        timed = [event_totals(folder / arm) for arm in capture.ARMS]
        per_question = {metric:[timed[1][metric, q] - timed[0][metric, q] for q in range(5)] for metric in STAGES}
        per_question.update(ttft_ms=measurements["paired_latency_deltas_ms"]["ttft_s"],
                            answer_ms=measurements["paired_latency_deltas_ms"]["answer_s"])
        per_group = {m:dict(zip(QUESTIONS, [*values, median(values[1:])], strict=True))
                     for m, values in per_question.items()}
        pairs.append(dict(pair=index, order=order, **measurements, deltas_by_question_ms=per_group))

    timing = {metric:{q:by_order([p["deltas_by_question_ms"][metric][q] for p in pairs]) for q in QUESTIONS}
              for metric in METRICS}
    memory = {name:by_order([-p["candidate_minus_baseline_mib"][name] for p in pairs])
              for name in pairs[0]["candidate_minus_baseline_mib"]}
    return dict(status="COMPLETE", primary_cuda_tower_slowdown={q:slowdown(timing["vision_tower"][q]) for q in QUESTIONS},
                timing_candidate_minus_baseline_ms=timing, memory_savings_mib=memory,
                memory_threshold_pass_counts={scope:sum(p["memory_thresholds_pass"][scope] for p in pairs)
                                              for scope in ("vision","replay")},
                allocated_saving_vs_previous_615_09375_mib={
                    scope:[-p["candidate_minus_baseline_mib"][f"{scope}_peak_allocated_mib"] - 615.09375 for p in pairs]
                    for scope in ("vision","replay")},
                pairs=pairs)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm", choices=capture.ARMS, required=True)
    for name in ("frames", "timestamps", "model-path", "output-dir", "tensor-gate"):
        parser.add_argument("--" + name, type=Path, required=True)
    run_events(parser.parse_args())


if __name__ == "__main__":
    main()
