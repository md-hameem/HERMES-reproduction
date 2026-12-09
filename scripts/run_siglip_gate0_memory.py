"""Adapt the audited SigLIP control to the six frozen Gate 0 clips."""

import argparse
import csv
import math
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

import profile_streaming_gate0 as gate
import run_siglip_vision_diagnostic as capture

CLIPS = tuple(sample for sample, _ in gate.CLIPS)
ORDERS = (capture.ARMS, capture.ARMS[::-1]) * 3
ESTIMATE_MIB = 26 * 16 * 729 * 1152 * 2 / 2**20


def first_full_chunk(clip):
    start = index = 0
    for question in clip["conversations"]:
        stop = math.ceil(question["end_time"] * .5)
        for cursor in range(start, stop, 16):
            end = min(cursor + 16, stop)
            if end - cursor == 16:
                return index, cursor, end
            index += 1
        start = stop
    raise ValueError("Frozen clip has no complete 16-frame chunk")


@contextmanager
def use_clip(sample):
    clip = next(row for row in gate.inputs() if row["sample_id"] == sample)
    index, start, stop = first_full_chunk(clip)
    # These bindings belong to this adapter process or analysis context only.
    with patch.multiple(capture, SAMPLE=sample, VIDEO=clip["video_id"], CHUNK_INDEX=index,
                        START=start, STOP=stop, ESTIMATE_MIB=ESTIMATE_MIB,
                        canonical_clip=lambda: clip):
        yield


def compare_tensors(path, sample):
    with use_clip(sample):
        return capture.compare_tensors(path)


def summarize(path, tensor_gate, sample):
    with use_clip(sample):
        result = capture.summarize(path, tensor_gate)
    result["sample_id"] = sample
    baseline_path = path / capture.ARMS[0] / str(sample) / "fifo784" / "stages.csv"
    baseline_peak = result["arms"][capture.ARMS[0]]["vision_peak_allocated_mib"]
    with baseline_path.open(newline="", encoding="utf-8") as src:
        frame_counts = sorted({int(row["frames"]) for row in csv.DictReader(src)
                              if row["stage"] == "vision_tower"
                              and float(row["peak_allocated_mib"]) == baseline_peak})
    if not frame_counts:
        raise ValueError("No baseline peak frame count")
    estimate = ESTIMATE_MIB * max(frame_counts) / 16
    result["baseline_peak_vision_frame_counts"] = frame_counts
    result["estimated_hidden_stack_mib"] = estimate
    result["allocated_saving_minus_estimate_mib"] = {
        scope: -result["candidate_minus_baseline_mib"][f"{scope}_peak_allocated_mib"] - estimate
        for scope in ("vision", "replay")
    }
    result["allocated_less_than_90_percent_of_estimate"] = {
        scope: -result["candidate_minus_baseline_mib"][f"{scope}_peak_allocated_mib"] < .9 * estimate
        for scope in ("vision", "replay")
    }
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--sample", type=int, choices=CLIPS, required=True)
    p.add_argument("--phase", choices=("tensor", "profile"), required=True)
    p.add_argument("--arm", choices=capture.ARMS, required=True)
    for name in ("frames", "timestamps", "model-path", "output-dir"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--tensor-gate", type=Path)
    args = p.parse_args()
    with use_clip(args.sample):
        capture.run_worker(args)


if __name__ == "__main__":
    main()
