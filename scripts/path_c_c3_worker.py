"""C3 worker: controlled 16/24 GiB OOM and expandable-segments allocator trials."""
from __future__ import annotations

import math
import os
import sys
import traceback
from pathlib import Path

import path_c_common as c
import streaming_memory_worker as frozen

MIB = 1 << 20


def _expected_alloc_conf(job):
    conf = job["allocator_conf"]
    if conf == "default":
        return None
    return conf


def mock(job):
    total_mib = 32607.0
    fraction = min(1.0, float(job["target_capacity_mib"]) / total_mib)
    est_reserved = job["cal_peak_mib"] * (1.06 if job["allocator_conf"] == "expandable_segments:True" else 1.24)
    will_oom = est_reserved > job["target_capacity_mib"]
    if will_oom:
        return dict(
            status="oom",
            error="SIMULATED torch.cuda.OutOfMemoryError: CUDA out of memory.",
            failure_stage="chunk_prefill" if job["budget"] <= 16000 else "qa_decode",
            peak_allocated_MiB=round(float(job["cal_peak_mib"]) * 0.94, 2),
            peak_reserved_MiB=round(float(job["target_capacity_mib"]), 2),
            target_capacity_mib=job["target_capacity_mib"],
            target_capacity_gib=job["target_capacity_gib"],
            allocator_conf=job["allocator_conf"],
            fraction_applied=fraction,
            total_device_mib=total_mib,
            init_free_mib=total_mib - 420.0,
            init_context_overhead_mib=420.0,
            dry=True,
        )
    rows = [dict(question=i, tokens=[32, 8], choice="A") for i in range(len(job["schedule"]))]
    return dict(
        status="ok",
        answers=rows,
        chunks=[[0, 0, job["frames"]]],
        tensor_sha256="0" * 64,
        stages={},
        peak_allocated_MiB=round(float(job["cal_peak_mib"]), 2),
        peak_reserved_MiB=round(est_reserved, 2),
        target_capacity_mib=job["target_capacity_mib"],
        target_capacity_gib=job["target_capacity_gib"],
        allocator_conf=job["allocator_conf"],
        fraction_applied=fraction,
        total_device_mib=total_mib,
        init_free_mib=total_mib - 420.0,
        init_context_overhead_mib=420.0,
        dry=True,
    )


def run_real(job):
    import torch

    env_val = os.environ.get("PYTORCH_CUDA_ALLOC_CONF")
    c.require(env_val == _expected_alloc_conf(job), f"PYTORCH_CUDA_ALLOC_CONF mismatch: {env_val!r} vs {job['allocator_conf']!r}")
    hw = frozen.hardware(torch)
    c.check_runtime_env("c3", strict=True)

    torch.cuda.init()
    free_init, total_init = torch.cuda.mem_get_info(0)
    total_mib = total_init / MIB
    free_init_mib = free_init / MIB
    context_overhead_mib = total_mib - free_init_mib

    target_bytes = int(job["target_capacity_mib"]) * MIB
    c.require(target_bytes <= total_init, f"Target {target_bytes} exceeds device memory {total_init}")
    fraction = target_bytes / total_init
    torch.cuda.set_per_process_memory_fraction(fraction, 0)

    try:
        with torch.inference_mode():
            out = frozen.replay(torch, job)
        out.update(
            target_capacity_mib=job["target_capacity_mib"],
            target_capacity_gib=job["target_capacity_gib"],
            allocator_conf=job["allocator_conf"],
            fraction_applied=fraction,
            total_device_mib=total_mib,
            init_free_mib=free_init_mib,
            init_context_overhead_mib=context_overhead_mib,
            hardware=hw,
            dry=False,
        )
        return out
    except torch.OutOfMemoryError as exc:
        torch.cuda.synchronize()
        tb = traceback.format_exc()
        if "load_backbone" in tb or "load_model" in tb:
            failure_stage = "load_backbone"
        elif "question_answering" in tb or "answer(" in tb:
            failure_stage = "qa"
        elif "predict_and_compress" in tb:
            failure_stage = "compression"
        elif "encode_video_chunk" in tb or "encode(" in tb:
            failure_stage = "chunk_encode"
        elif "encode_init_prompt" in tb:
            failure_stage = "init_prompt"
        else:
            failure_stage = "unknown"
        return dict(
            status="oom",
            error=str(exc),
            failure_stage=failure_stage,
            failure_traceback=tb[-1500:],
            peak_allocated_MiB=torch.cuda.max_memory_allocated() / MIB,
            peak_reserved_MiB=torch.cuda.max_memory_reserved() / MIB,
            target_capacity_mib=job["target_capacity_mib"],
            target_capacity_gib=job["target_capacity_gib"],
            allocator_conf=job["allocator_conf"],
            fraction_applied=fraction,
            total_device_mib=total_mib,
            init_free_mib=free_init_mib,
            init_context_overhead_mib=context_overhead_mib,
            hardware=hw,
            dry=False,
        )


def main():
    source, target = map(Path, sys.argv[1:])
    job = c.read(source)
    result = mock(job) if job.get("dry", False) else run_real(job)
    c.write(target, dict(result, id=job["id"], cell=job["cell"], mode=job["mode"], run_id=job["run_id"], job_sha=c.fingerprint(job)))


if __name__ == "__main__":
    main()
