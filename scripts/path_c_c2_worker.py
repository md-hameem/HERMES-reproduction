"""C2 worker: 24 stratified untargeted clips on pinned gate0_venv (reuses frozen replay)."""
from __future__ import annotations

import math
import sys
from pathlib import Path

import path_c_common as c
import streaming_memory_worker as frozen

MIB = 1 << 20


def mock(job):
    rows, prev, chunks = [], 0, []
    for i, (cutoff, _) in enumerate(job["schedule"]):
        end = math.ceil(cutoff / 2)
        rows.append(dict(question=i, tokens=[32, 8], choice="A"))
        while prev < end:
            stop = min(prev + job["frames"], end)
            chunks.append([i, prev, stop, [min(stop, job["prefix"] + job["budget"])],
                           [min(stop, job["prefix"] + job["budget"])], [stop - 1], [stop - 1]])
            prev = stop
    peak = round(float(job["cal_peak_mib"]) + 0.5, 2)
    stages = (
        {
            k: dict(peak_allocated_MiB=round(float(v) + 0.5, 2), peak_reserved_MiB=round(peak + 80.0, 2))
            for k, v in job["stages_cal_mib"].items()
        }
        if job["mode"] == "attribution"
        else {}
    )
    return dict(
        status="ok",
        answers=rows,
        chunks=chunks,
        tensor_sha256="0" * 64,
        stages=stages,
        peak_allocated_MiB=peak,
        peak_reserved_MiB=round(peak + 80.0, 2),
        peak_rope=dict(peak_allocated_MiB=peak),
        dry=True,
    )


def run_real(job):
    import torch

    hw = frozen.hardware(torch)
    prov = c.gpu_provenance()
    c.check_runtime_env(job["stage"], strict=True)
    forensics = {}
    try:
        with c.capture_rope_guard_forensics(forensics), torch.inference_mode():
            out = frozen.replay(torch, job)
        out["hardware"] = hw
        out["gpu_provenance"] = prov
        out["dry"] = False
        return out
    except torch.OutOfMemoryError as exc:
        torch.cuda.synchronize()
        return dict(
            status="oom",
            error=str(exc),
            peak_allocated_MiB=torch.cuda.max_memory_allocated() / MIB,
            peak_reserved_MiB=torch.cuda.max_memory_reserved() / MIB,
            hardware=hw,
            gpu_provenance=prov,
            dry=False,
        )
    except ValueError as exc:
        if "Shared RoPE requires identical" not in str(exc):
            raise
        return dict(status="guard", error=str(exc), hardware=hw, gpu_provenance=prov, **forensics, dry=False)


def main():
    source, target = map(Path, sys.argv[1:])
    job = c.read(source)
    result = mock(job) if job.get("dry", False) else run_real(job)
    c.write(target, dict(result, id=job["id"], cell=job["cell"], mode=job["mode"], job_sha=c.fingerprint(job)))


if __name__ == "__main__":
    main()
