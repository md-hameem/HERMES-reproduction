"""C3 worker: controlled 16/24 GiB OOM, expandable-segments trials, and synthetic smoke test."""
from __future__ import annotations

import argparse
import json
import os
import sys
import traceback
from contextlib import contextmanager
from pathlib import Path

import path_c_common as c
import streaming_memory_worker as frozen

MIB = 1 << 20


def _expected_alloc_conf(job):
    conf = job["allocator_conf"]
    return None if conf == "default" else conf


@contextmanager
def track_stage_at_oom(state: dict):
    """Attach zero-allocation stage label trackers onto frozen load_backbone/capture_tokens without resetting peak stats."""
    orig_load = frozen.load_backbone
    orig_capture = frozen.capture_tokens
    qa_step = {"count": 0}

    def wrapped_load(torch_mod, job):
        state["stage"] = "load_backbone"
        model, processor = orig_load(torch_mod, job)
        state["stage"] = "post_load"

        def set_stage(name):
            state["stage"] = name

        model.vision_tower.register_forward_pre_hook(lambda _m, _in: set_stage("vision_tower"))
        model.multi_modal_projector.register_forward_pre_hook(lambda _m, _in: set_stage("projector_pool"))

        orig_pool = model.apply_pooling
        def tracked_pool(*a, **kw):
            set_stage("projector_pool")
            return orig_pool(*a, **kw)
        model.apply_pooling = tracked_pool

        orig_comp = model.predict_and_compress
        def tracked_comp(*a, **kw):
            set_stage("compression")
            return orig_comp(*a, **kw)
        model.predict_and_compress = tracked_comp

        orig_lm = model.language_model.forward
        def tracked_lm(*a, **kw):
            if state["stage"] in ("qa_prefill", "qa_decode"):
                set_stage("qa_prefill" if qa_step["count"] == 0 else "qa_decode")
                qa_step["count"] += 1
            else:
                set_stage("chunk_prefill")
            return orig_lm(*a, **kw)
        model.language_model.forward = tracked_lm

        orig_gate = model.validate_vision_capture_pre_norm
        def tracked_gate(*a, **kw):
            set_stage("tensor_gate")
            return orig_gate(*a, **kw)
        model.validate_vision_capture_pre_norm = tracked_gate

        return model, processor

    def wrapped_capture(model, tokens):
        orig_capture(model, tokens)
        orig_qa = model.question_answering
        def tracked_qa(*a, **kw):
            qa_step["count"] = 0
            state["stage"] = "qa_prefill"
            try:
                return orig_qa(*a, **kw)
            finally:
                state["stage"] = "post_qa"
        model.question_answering = tracked_qa

    frozen.load_backbone = wrapped_load
    frozen.capture_tokens = wrapped_capture
    try:
        yield
    finally:
        frozen.load_backbone = orig_load
        frozen.capture_tokens = orig_capture


def mock(job):
    total_mib = 32607.0
    ctx_mib = 420.0
    fraction = min(1.0, (float(job["target_capacity_mib"]) * MIB) / (total_mib * MIB))
    est_reserved = job["cal_peak_mib"] * (1.06 if job["allocator_conf"] == "expandable_segments:True" else 1.24)
    will_oom = est_reserved > job["target_capacity_mib"]
    common = dict(
        target_pool_cap_mib=job["target_capacity_mib"],
        effective_usable_cap_mib=round(job["target_capacity_mib"] - ctx_mib, 2),
        target_capacity_mib=job["target_capacity_mib"],
        target_capacity_gib=job["target_capacity_gib"],
        allocator_conf=job["allocator_conf"],
        fraction_applied=fraction,
        total_device_mib=total_mib,
        init_free_mib=total_mib - ctx_mib,
        init_context_overhead_mib=ctx_mib,
        dry=True,
    )
    if will_oom:
        return dict(
            status="oom",
            error="SIMULATED torch.cuda.OutOfMemoryError: CUDA out of memory.",
            stage_at_oom="chunk_prefill" if job["budget"] <= 16000 else "qa_decode",
            peak_allocated_MiB=round(float(job["cal_peak_mib"]) * 0.94, 2),
            peak_reserved_MiB=round(float(job["target_capacity_mib"]), 2),
            **common,
        )
    rows = [dict(question=i, tokens=[32, 8], choice="A") for i in range(len(job["schedule"]))]
    return dict(
        status="ok",
        answers=rows,
        chunks=[[0, 0, job["frames"]]],
        tensor_sha256="0" * 64,
        stages={},
        stage_at_oom=None,
        peak_allocated_MiB=round(float(job["cal_peak_mib"]), 2),
        peak_reserved_MiB=round(est_reserved, 2),
        **common,
    )


def run_real(job):
    import torch

    env_val = os.environ.get("PYTORCH_CUDA_ALLOC_CONF")
    c.require(env_val == _expected_alloc_conf(job), f"PYTORCH_CUDA_ALLOC_CONF mismatch: {env_val!r} vs {job['allocator_conf']!r}")
    hw = frozen.hardware(torch)
    c.check_runtime_env("c3", strict=True)

    torch.cuda.init()
    free_init, total_init = torch.cuda.mem_get_info(0)
    total_prop = torch.cuda.get_device_properties(0).total_memory
    total_mib = total_prop / MIB
    free_init_mib = free_init / MIB
    context_overhead_mib = (total_init - free_init) / MIB
    effective_cap_mib = round(float(job["target_capacity_mib"]) - context_overhead_mib, 2)

    target_bytes = int(job["target_capacity_mib"]) * MIB
    c.require(target_bytes <= total_prop, f"Target {target_bytes} exceeds total_memory {total_prop}")
    fraction = target_bytes / total_prop
    torch.cuda.set_per_process_memory_fraction(fraction, 0)

    prov = c.gpu_provenance()
    state = {"stage": "init"}
    forensics = {}
    meta = dict(
        target_pool_cap_mib=job["target_capacity_mib"],
        effective_usable_cap_mib=effective_cap_mib,
        target_capacity_mib=job["target_capacity_mib"],
        target_capacity_gib=job["target_capacity_gib"],
        allocator_conf=job["allocator_conf"],
        fraction_applied=fraction,
        total_device_mib=total_mib,
        init_free_mib=free_init_mib,
        init_context_overhead_mib=round(context_overhead_mib, 2),
        hardware=hw,
        gpu_provenance=prov,
        dry=False,
    )
    try:
        with track_stage_at_oom(state), c.capture_rope_guard_forensics(forensics), torch.inference_mode():
            out = frozen.replay(torch, job)
        out.update(stage_at_oom=None, **meta)
        return out
    except torch.OutOfMemoryError as exc:
        torch.cuda.synchronize()
        return dict(
            status="oom",
            error=str(exc),
            stage_at_oom=state["stage"],
            failure_traceback=traceback.format_exc()[-1500:],
            peak_allocated_MiB=torch.cuda.max_memory_allocated() / MIB,
            peak_reserved_MiB=torch.cuda.max_memory_reserved() / MIB,
            **meta,
        )
    except ValueError as exc:
        if "Shared RoPE requires identical" not in str(exc):
            raise
        return dict(status="guard", error=str(exc), **forensics, **meta)


def run_smoke_test(target_mib: int = 2048, dry_run: bool = False) -> dict:
    """Verify set_per_process_memory_fraction reliably traps synthetic CUDA OOM within ~5s."""
    if dry_run:
        return dict(
            status="ok",
            dry=True,
            oom_triggered=True,
            target_pool_cap_mib=target_mib,
            effective_usable_cap_mib=target_mib - 420.0,
            peak_allocated_MiB=round(target_mib * 0.85, 2),
            peak_reserved_MiB=float(target_mib),
        )
    import torch

    torch.cuda.init()
    free_init, total_init = torch.cuda.mem_get_info(0)
    total_prop = torch.cuda.get_device_properties(0).total_memory
    ctx_mib = (total_init - free_init) / MIB
    fraction = (target_mib * MIB) / total_prop
    torch.cuda.set_per_process_memory_fraction(fraction, 0)

    chunks = []
    oom_msg = None
    try:
        block_bytes = 256 * MIB
        for _ in range((target_mib // 256) + 8):
            chunks.append(torch.empty((block_bytes // 2,), dtype=torch.float16, device="cuda:0"))
    except torch.OutOfMemoryError as exc:
        oom_msg = str(exc)
    finally:
        chunks.clear()
        torch.cuda.synchronize()

    c.require(oom_msg is not None, f"Smoke test failed to trigger OutOfMemoryError under {target_mib} MiB cap")
    return dict(
        status="ok",
        dry=False,
        oom_triggered=True,
        error=oom_msg,
        target_pool_cap_mib=target_mib,
        effective_usable_cap_mib=round(target_mib - ctx_mib, 2),
        fraction_applied=fraction,
        total_device_mib=round(total_prop / MIB, 2),
        init_context_overhead_mib=round(ctx_mib, 2),
        allocator_conf=os.environ.get("PYTORCH_CUDA_ALLOC_CONF") or "default",
        peak_allocated_MiB=round(torch.cuda.max_memory_allocated() / MIB, 2),
        peak_reserved_MiB=round(torch.cuda.max_memory_reserved() / MIB, 2),
    )


def main():
    if "--smoke-test" in sys.argv[1:]:
        p = argparse.ArgumentParser(description="C3 synthetic OOM smoke test")
        p.add_argument("--smoke-test", action="store_true")
        p.add_argument("--target-mib", type=int, default=2048)
        p.add_argument("--dry-run", action="store_true")
        args = p.parse_args()
        res = run_smoke_test(target_mib=args.target_mib, dry_run=args.dry_run)
        print(json.dumps(res, indent=2), flush=True)
        return

    source, target = map(Path, sys.argv[1:])
    job = c.read(source)
    result = mock(job) if job.get("dry", False) else run_real(job)
    c.write(target, dict(result, id=job["id"], cell=job["cell"], mode=job["mode"], run_id=job["run_id"], job_sha=c.fingerprint(job)))


if __name__ == "__main__":
    main()
