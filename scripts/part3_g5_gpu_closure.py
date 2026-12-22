"""Commit 28A: self-contained GPU closure probes (P1-P4) for final audit closure.

Probes:
  p1 (venv_modern, transformers 4.57.1):
      Lean + C++ memory-history peak tensor snapshots for 5 all-arm chunk_prefill cells.
  p2 (gate0_venv, transformers 4.45.0.dev0):
      Eq. (2) rotary transient Gamma test at unshared J=24 (arm="capture") on 3 clips
      plus direct _set_cos_sin_cache & peak snapshots on clip 84 (J=1 vs J=24).
  p3 (gate0_venv, transformers 4.45.0.dev0):
      20 cold-load cos_cached/inv_freq ULP diagnostics + clean isolated retries of
      guarded G1 (492-saturated20/140) and G3 (158-0.5b-f16-kv16000-all).
  p4 (gate0_venv, transformers 4.45.0.dev0):
      Multi-clip 7B 4K F=16 alternating-order timing (all vs native) on clips 245, 408, 227.
"""

from __future__ import annotations

import argparse
import hashlib
import inspect
import json
import math
import os
import re
import subprocess
import sys
import tempfile
import time
import traceback
import zipfile
from collections import defaultdict
from pathlib import Path
from unittest.mock import patch

import path_c_common as pc
import streaming_memory_model as sm

ROOT = pc.ROOT
DATA = Path(os.environ.get("PART3_ROOT", "/root/autodl-tmp"))
OUT = ROOT / "evidence/archives/part3_gpu_closure_2026_12"
PLAN_PATH = OUT / "protocol.json"
ARCHIVE_NAME = "path_d_g5_gpu_closure.zip"
PROBES = ("p1", "p2", "p3", "p4")
MIB = 1 << 20


def encode(obj) -> bytes:
    return (json.dumps(obj, sort_keys=True, indent=2, allow_nan=False) + "\n").encode("utf-8")


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def write_atomic(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_bytes(data)
    tmp.replace(path)


def _format_frames(frames: list[dict], limit: int = 8) -> list[str]:
    out = []
    for fr in frames or []:
        fn = str(fr.get("filename", "")).replace("\\", "/")
        if "/transformers/" in fn:
            fn = "transformers/" + fn.split("/transformers/", 1)[1]
        elif "/torch/" in fn:
            fn = "torch/" + fn.split("/torch/", 1)[1]
        elif "/HERMES/" in fn:
            fn = "HERMES/" + fn.split("/HERMES/", 1)[1]
        out.append(f"{fn}:{fr.get('line')}:{fr.get('name')}")
        if len(out) >= limit:
            break
    return out


def _is_resident_load(frames: list[dict]) -> bool:
    for fr in frames or []:
        fn = str(fr.get("filename", "")).replace("\\", "/")
        name = str(fr.get("name", ""))
        if name in ("from_pretrained", "_load_pretrained_model", "load_state_dict", "load_backbone", "load_model"):
            return True
        if "modeling_utils.py" in fn and ("load" in name or "from_pretrained" in name):
            return True
    return False


def analyze_memory_snapshot(snap: dict, reported_peak_mib: float) -> dict:
    """Reconstruct exact peak live blocks from C++ device_traces[0] without Dispatch overhead."""
    traces = snap.get("device_traces") or []
    events = traces[0] if traces else []
    reported_bytes = round(reported_peak_mib * MIB)

    def replay_events(free_action: str):
        live: dict[int, tuple[int, list[dict], int]] = {}
        cur = 0
        peak_val = 0
        peak_idx = -1
        for idx, ev in enumerate(events):
            act = ev.get("action")
            addr = ev.get("addr")
            size = int(ev.get("size", 0) or 0)
            if act == "alloc":
                if addr in live:
                    cur -= live[addr][0]
                live[addr] = (size, ev.get("frames") or [], idx)
                cur += size
                if cur > peak_val:
                    peak_val = cur
                    peak_idx = idx
            elif act == free_action and addr in live:
                cur -= live.pop(addr)[0]
        return peak_val, peak_idx

    best_mode = None
    best_diff = None
    best_peak = 0
    best_idx = -1
    for mode in ("free_requested", "free_completed"):
        pval, pidx = replay_events(mode)
        diff = abs(pval - reported_bytes)
        if best_diff is None or diff < best_diff:
            best_mode, best_diff, best_peak, best_idx = mode, diff, pval, pidx

    # Second pass up to best_idx to materialize the exact live block set at peak.
    live: dict[int, tuple[int, list[dict], int]] = {}
    for idx, ev in enumerate(events):
        act = ev.get("action")
        addr = ev.get("addr")
        size = int(ev.get("size", 0) or 0)
        if act == "alloc":
            live[addr] = (size, ev.get("frames") or [], idx)
        elif act == best_mode and addr in live:
            live.pop(addr)
        if idx == best_idx:
            break

    resident_bytes = 0
    non_resident = []
    grouped: dict[tuple[int, tuple[str, ...]], list[int]] = defaultdict(lambda: [0, 0])
    for addr, (size, frames, alloc_idx) in live.items():
        if _is_resident_load(frames):
            resident_bytes += size
        else:
            fshort = _format_frames(frames, limit=8)
            non_resident.append(
                {
                    "addr": int(addr),
                    "alloc_event_idx": int(alloc_idx),
                    "size_bytes": int(size),
                    "size_mib": round(size / MIB, 4),
                    "frames": fshort,
                }
            )
            key = (int(size), tuple(fshort[:4]))
            grouped[key][0] += 1
            grouped[key][1] += int(size)

    non_resident.sort(key=lambda r: r["size_bytes"], reverse=True)
    grouped_rows = [
        {
            "count": cnt,
            "unit_bytes": size,
            "unit_mib": round(size / MIB, 4),
            "total_bytes": tot,
            "total_mib": round(tot / MIB, 4),
            "frames": list(f4),
        }
        for (size, f4), (cnt, tot) in grouped.items()
    ]
    grouped_rows.sort(key=lambda r: r["total_bytes"], reverse=True)

    return {
        "trace_event_count": len(events),
        "free_semantics_used": best_mode,
        "peak_event_idx": int(best_idx),
        "reported_peak_mib": round(reported_peak_mib, 4),
        "reconstructed_peak_bytes": int(best_peak),
        "reconstructed_peak_mib": round(best_peak / MIB, 4),
        "peak_reconstruction_diff_mib": round((best_peak - reported_bytes) / MIB, 4),
        "resident_load_bytes": int(resident_bytes),
        "resident_load_mib": round(resident_bytes / MIB, 4),
        "non_resident_peak_bytes": int(sum(r["size_bytes"] for r in non_resident)),
        "non_resident_peak_mib": round(sum(r["size_bytes"] for r in non_resident) / MIB, 4),
        "non_resident_block_count": len(non_resident),
        "top_non_resident_blocks": non_resident[:40],
        "grouped_non_resident_blocks": grouped_rows[:40],
    }


def build_plan(p4_pairs_per_order: int = 3) -> dict:
    """Build deterministic execution plan for Probes P1-P4 (CPU-only, offline)."""
    parent = pc.read(pc.PARENT_PREPARED_JSON)["models"]
    c4_jobs = {r["cell"]: r for r in pc.jobs("c4") if r["mode"] == "lean"}
    c2_jobs = {r["cell"]: r for r in pc.jobs("c2") if r["mode"] == "attribution"}
    part3_plan = pc.read(ROOT / "docs/part3_preregistration.json")
    g1_by_id = {r["id"]: r for r in part3_plan["jobs"]["g1"]}
    g3_by_id = {r["id"]: r for r in part3_plan["jobs"]["g3"]}
    g4_by_id = {r["id"]: r for r in part3_plan["jobs"]["g4"]}

    jobs: dict[str, list[dict]] = {p: [] for p in PROBES}

    # --- P1: 4.57.1 chunk_prefill peak tensor snapshots (5 cells x lean/traced = 10 jobs) ---
    p1_specs = [
        ("245-0.5b-f16-kv16000-all", 245, "0.5b", 16, 16000, "all", "parent"),
        ("349-1b-f16-kv16000-all", 349, "1b", 16, 16000, "all", "g4"),
        ("245-1b-f16-kv50000-all", 245, "1b", 16, 50000, "all", "c4"),
        ("245-7b-f16-kv50000-all", 245, "7b", 16, 50000, "all", "parent"),
        ("245-8b-f16-kv50000-all", 245, "8b", 16, 50000, "all", "c4"),
    ]
    for cell_key, sample, model, frames, budget, arm, src in p1_specs:
        if src == "parent":
            spec = parent[model][str(sample)]
            prefix, schedule = spec["prefix"], spec["schedule"]
            prompts, questions = spec["prompts"], spec["questions"]
        elif src == "c4":
            c4_key = f"iv3-{sample}-{model}-f{frames}-kv{budget}-{arm}"
            row = c4_jobs[c4_key]
            prefix, schedule = row["prefix"], row["schedule"]
            prompts, questions = row["prompts"], row["questions"]
        else:
            row = g4_by_id["test-349-1b-16000-all"]
            prefix, schedule = row["prefix"], row["schedule"]
            prompts = [" ".join(["yes"] * q) for _, q in schedule]
            questions = list(prompts)
        for trace_mode in ("lean", "traced"):
            jobs["p1"].append(
                {
                    "id": f"p1-{cell_key}-{trace_mode}",
                    "probe": "p1",
                    "venv": "venv_modern",
                    "cell": cell_key,
                    "sample": sample,
                    "model": model,
                    "frames": frames,
                    "budget": budget,
                    "arm": arm,
                    "prefix": prefix,
                    "schedule": schedule,
                    "prompts": prompts,
                    "questions": questions,
                    "trace": trace_mode == "traced",
                }
            )

    # --- P2: Eq. (2) Gamma at unshared J=24 (3 clips x 2 arms) + clip-84 snapshots (J=1 & J=24) ---
    for sample in (84, 370, 177):
        for arm_tag in ("time322-344", "time326-344"):
            g1_row = g1_by_id[f"{sample}-{arm_tag}"]
            sched = g1_row["schedule"]
            prompts = [" ".join(["yes"] * q) for _, q in sched]
            jobs["p2"].append(
                {
                    "id": f"p2-{sample}-{arm_tag}-j24",
                    "probe": "p2",
                    "venv": "gate0_venv",
                    "cell": f"{sample}-0.5b-f8-kv4000-capture",
                    "sample": sample,
                    "model": "0.5b",
                    "frames": 8,
                    "budget": 4000,
                    "arm": "capture",
                    "prefix": 13,
                    "schedule": sched,
                    "prompts": prompts,
                    "questions": list(prompts),
                    "trace": False,
                    "timing_arm": arm_tag,
                    "rope_copies": 24,
                }
            )
    for rope_arm, j_label, copies in (("all", "j1", 1), ("capture", "j24", 24)):
        for arm_tag in ("time322-344", "time326-344"):
            g1_row = g1_by_id[f"84-{arm_tag}"]
            sched = g1_row["schedule"]
            prompts = [" ".join(["yes"] * q) for _, q in sched]
            jobs["p2"].append(
                {
                    "id": f"p2-84-{arm_tag}-{j_label}-trace",
                    "probe": "p2",
                    "venv": "gate0_venv",
                    "cell": f"84-0.5b-f8-kv4000-{rope_arm}",
                    "sample": 84,
                    "model": "0.5b",
                    "frames": 8,
                    "budget": 4000,
                    "arm": rope_arm,
                    "prefix": 13,
                    "schedule": sched,
                    "prompts": prompts,
                    "questions": list(prompts),
                    "trace": True,
                    "timing_arm": arm_tag,
                    "rope_copies": copies,
                }
            )

    # --- P3: 20 cold-load cos_cached diagnostics + 3 clean retries (492-sat20/140, 158 G3) ---
    for src_cell in ("113-0.5b-f8-kv4000-all", "132-0.5b-f16-kv16000-all"):
        row = c2_jobs[src_cell]
        for rep in range(10):
            jobs["p3"].append(
                {
                    "id": f"p3-load-{src_cell}-r{rep:02d}",
                    "probe": "p3",
                    "venv": "gate0_venv",
                    "subkind": "cold_load_diag",
                    "cell": src_cell,
                    "sample": row["sample"],
                    "model": row["model"],
                    "frames": row["frames"],
                    "budget": row["budget"],
                    "arm": row["arm"],
                    "prefix": row["prefix"],
                    "schedule": row["schedule"],
                }
            )
    for arm_tag in ("saturated20", "saturated140"):
        g1_row = g1_by_id[f"492-{arm_tag}"]
        sched = g1_row["schedule"]
        prompts = [" ".join(["yes"] * q) for _, q in sched]
        jobs["p3"].append(
            {
                "id": f"p3-retry-g1-492-{arm_tag}",
                "probe": "p3",
                "venv": "gate0_venv",
                "subkind": "retry_g1",
                "cell": g1_row["cell"],
                "sample": 492,
                "model": "0.5b",
                "frames": 16,
                "budget": 16000,
                "arm": "all",
                "prefix": 13,
                "schedule": sched,
                "prompts": prompts,
                "questions": list(prompts),
            }
        )
    g3_158 = g3_by_id["158-0.5b-f16-kv16000-all"]
    jobs["p3"].append(
        {
            "id": "p3-retry-g3-158-0.5b-f16-kv16000-all",
            "probe": "p3",
            "venv": "gate0_venv",
            "subkind": "retry_g3",
            "cell": g3_158["cell"],
            "sample": g3_158["sample"],
            "model": g3_158["model"],
            "frames": g3_158["frames"],
            "budget": g3_158["budget"],
            "arm": g3_158["arm"],
            "prefix": g3_158["prefix"],
            "schedule": g3_158["schedule"],
        }
    )

    # --- P4: Multi-clip 7B 4K F=16 alternating-order timing on clips 245, 408, 227 ---
    for sample in (245, 408, 227):
        spec = parent["7b"][str(sample)]
        for order_name, arm_pair in (("native_first", ("native", "all")), ("stack_first", ("all", "native"))):
            for pair_idx in range(p4_pairs_per_order):
                for pos_idx, arm in enumerate(arm_pair):
                    jobs["p4"].append(
                        {
                            "id": f"p4-{sample}-7b-kv4000-{order_name}-p{pair_idx}-{pos_idx}-{arm}",
                            "probe": "p4",
                            "venv": "gate0_venv",
                            "cell": f"{sample}-7b-f16-kv4000-{arm}",
                            "sample": sample,
                            "model": "7b",
                            "frames": 16,
                            "budget": 4000,
                            "arm": arm,
                            "order": order_name,
                            "pair_idx": pair_idx,
                            "pos_idx": pos_idx,
                            "prefix": spec["prefix"],
                            "schedule": spec["schedule"],
                            "prompts": spec["prompts"],
                            "questions": spec["questions"],
                        }
                    )

    return {
        "schema": "part3_g5_gpu_closure_v1",
        "p4_pairs_per_order": p4_pairs_per_order,
        "script_sha256": sha(Path(__file__).read_bytes().replace(b"\r\n", b"\n")),
        "counts": {k: len(v) for k, v in jobs.items()},
        "jobs": jobs,
    }


def _verify_prompts(tok, job: dict) -> list[int]:
    if [len(tok(p, add_special_tokens=False).input_ids) for p in job["prompts"]] != [
        q for _, q in job["schedule"]
    ]:
        # Parent prepared prompts include chat-template formatting; check raw tokenizer length.
        if [len(tok(p).input_ids) for p in job["prompts"]] != [q for _, q in job["schedule"]]:
            raise ValueError(f"Prompt token length drift on {job['id']}")
    return [tok.eos_token_id]


def _stage_and_hash(sample: int, max_cutoff: int, folder: Path) -> tuple[str, str]:
    from run_streaming_gate1 import stage_clip

    media = DATA / "memory-study/media" / f"sample_{sample}_real.mp4"
    if not media.is_file():
        raise FileNotFoundError(f"Missing staged MP4: {media}")
    stage_clip(media, folder, max(32, max_cutoff))
    fpath = folder / "frames.npy"
    digest = hashlib.sha256()
    with fpath.open("rb") as src:
        for buf in iter(lambda: src.read(1 << 20), b""):
            digest.update(buf)
    return str(fpath), digest.hexdigest()


def run_p1(job: dict) -> dict:
    import path_c_c1_worker as ov
    import path_c_c4_worker as iv
    import part3_g4_modern_prospective as g4
    import torch
    from transformers import AutoTokenizer

    model = job["model"]
    ckpt = str(pc.model_dir(DATA, "c1" if model in sm.MODELS else "c4", model))
    prov = g4.provenance(ckpt)
    if model in sm.MODELS and prov["revision"] != pc.LLAVA_REVISIONS[model]:
        raise ValueError("OneVision revision changed")
    tok = AutoTokenizer.from_pretrained(ckpt, local_files_only=True)
    eos = _verify_prompts(tok, job)
    worker = ov if model in sm.MODELS else iv
    repo = (pc.LLAVA_REPOS | pc.INTERNVL_REPOS)[model]

    with tempfile.TemporaryDirectory(dir=DATA) as tmp:
        frames_path, frames_sha = _stage_and_hash(job["sample"], job["schedule"][-1][0], Path(tmp))
        run_job = dict(
            job,
            checkpoint=ckpt,
            frames_path=frames_path,
            repo=repo,
            eos=eos,
            mode="lean",
        )
        if job["trace"]:
            torch.cuda.memory._record_memory_history(max_entries=500000)
        try:
            out = worker.run_real(run_job)
            snap_summary = None
            if job["trace"]:
                snap = torch.cuda.memory._snapshot()
                snap_summary = analyze_memory_snapshot(snap, float(out["peak_allocated_MiB"]))
        finally:
            if job["trace"]:
                torch.cuda.memory._record_memory_history(enabled=None)
    return {
        "status": out.get("status", "ok"),
        "frames_sha256": frames_sha,
        "provenance": prov,
        "peak_allocated_MiB": out.get("peak_allocated_MiB"),
        "peak_reserved_MiB": out.get("peak_reserved_MiB"),
        "raw_out": {k: v for k, v in out.items() if k not in ("chunks",)},
        "snapshot_analysis": snap_summary,
    }


def run_p2(job: dict) -> dict:
    import part3_g1_timing_causality as g1
    import streaming_memory_worker as worker
    import torch
    from transformers import AutoTokenizer

    ckpt = str(pc.model_dir(DATA, "c2", job["model"]))
    tok = AutoTokenizer.from_pretrained(ckpt, local_files_only=True)
    eos = _verify_prompts(tok, job)
    rope_growth_events = []

    orig_load = worker.load_backbone

    def wrapped_load(torch_mod, load_job):
        model, processor = orig_load(torch_mod, load_job)
        rotaries = list(dict.fromkeys(layer.self_attn.rotary_emb for layer in model.language_model.model.layers))
        layer_map = defaultdict(list)
        for idx, layer in enumerate(model.language_model.model.layers):
            layer_map[id(layer.self_attn.rotary_emb)].append(idx)
        for rotary in rotaries:
            orig_set = rotary._set_cos_sin_cache

            def tracked_set(*a, _orig=orig_set, _rot=rotary, **kw):
                old_rows = int(_rot.cos_cached.shape[0])
                torch_mod.cuda.synchronize()
                before_alloc = int(torch_mod.cuda.memory_allocated())
                before_peak = int(torch_mod.cuda.max_memory_allocated())
                res = _orig(*a, **kw)
                torch_mod.cuda.synchronize()
                after_alloc = int(torch_mod.cuda.memory_allocated())
                after_peak = int(torch_mod.cuda.max_memory_allocated())
                new_rows = int(_rot.cos_cached.shape[0])
                rope_growth_events.append(
                    {
                        "layers": layer_map[id(_rot)],
                        "old_rows": old_rows,
                        "new_rows": new_rows,
                        "alloc_before_bytes": before_alloc,
                        "alloc_after_bytes": after_alloc,
                        "delta_after_bytes": after_alloc - before_alloc,
                        "max_before_bytes": before_peak,
                        "max_after_bytes": after_peak,
                        "new_peak_bytes": max(0, after_peak - before_peak),
                    }
                )
                return res

            rotary._set_cos_sin_cache = tracked_set
        return model, processor

    with tempfile.TemporaryDirectory(dir=DATA) as tmp:
        frames_path, frames_sha = _stage_and_hash(job["sample"], job["schedule"][-1][0], Path(tmp))
        run_job = dict(
            job,
            checkpoint=ckpt,
            frames_path=frames_path,
            eos=eos,
            mode="attribution",
        )
        if job["trace"]:
            torch.cuda.memory._record_memory_history(max_entries=500000)
        try:
            with patch.object(worker, "load_backbone", wrapped_load):
                out = g1.run(run_job)
            snap_summary = None
            if job["trace"]:
                snap = torch.cuda.memory._snapshot()
                cp_peak = float(out["stages"]["chunk_prefill"]["peak_allocated_MiB"])
                snap_summary = analyze_memory_snapshot(snap, cp_peak)
        finally:
            if job["trace"]:
                torch.cuda.memory._record_memory_history(enabled=None)
    return {
        "status": out.get("status", "ok"),
        "frames_sha256": frames_sha,
        "winner": out.get("winner"),
        "cp_minus_vt": out.get("cp_minus_vt"),
        "peak_allocated_MiB": out.get("peak_allocated_MiB"),
        "peak_reserved_MiB": out.get("peak_reserved_MiB"),
        "stages": out.get("stages"),
        "peak_rope": out.get("peak_rope"),
        "rope_growth_events": rope_growth_events,
        "snapshot_analysis": snap_summary,
    }


def _ranks_16(tensor):
    import torch

    v = tensor.detach().cpu().contiguous().view(torch.int16).int()
    return torch.where(v < 0, -32768 - v, v)


def run_p3(job: dict) -> dict:
    import part3_g1_timing_causality as g1
    import part3_g3_maxshape_probe as g3
    import streaming_memory_worker as worker
    import torch
    from inference.llavaov_hermes import LlavaOneVision_Hermes as Model
    from transformers import AutoTokenizer

    subkind = job["subkind"]
    if subkind == "cold_load_diag":
        ckpt = str(pc.model_dir(DATA, "c2", job["model"]))
        diag = {
            "gpu_name": torch.cuda.get_device_name(0),
            "allow_tf32_matmul": bool(torch.backends.cuda.matmul.allow_tf32),
            "allow_tf32_cudnn": bool(torch.backends.cudnn.allow_tf32),
            "cudnn_deterministic": bool(torch.backends.cudnn.deterministic),
            "deterministic_algorithms": bool(torch.are_deterministic_algorithms_enabled()),
            "cublas_workspace_config": os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
        }
        orig_share = Model._share_qwen2_rope_tables
        forensics = {}

        def inspected_share(self):
            layers = self.language_model.model.layers
            rotaries = [l.self_attn.rotary_emb for l in layers]
            torch.cuda.synchronize()
            per_buf = {}
            for name in ("inv_freq", "cos_cached", "sin_cached"):
                arrs = [getattr(r, name) for r in rotaries]
                ref = arrs[0]
                shas = [
                    pc.digest(x.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes())
                    for x in arrs
                ]
                entry = {
                    "dtype": str(ref.dtype),
                    "device": str(ref.device),
                    "shape": list(ref.shape),
                    "unique_sha256_count": len(set(shas)),
                    "layer0_sha256": shas[0],
                    "mismatch_layers": [i for i, h in enumerate(shas) if h != shas[0]],
                }
                if ref.dtype in (torch.float16, torch.bfloat16):
                    r0 = _ranks_16(ref)
                    entry["max_ulp_vs_layer0"] = [int((_ranks_16(x) - r0).abs().max()) for x in arrs]
                else:
                    r0 = ref.detach().cpu().float()
                    entry["max_abs_diff_vs_layer0"] = [float((x.detach().cpu().float() - r0).abs().max()) for x in arrs]
                per_buf[name] = entry

            # Recompute cos/sin freshly on GPU from layer-0 inv_freq to test deterministic math vs load state.
            ref_rot = rotaries[0]
            seq_len = int(ref_rot.cos_cached.shape[0])
            t = torch.arange(seq_len, device=ref_rot.inv_freq.device, dtype=torch.int64).type_as(ref_rot.inv_freq)
            freqs = torch.outer(t, ref_rot.inv_freq)
            emb = torch.cat((freqs, freqs), dim=-1)
            cos_re = emb.cos().to(ref_rot.cos_cached.dtype)
            sin_re = emb.sin().to(ref_rot.sin_cached.dtype)
            diag["buffers"] = per_buf
            diag["recomputed_vs_layer0_max_ulp"] = {
                "cos": int((_ranks_16(cos_re) - _ranks_16(ref_rot.cos_cached)).abs().max()),
                "sin": int((_ranks_16(sin_re) - _ranks_16(ref_rot.sin_cached)).abs().max()),
            }
            if per_buf["cos_cached"]["mismatch_layers"]:
                bad_i = per_buf["cos_cached"]["mismatch_layers"][0]
                diag["recomputed_vs_first_mismatch_max_ulp"] = {
                    "layer": bad_i,
                    "cos": int((_ranks_16(cos_re) - _ranks_16(rotaries[bad_i].cos_cached)).abs().max()),
                    "sin": int((_ranks_16(sin_re) - _ranks_16(rotaries[bad_i].sin_cached)).abs().max()),
                }
            try:
                return orig_share(self)
            except ValueError as exc:
                if "Shared RoPE requires identical" in str(exc):
                    forensics["guard_forensics"] = pc.inspect_rope_mismatch(self)
                    forensics["guard_error"] = str(exc)
                raise

        with patch.object(Model, "_share_qwen2_rope_tables", inspected_share):
            try:
                with torch.inference_mode():
                    worker.load_backbone(torch, dict(job, checkpoint=ckpt))
                status = "ok"
            except ValueError as exc:
                if "Shared RoPE requires identical" not in str(exc):
                    raise
                status = "guard"
        return {"status": status, "diag": diag, "forensics": forensics or None}

    if subkind == "retry_g1":
        ckpt = str(pc.model_dir(DATA, "c2", job["model"]))
        tok = AutoTokenizer.from_pretrained(ckpt, local_files_only=True)
        eos = _verify_prompts(tok, job)
        forensics = {}
        with tempfile.TemporaryDirectory(dir=DATA) as tmp:
            frames_path, frames_sha = _stage_and_hash(job["sample"], job["schedule"][-1][0], Path(tmp))
            run_job = dict(job, checkpoint=ckpt, frames_path=frames_path, eos=eos, mode="attribution")
            with pc.capture_rope_guard_forensics(forensics):
                out = g1.run(run_job)
        return dict(out, frames_sha256=frames_sha, forensics=forensics or None)

    if subkind == "retry_g3":
        forensics = {}
        with pc.capture_rope_guard_forensics(forensics):
            out = g3.run(dict(job))
        return dict(out, forensics=forensics or None)

    raise ValueError(f"Unknown p3 subkind: {subkind}")


def run_p4(job: dict) -> dict:
    import path_b_worker as pbw
    import torch

    ckpt = str(pc.model_dir(DATA, "c2", job["model"]))
    run_job = dict(job, checkpoint=ckpt, mode="latency")
    if "frames_path" not in run_job or not Path(run_job["frames_path"]).is_file():
        with tempfile.TemporaryDirectory(dir=DATA) as tmp:
            fpath, fsha = _stage_and_hash(job["sample"], job["schedule"][-1][0], Path(tmp))
            run_job["frames_path"] = fpath
            with torch.inference_mode():
                out = pbw.latency(torch, run_job)
            return dict(out, frames_sha256=fsha)
    with torch.inference_mode():
        out = pbw.latency(torch, run_job)
    return dict(out, frames_sha256=job.get("frames_sha256"))


def run_worker(probe: str, job: dict, target: Path, protocol_sha: str) -> None:
    import part3_g1_timing_causality as g1

    meta = g1.environment("g4" if probe == "p1" else "g1")
    start = time.perf_counter()
    try:
        runner = {"p1": run_p1, "p2": run_p2, "p3": run_p3, "p4": run_p4}[probe]
        result = runner(job)
    except Exception as exc:
        import torch

        if isinstance(exc, torch.OutOfMemoryError):
            status = "oom"
        elif "Shared RoPE requires identical" in str(exc):
            status = "guard"
        else:
            raise
        result = {"status": status, "error": str(exc), "trace": traceback.format_exc()}
    payload = {
        "id": job["id"],
        "probe": probe,
        "versions": meta,
        "elapsed_s": time.perf_counter() - start,
        "protocol": protocol_sha,
        "result": result,
    }
    write_atomic(target, encode(payload))


def bundle_all(plan: dict, protocol_bytes: bytes) -> dict:
    protocol_sha = sha(protocol_bytes)
    files = {"protocol.json": protocol_bytes}
    for probe in PROBES:
        folder = OUT / probe
        for j in plan["jobs"][probe]:
            rel = f"{probe}/{j['id']}.json"
            p = folder / f"{j['id']}.json"
            if not p.is_file():
                raise FileNotFoundError(f"Missing receipt before bundle: {p}")
            data = p.read_bytes()
            rec = json.loads(data)
            if rec.get("id") != j["id"] or rec.get("protocol") != protocol_sha:
                raise ValueError(f"Receipt protocol/id mismatch: {rel}")
            files[rel] = data
    checks = {name: sha(data) for name, data in files.items()}
    archive = OUT / ARCHIVE_NAME
    tmp = archive.with_suffix(".zip.tmp")
    with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as z:
        for name in sorted(files):
            z.writestr(name, files[name])
        z.writestr("sha256.json", encode(checks))
    tmp.replace(archive)

    with zipfile.ZipFile(archive) as z:
        assert z.testzip() is None
        embedded = json.loads(z.read("sha256.json"))
        assert embedded == checks
        assert all(sha(z.read(n)) == d for n, d in checks.items())
    outer = {ARCHIVE_NAME: sha(archive.read_bytes())}
    write_atomic(OUT / "sha256.json", encode(outer))
    return outer


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--probe", choices=[*PROBES, "all"], default="all")
    parser.add_argument("--p4-pairs-per-order", type=int, default=3)
    parser.add_argument("--worker", type=int)
    parser.add_argument("--shared-frames-path")
    parser.add_argument("--shared-frames-sha")
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--dry-run", action="store_true")
    action.add_argument("--execute", action="store_true")
    action.add_argument("--bundle", action="store_true")
    args = parser.parse_args()

    plan = build_plan(p4_pairs_per_order=args.p4_pairs_per_order)
    protocol_bytes = encode(plan)
    protocol_sha = sha(protocol_bytes)

    if args.dry_run:
        total = sum(plan["counts"].values())
        print(f"schema={plan['schema']} protocol_sha={protocol_sha} total_jobs={total}")
        for p in PROBES:
            rows = plan["jobs"][p]
            venv = rows[0]["venv"] if rows else "n/a"
            clips = sorted({r["sample"] for r in rows})
            print(f"  {p}: {len(rows):2d} jobs | venv={venv:11s} | clips={clips}")
            for r in rows[:3]:
                print(f"      - {r['id']}")
            if len(rows) > 3:
                print(f"      ... ({len(rows) - 3} more)")
        return

    if args.bundle:
        if PLAN_PATH.is_file():
            protocol_bytes = PLAN_PATH.read_bytes()
            plan = json.loads(protocol_bytes)
        outer = bundle_all(plan, protocol_bytes)
        print("BUNDLED OK:", outer)
        return

    # --execute
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    OUT.mkdir(parents=True, exist_ok=True)
    if PLAN_PATH.is_file():
        existing = PLAN_PATH.read_bytes()
        if existing != protocol_bytes:
            raise ValueError("Existing protocol.json differs from current script plan")
    else:
        write_atomic(PLAN_PATH, protocol_bytes)

    if args.worker is not None:
        if args.probe == "all":
            parser.error("--worker requires a specific --probe {p1,p2,p3,p4}")
        row = dict(plan["jobs"][args.probe][args.worker])
        if args.shared_frames_path:
            row["frames_path"] = args.shared_frames_path
            row["frames_sha256"] = args.shared_frames_sha
        target = OUT / args.probe / f"{row['id']}.json"
        run_worker(args.probe, row, target, protocol_sha)
        return

    target_probes = PROBES if args.probe == "all" else (args.probe,)
    for probe in target_probes:
        rows = plan["jobs"][probe]
        folder = OUT / probe
        folder.mkdir(parents=True, exist_ok=True)

        # Stage each clip once for P4 so 12 runs/clip do not re-decode MP4 repeatedly.
        if probe == "p4":
            by_clip = defaultdict(list)
            for idx, r in enumerate(rows):
                by_clip[r["sample"]].append((idx, r))
            for sample, clip_rows in by_clip.items():
                pending = [
                    (idx, r)
                    for idx, r in clip_rows
                    if not (folder / f"{r['id']}.json").is_file()
                ]
                if not pending:
                    continue
                with tempfile.TemporaryDirectory(dir=DATA) as tmp:
                    max_cut = max(r["schedule"][-1][0] for _, r in pending)
                    fpath, fsha = _stage_and_hash(sample, max_cut, Path(tmp))
                    for idx, r in pending:
                        print(f"[p4] {idx+1}/{len(rows)} {r['id']}", flush=True)
                        env = os.environ.copy()
                        for k in ("PYTORCH_ALLOC_CONF", "PYTORCH_CUDA_ALLOC_CONF"):
                            env.pop(k, None)
                        subprocess.run(
                            [
                                sys.executable,
                                str(Path(__file__).resolve()),
                                "--execute",
                                "--probe",
                                "p4",
                                "--p4-pairs-per-order",
                                str(args.p4_pairs_per_order),
                                "--worker",
                                str(idx),
                                "--shared-frames-path",
                                fpath,
                                "--shared-frames-sha",
                                fsha,
                            ],
                            cwd=ROOT,
                            env=env,
                            check=True,
                        )
            continue

        for idx, r in enumerate(rows):
            target = folder / f"{r['id']}.json"
            if target.is_file():
                rec = json.loads(target.read_bytes())
                if rec.get("protocol") != protocol_sha:
                    raise ValueError(f"Protocol mismatch on existing receipt: {target}")
                continue
            print(f"[{probe}] {idx+1}/{len(rows)} {r['id']}", flush=True)
            env = os.environ.copy()
            for k in ("PYTORCH_ALLOC_CONF", "PYTORCH_CUDA_ALLOC_CONF"):
                env.pop(k, None)
            subprocess.run(
                [
                    sys.executable,
                    str(Path(__file__).resolve()),
                    "--execute",
                    "--probe",
                    probe,
                    "--p4-pairs-per-order",
                    str(args.p4_pairs_per_order),
                    "--worker",
                    str(idx),
                ],
                cwd=ROOT,
                env=env,
                check=True,
            )


if __name__ == "__main__":
    main()