"""Shared configuration, frozen matrix loaders, and integrity helpers for Path C."""
from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
import sys
from collections import defaultdict
from contextlib import contextmanager
from pathlib import Path
from zipfile import ZipFile

import path_c_memory_models as pm
import streaming_memory_model as m
from streaming_memory_worker import write_json as write

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
DEFAULT = Path("/root/autodl-tmp")
STAGES = m.STAGES
GUARD = "Shared RoPE requires identical cos_cached buffers across layers"


def parse_nvidia_smi_q(text: str) -> dict:
    """Extract GPU hardware provenance fields (VBIOS, PCI IDs, driver, FB total) from `nvidia-smi -q`."""
    def _first(pat: str):
        match = re.search(pat, text, re.MULTILINE)
        return match.group(1).strip() if match else None

    return dict(
        available=True,
        product_name=_first(r"^\s*Product Name\s*:\s*(.+)$"),
        product_architecture=_first(r"^\s*Product Architecture\s*:\s*(.+)$"),
        vbios_version=_first(r"^\s*VBIOS Version\s*:\s*(.+)$"),
        driver_version=_first(r"^\s*Driver Version\s*:\s*(.+)$"),
        cuda_version=_first(r"^\s*CUDA Version\s*:\s*(.+)$"),
        pci_bus_id=_first(r"^\s*Bus Id\s*:\s*(.+)$"),
        pci_device_id=_first(r"^\s*Device Id\s*:\s*(.+)$"),
        pci_subsystem_id=_first(r"^\s*Sub System Id\s*:\s*(.+)$"),
        fb_memory_total=_first(r"FB Memory Usage[\s\S]*?^\s*Total\s*:\s*(.+)$"),
        raw_sha256=hashlib.sha256(text.encode("utf-8")).hexdigest(),
    )


def gpu_provenance() -> dict:
    """Capture `nvidia-smi -q` hardware provenance without requiring CUDA Python imports."""
    try:
        raw = subprocess.check_output(["nvidia-smi", "-q"], text=True, stderr=subprocess.STDOUT, timeout=10)
        return parse_nvidia_smi_q(raw)
    except Exception as exc:
        return dict(available=False, error=str(exc))


def inspect_rope_mismatch(model) -> dict | None:
    """Inspect Qwen2 rotary buffers across layers to localize any byte-guard divergence."""
    import torch

    layers = getattr(model.language_model.model, "layers", ())
    rotaries = [getattr(layer.self_attn, "rotary_emb", None) for layer in layers]
    if not rotaries:
        return None
    ref = rotaries[0]
    mismatches = []
    for layer_idx, rot in enumerate(rotaries[1:], start=1):
        for name in ("inv_freq", "cos_cached", "sin_cached"):
            rb = getattr(ref, name, None)
            cb = getattr(rot, name, None)
            if rb is None or cb is None:
                mismatches.append(dict(layer=layer_idx, buffer=name, reason="missing_buffer"))
                continue
            if rb.shape != cb.shape or rb.dtype != cb.dtype or rb.device != cb.device:
                mismatches.append(dict(
                    layer=layer_idx,
                    buffer=name,
                    reason="metadata_mismatch",
                    ref_shape=list(rb.shape),
                    buf_shape=list(cb.shape),
                    ref_dtype=str(rb.dtype),
                    buf_dtype=str(cb.dtype),
                    ref_device=str(rb.device),
                    buf_device=str(cb.device),
                ))
                continue
            ru8 = rb.contiguous().view(torch.uint8).reshape(-1)
            cu8 = cb.contiguous().view(torch.uint8).reshape(-1)
            if not torch.equal(ru8, cu8):
                diff_idx = int((ru8 != cu8).nonzero(as_tuple=False)[0].item())
                elem_idx = diff_idx // max(1, rb.element_size())
                coord = []
                rem = elem_idx
                for dim_sz in reversed(rb.shape):
                    coord.append(rem % dim_sz)
                    rem //= dim_sz
                coord.reverse()
                ref_flat = rb.contiguous().reshape(-1)
                buf_flat = cb.contiguous().reshape(-1)
                ref_val = float(ref_flat[elem_idx].item())
                buf_val = float(buf_flat[elem_idx].item())
                mismatches.append(dict(
                    layer=layer_idx,
                    buffer=name,
                    reason="byte_mismatch",
                    shape=list(rb.shape),
                    dtype=str(rb.dtype),
                    differing_bytes=int((ru8 != cu8).sum().item()),
                    first_diff_byte_offset=diff_idx,
                    first_diff_coord=coord,
                    ref_value=ref_val,
                    buf_value=buf_val,
                    abs_diff=abs(ref_val - buf_val),
                ))
                break
    return dict(mismatch_count=len(mismatches), first=mismatches[0] if mismatches else None, mismatches=mismatches[:8])


@contextmanager
def capture_rope_guard_forensics(out_dict: dict):
    """Wrap frozen LlavaOneVision_Hermes._share_qwen2_rope_tables in-memory to log mismatch forensics."""
    from inference.llavaov_hermes import LlavaOneVision_Hermes

    orig = LlavaOneVision_Hermes._share_qwen2_rope_tables

    def wrapped(self):
        try:
            return orig(self)
        except ValueError as exc:
            if "Shared RoPE requires identical" in str(exc):
                out_dict["guard_forensics"] = inspect_rope_mismatch(self)
                out_dict["guard_error"] = str(exc)
            raise

    LlavaOneVision_Hermes._share_qwen2_rope_tables = wrapped
    try:
        yield
    finally:
        LlavaOneVision_Hermes._share_qwen2_rope_tables = orig

REALTIME_JSON = ROOT / "data/streamingbench/streamingbench_realtime.json"
RUN_ZIP = ROOT / "evidence/archives/streaming-memory-32g-2026-12-11/run.zip"
PARENT_PREPARED_JSON = ROOT / "evidence/archives/streaming-memory-32g-2026-12-11/prepared.json"
CAL_SHA256 = "3cd9b030e47adc735e05ee0dbb6ac81d3c276c09f9d3cb13da0bd43b42807952"

MATRICES = {
    "c3": Path(__file__).with_name("path_c3_oom_matrix.json"),
    "c2": Path(__file__).with_name("path_c2_matrix.json"),
    "c1": Path(__file__).with_name("path_c1_matrix.json"),
    "c4": Path(__file__).with_name("path_c4_matrix.json"),
    "c5": Path(__file__).with_name("path_c5_stock24g_matrix.json"),
}

ARCHIVES = {
    "c3": "path_c3_oom.zip",
    "c2": "path_c2_untargeted.zip",
    "c1": "path_c1_modern_rope.zip",
    "c4": "path_c4_internvl.zip",
    "c5": "path_c5_stock24g.zip",
}

ENV_KIND = {
    "c3": "pinned",
    "c2": "pinned",
    "c1": "modern",
    "c4": "modern",
    "c5": "pinned",
}

LLAVA_REPOS = {
    "0.5b": "llava-hf/llava-onevision-qwen2-0.5b-ov-hf",
    "7b": "llava-hf/llava-onevision-qwen2-7b-ov-hf",
}
LLAVA_REVISIONS = {
    "0.5b": "74dd0bf867a4cda7950c17663794267c60cf4b40",
    "7b": "0d50680527681998e456c7b78950205bedd8a068",
}
INTERNVL_REPOS = pm.INTERNVL_REPOS

PINNED_PACKAGES = {
    "torch": "2.10.0+cu128",
    "transformers": "4.45.0.dev0",
    "decord": "0.6.0",
    "tokenizers": "0.19.1",
    "numpy": "1.26.4",
    "accelerate": "0.34.2",
    "huggingface-hub": "0.34.4",
}

MODERN_TARGET_TRANSFORMERS = "4.57.1"
MODERN_TARGET_TORCH = "2.10.0+cu128"


def require(ok, detail):
    if not ok:
        raise ValueError(detail)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def sha_file(path):
    with Path(path).open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def read(path):
    return json.loads(Path(path).read_bytes())


def fingerprint(obj):
    return digest(json.dumps(obj, sort_keys=True, allow_nan=False).encode())


def immutable(path, value):
    path = Path(path)
    if path.exists():
        if read(path) != value:
            raise ValueError(f"Frozen record differs: {path}")
    else:
        write(path, value)


def allocator():
    return {k: os.environ.get(k) for k in ("PYTORCH_ALLOC_CONF", "PYTORCH_CUDA_ALLOC_CONF")}


def script_hashes():
    scripts_dir = Path(__file__).parent
    files = {}
    for p in sorted(scripts_dir.glob("*path_c*.py")):
        if not p.name.startswith("test_") and p.name != "make_path_c_notebook.py":
            files[p.name] = digest(p.read_bytes().replace(b"\r\n", b"\n"))
    for extra in (
        scripts_dir / "streaming_memory_model.py",
        scripts_dir / "streaming_memory_worker.py",
        ROOT / "inference/llavaov_hermes.py",
        ROOT / "inference/reindex_1d.py",
        ROOT / "inference/abstract_hermes.py",
    ):
        files[str(extra.relative_to(ROOT)).replace("\\", "/")] = digest(
            extra.read_bytes().replace(b"\r\n", b"\n")
        )
    return files


def calibration_offsets():
    with ZipFile(RUN_ZIP) as zf:
        raw = zf.read("run/calibration.json")
    require(digest(raw) == CAL_SHA256, "Frozen run/calibration.json hash mismatch")
    return json.loads(raw)["offsets_MiB"]


def realtime_by_sample():
    records = read(REALTIME_JSON)
    by_sid = {}
    for item in records:
        match = re.search(r"sample_(\d+)", item["video_path"])
        require(match is not None, f"Missing sample id in {item['video_path']}")
        by_sid[int(match[1])] = item
    return by_sid


def unique_media_specs():
    """Return all 28 unique MP4 assets required across Workstreams C1-C4."""
    c2 = read(MATRICES["c2"])
    c4 = read(MATRICES["c4"])
    by_sid = {}
    for clip in c2["clips"]:
        sid = int(clip["sample"])
        by_sid[sid] = dict(
            sample=sid,
            filename=clip["filename"],
            shard_archive=clip["shard_archive"],
            video_path=f"sample_{sid}.mp4",
            asset=dict(bytes=int(clip["mp4_bytes"]), sha256=clip["mp4_sha256"]),
        )
    for sid_str, spec in c4["specs"].items():
        sid = int(sid_str)
        entry = dict(
            sample=sid,
            filename=spec["filename"],
            shard_archive=spec["shard_archive"],
            video_path=f"sample_{sid}.mp4",
            asset=dict(bytes=int(spec["mp4_bytes"]), sha256=spec["mp4_sha256"]),
        )
        if sid in by_sid:
            require(by_sid[sid] == entry, f"Conflicting asset spec for sample {sid}")
        by_sid[sid] = entry
    return [by_sid[sid] for sid in sorted(by_sid)]


def model_dir(root, stage, model_key):
    if stage == "c4":
        return Path(root) / "memory-study/models" / f"internvl3-{model_key}-hf"
    return Path(root) / "memory-study/models" / model_key


def _clip_spec_from_realtime(sample, by_sid, prefix=13):
    rec = by_sid[int(sample)]
    prompts = [m.prompt_text(q) for q in rec["conversations"]]
    questions = [q["question"] for q in rec["conversations"]]
    return prompts, questions, rec["conversations"], prefix


def jobs(stage):
    require(stage in MATRICES, f"Unknown Path C stage: {stage}")
    plan = read(MATRICES[stage])
    if stage == "c3":
        parent = read(PARENT_PREPARED_JSON)
        spec_245_05 = parent["models"]["0.5b"]["245"]
        spec_245_7 = parent["models"]["7b"]["245"]
        out = []
        for row in plan["runs"]:
            spec = spec_245_05 if row["model"] == "0.5b" else spec_245_7
            out.append(dict(
                row,
                id=row["run_id"],
                stage="c3",
                mode="lean",
                prefix=spec["prefix"],
                prompts=spec["prompts"],
                questions=spec["questions"],
                schedule=spec["schedule"],
            ))
        return out

    if stage == "c2":
        by_sid = realtime_by_sample()
        clips_by_sid = {int(c["sample"]): c for c in plan["clips"]}
        sample_order = list(dict.fromkeys(
            [int(c["sample"]) for c in plan["clips"]] + [int(r["sample"]) for r in plan["cells"]]
        ))
        cells_by_sample = defaultdict(list)
        for row in plan["cells"]:
            cells_by_sample[int(row["sample"])].append(row)
        out = []
        for sid in sample_order:
            clip = clips_by_sid.get(sid)
            if clip is not None:
                prompts, questions, convs, prefix = _clip_spec_from_realtime(sid, by_sid, prefix=plan["prefix"])
                require([q["end_time"] for q in convs] == [s[0] for s in clip["schedule"]], f"Schedule mismatch {sid}")
            for row in cells_by_sample[sid]:
                if row.get("cohort") == "controlled_schedule_flip":
                    r_prompts = row["prompts"]
                    r_questions = row["questions"]
                    r_sched = row["schedule"]
                    r_prefix = plan["prefix"]
                else:
                    r_prompts, r_questions, r_sched, r_prefix = prompts, questions, clip["schedule"], prefix
                for mode in plan["modes"]:
                    out.append(dict(
                        row,
                        id=f"c2-{row['cell']}-{mode}",
                        stage="c2",
                        mode=mode,
                        prefix=r_prefix,
                        prompts=r_prompts,
                        questions=r_questions,
                        schedule=r_sched,
                    ))
        return out

    if stage == "c5":
        parent = read(PARENT_PREPARED_JSON)
        c2_plan = read(MATRICES["c2"])
        ctrl_by_cell = {r["cell"]: r for r in c2_plan["cells"] if r.get("cohort") == "controlled_schedule_flip"}
        cells_by_sample = defaultdict(list)
        sample_order = []
        for row in plan["cells"]:
            sid = int(row["sample"])
            if sid not in cells_by_sample:
                sample_order.append(sid)
            cells_by_sample[sid].append(row)
        out = []
        for sid in sample_order:
            for row in cells_by_sample[sid]:
                if row["cell"] in ctrl_by_cell:
                    cr = ctrl_by_cell[row["cell"]]
                    spec = dict(prefix=c2_plan["prefix"], prompts=cr["prompts"], questions=cr["questions"], schedule=cr["schedule"])
                else:
                    spec = parent["models"][row["model"]][str(sid)]
                for mode in row["modes"]:
                    out.append(dict(
                        row,
                        id=f"c5-{row['cell']}-{mode}",
                        stage="c5",
                        mode=mode,
                        prefix=spec["prefix"],
                        prompts=spec["prompts"],
                        questions=spec["questions"],
                        schedule=spec["schedule"],
                    ))
        return out

    if stage == "c1":
        parent = read(PARENT_PREPARED_JSON)
        out = []
        for row in plan["cells"]:
            spec = parent["models"][row["model"]][str(row["sample"])]
            for mode in plan["modes"]:
                out.append(dict(
                    row,
                    id=f"c1-{row['cell']}-{mode}",
                    stage="c1",
                    mode=mode,
                    prefix=spec["prefix"],
                    prompts=spec["prompts"],
                    questions=spec["questions"],
                    schedule=spec["schedule"],
                ))
        return out

    if stage == "c4":
        specs = plan["specs"]
        sample_order = list(dict.fromkeys(int(row["sample"]) for row in plan["cells"]))
        cells_by_sample = defaultdict(list)
        for row in plan["cells"]:
            cells_by_sample[int(row["sample"])].append(row)
        out = []
        for sid in sample_order:
            spec = specs[str(sid)]
            for row in cells_by_sample[sid]:
                for mode in plan["modes"]:
                    out.append(dict(
                        row,
                        id=f"c4-{row['cell']}-{mode}",
                        stage="c4",
                        mode=mode,
                        prefix=spec["prefix"],
                        prompts=spec["prompts"],
                        questions=spec["questions"],
                        schedule=spec["schedule"],
                    ))
        return out

    raise AssertionError("Unreachable")


def worker_script_for_stage(stage):
    if stage == "c5":
        return Path(__file__).with_name("path_c_c2_worker.py")
    return Path(__file__).with_name(f"path_c_{stage}_worker.py")


def check_runtime_env(stage, strict=True):
    """Verify interpreter package versions in gate0_venv (pinned) or venv_modern (modern)."""
    import importlib.metadata as metadata
    import torch
    import transformers

    kind = ENV_KIND[stage]
    if strict:
        require(torch.cuda.is_available() and torch.cuda.device_count() == 1, "Expected 1 visible CUDA GPU")
    if kind == "pinned":
        versions = {k: metadata.version(k) for k in PINNED_PACKAGES}
        if strict:
            require(versions == PINNED_PACKAGES, f"gate0_venv mismatch: {versions} vs {PINNED_PACKAGES}")
        return versions
    ver = str(transformers.__version__)
    tver = str(torch.__version__)
    if strict:
        require(tver == MODERN_TARGET_TORCH, f"Expected torch {MODERN_TARGET_TORCH}, got {tver}")
        require(ver.startswith("4.57."), f"Expected transformers 4.57.x, got {ver}")
    return dict(torch=tver, transformers=ver, cuda=str(torch.version.cuda))
