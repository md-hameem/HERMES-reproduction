"""Frozen schedules and shared checks for the Path B companion tools."""
import hashlib
import json
import os
from dataclasses import asdict
from pathlib import Path
from zipfile import ZipFile

import streaming_memory_model as m
import run_streaming_memory_study as study
from streaming_memory_worker import write_json as write

ROOT = study.ROOT
BASE = ROOT / "evidence/archives/streaming-memory-32g-2026-12-11"
CAL = "3cd9b030e47adc735e05ee0dbb6ac81d3c276c09f9d3cb13da0bd43b42807952"
MODES = ("32g_b1_b2a", "24g_b2b")
CLIPS = (453, 245, 227, 16, 193, 408, 228, 111)
GUARD = "Shared RoPE requires identical cos_cached buffers across layers"
MATRIX = Path(__file__).with_name("path_b_matrix.json")
DEFAULT = Path("/root/autodl-tmp")


def require(ok, detail):
    if not ok:
        raise ValueError(detail)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def fingerprint(obj):
    return digest(json.dumps(obj, sort_keys=True, allow_nan=False).encode())


def frozen():
    require(study.sha(BASE / "run.zip") == "b456f90e26e19d0424e2df67b1bb9d5dd6f28301c208dd9034f2bb6791bc9f16",
            "Wrong primary archive")
    with ZipFile(BASE / "run.zip") as z:
        raw = z.read("run/calibration.json")
    require(digest(raw) == CAL, "Wrong frozen calibration")
    manifest = BASE / "prepared.json"
    require(study.sha(manifest) == "96bc2fae87b790b523fa7ad5dce000535d2a548b27f54a171e2ffd72c18593d8",
            "Wrong v1 preparation")
    parent = read(manifest)
    for name, expected in parent["source_sha256"].items():
        data = (ROOT / name).read_bytes()
        require(digest(data.replace(b"\r\n", b"\n") if os.name == "nt" else data) == expected, name)
    return parent, json.loads(raw)["offsets_MiB"]


def matrix():
    parent, offsets = frozen()
    cells = []
    for pair, model, frames, budgets in [
        ((227, 16), "0.5b", 8, (3000, 6000)),
        ((193, 408), "7b", 16, (7500, 10500)),
        ((228, 111), "0.5b", 16, (13000, 20000)),
    ]:
        cells.extend(m.Cell(s, model, frames, b, "all") for s in pair for b in budgets)
    cells.extend(m.Cell(s, "0.5b", 16, 16000, "all") for s in (408, 227))
    cells.extend(m.Cell(245, "7b", 16, b, arm) for b, arm in
                 [(16000, "all"), (50000, "all"), (50000, "native")])
    rows = []
    for c in cells:
        spec = parent["models"][c.model][str(c.sample)]
        pred = m.prediction(c, spec["schedule"], spec["prefix"], offsets)
        peaks = sorted(pred["stages_MiB"].values())
        rows.append(dict(**asdict(c), cell=c.key, lead_mib=peaks[-1]-peaks[-2], **pred))
    return dict(calibration_sha256=CAL, B1=rows[:14], B2b=rows[14:],
                B2a=dict(sample=453, frames=16, budget=4000, pairs=12,
                         models=list(m.MODELS), orders=[["native","all"],["all","native"]]*6,
                         bootstrap_draws=10000, seed=20261213))


def jobs(mode):
    plan = read(MATRIX)
    require(mode in MODES and plan == matrix(), "Plan differs from frozen CPU predictions")
    for row in sorted(plan["B1"], key=lambda r: CLIPS.index(r["sample"])) if mode == MODES[0] else plan["B2b"]:
        for kind in ("lean", "attribution"):
            yield dict(row, mode=kind, id=row["cell"]+"-"+kind)
    if mode == MODES[0]:
        latency = plan["B2a"]
        for model in latency["models"]:
            for i, arms in enumerate(latency["orders"], 1):
                for arm in arms:
                    c = m.Cell(453, model, 16, 4000, arm)
                    yield dict(**asdict(c), cell=c.key, mode="latency", pair=i, order=arms[0],
                               id=f"453-{model}-pair{i:02d}-{arm}")


def check_device(mode, name, mib):
    ok = (mib >= 30000 and bool(name.strip()) if mode == MODES[0] else
          22000 <= mib <= 25500 and name.endswith("RTX 4090"))
    require(ok, f"Wrong GPU for {mode}: {name}, {mib} MiB")


def script_hashes():
    folder = Path(__file__).parent
    return {p.name: digest(p.read_bytes().replace(b"\r\n", b"\n"))
            for p in sorted(folder.glob("*path_b*.py")) if not p.name.startswith("test_")}


def allocator():
    return {k: os.environ.get(k) for k in ("PYTORCH_ALLOC_CONF", "PYTORCH_CUDA_ALLOC_CONF")}
