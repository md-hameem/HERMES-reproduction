"""Generate the 11-cell resumable Path C AutoDL execution notebook."""
from __future__ import annotations

import json
from pathlib import Path

OUT = Path(__file__).resolve().parents[1] / "notebooks/autodl/hermes-path-c-v3.ipynb"


def _cell(cell_type: str, source: str, cell_id: str) -> dict:
    lines = [line + "\n" for line in source.rstrip("\n").splitlines()]
    if lines:
        lines[-1] = lines[-1].rstrip("\n")
    base = {
        "cell_type": cell_type,
        "id": cell_id,
        "metadata": {},
        "source": lines,
    }
    if cell_type == "code":
        base["execution_count"] = None
        base["outputs"] = []
    return base


def build_notebook() -> dict:
    cells = [
        _cell(
            "markdown",
            """# Path C · Generalization, Controlled OOM, and Cross-Architecture Port (`exp/path-c-v3`)

Runs all 4 preregistered Path C workstreams resumably on a **32 GiB NVIDIA GeForce RTX 4080 SUPER** AutoDL instance (**238 workers total**; optional retail 24 GiB RTX 4090 `--stage c5` adds 10 cells / 14 workers via CLI):
- **Cell 4 — C3 Smoke Test:** 5-second synthetic OOM trap verification under `set_per_process_memory_fraction` (`default` + `expandable_segments:True`).
- **Cell 4b — 7B Single-Worker Timing Pilot:** Times one standalone `245-7b-f16-kv16000-all` lean replay (`~30 s`) to verify actual container throughput before launching Stages 1–4.
- **Cell 5 — Stage 1 / C1 (20 workers, `venv_modern`):** LLaVA-OneVision (`0.5B`/`7B`) under `transformers==4.57.1` dynamic RoPE (`J=0`) (`path_c1_modern_rope.zip`).
- **Cell 6 — Stage 2 / C2 (152 workers, `gate0_venv`):** 24 strictly unseen stratified StreamingBench clips (`72` threshold-targeted cells incl. Native) + `4` same-clip controlled schedule-only flip cells + LOCO (`path_c2_untargeted.zip`).
- **Cell 7 — Stage 3 / C3 (34 workers, `gate0_venv`):** Controlled 16/24 GiB OOM & `expandable_segments:True` margin-spaced trials (`path_c3_oom.zip`).
- **Cell 8 — Stage 4 / C4 (32 workers, `venv_modern`):** `InternVL3-1B-hf` + `InternVL3-8B-hf` cross-architecture FIFO port (`path_c4_internvl.zip`).
- **Cell 9 — Full Validation:** Computes Wilson 95% CIs, clip-clustered CIs, margin bins, saturation split, 5 baselines, LOCO, and ZIP SHA-256 manifests.

Every worker uses an atomic `receipt.json`; re-running any cell resumes cleanly without losing completed work.""",
            "c0000000",
        ),
        _cell(
            "code",
            """# Cell 1: Hardware/GPU verification (32 GiB RTX 4080 SUPER), disk check (>=65 GiB), and branch sync
import os
import shutil
import subprocess
from pathlib import Path

ROOT = Path("/root/autodl-tmp")
REPO = ROOT / "HERMES"
REPO_URL = "https://github.com/md-hameem/HERMES-reproduction.git"
BRANCH = "exp/path-c-v3"
CLEAR_ONEVISION_AFTER_C2 = False  # Set True if free disk drops below ~25 GiB before Cell 8 (C4 InternVL3 weights)

os.environ["HF_ENDPOINT"] = os.environ.get("HF_ENDPOINT", "https://hf-mirror.com")
ROOT.mkdir(parents=True, exist_ok=True)

gpu_info = subprocess.check_output(
    ["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"],
    text=True,
).strip()
name, mem_str, driver = [x.strip() for x in gpu_info.split(",", 2)]
mem_mib = float(mem_str.split()[0])
free_gib = shutil.disk_usage(ROOT).free / (1 << 30)
print(f"GPU: {name} | {mem_mib:.0f} MiB | driver {driver}")
print(f"Free disk on {ROOT}: {free_gib:.2f} GiB")

assert "4080 SUPER" in name and mem_mib >= 30000, f"Expected 32 GiB RTX 4080 SUPER, got {gpu_info}"
assert free_gib >= 65.0 or CLEAR_ONEVISION_AFTER_C2, f"Need >=65 GiB free on {ROOT} (or set CLEAR_ONEVISION_AFTER_C2=True)"

if not (REPO / ".git").is_dir():
    subprocess.check_call(["git", "clone", "-b", BRANCH, REPO_URL, str(REPO)])
else:
    subprocess.check_call(["git", "-C", str(REPO), "fetch", "origin", BRANCH])
    subprocess.check_call(["git", "-C", str(REPO), "checkout", BRANCH])
    subprocess.check_call(["git", "-C", str(REPO), "pull", "--ff-only", "origin", BRANCH])

head = subprocess.check_output(["git", "-C", str(REPO), "rev-parse", "--short", "HEAD"], text=True).strip()
print(f"Repo synced cleanly at {BRANCH} @ {head}")
import sys
sys.path.insert(0, str(REPO / "scripts"))
from path_c_common import gpu_provenance
print("GPU provenance:", gpu_provenance())""",
            "c0000001",
        ),
        _cell(
            "code",
            """# Cell 2: Verify/create gate0_venv (4.45.0.dev0) + venv_modern (4.57.1) & run 15s 4.57.1 meta smoke test
import os
import shutil
import subprocess
from pathlib import Path

ROOT = Path("/root/autodl-tmp")
REPO = ROOT / "HERMES"
GATE0_VENV = ROOT / "gate0_venv"
MODERN_VENV = ROOT / "venv_modern"
UV = shutil.which("uv")


def venv_ok(venv_dir: Path, want_tf_prefix: str) -> bool:
    py = venv_dir / "bin/python"
    if not py.is_file():
        return False
    probe = subprocess.run(
        [str(py), "-c", "import torch, transformers; print(torch.__version__, transformers.__version__)"],
        capture_output=True,
        text=True,
    )
    if probe.returncode != 0:
        return False
    tver, tfver = probe.stdout.strip().split()[:2]
    print(f"{venv_dir.name}: torch={tver}, transformers={tfver}")
    return tver == "2.10.0+cu128" and tfver.startswith(want_tf_prefix)


def make_venv(venv_dir: Path):
    if UV:
        subprocess.check_call([UV, "venv", "--python", "3.12", str(venv_dir)])
    else:
        subprocess.check_call(["python3", "-m", "venv", str(venv_dir)])


if not venv_ok(GATE0_VENV, "4.45.0.dev0"):
    print("Building gate0_venv from requirements-gpu.txt ...")
    make_venv(GATE0_VENV)
    py = str(GATE0_VENV / "bin/python")
    cmd = [UV, "pip", "install", "--python", py] if UV else [py, "-m", "pip", "install"]
    subprocess.check_call([*cmd, "--no-deps", "-r", str(REPO / "requirements-gpu.txt")])
    assert venv_ok(GATE0_VENV, "4.45.0.dev0"), "gate0_venv setup failed"

if not venv_ok(MODERN_VENV, "4.57."):
    print("Building venv_modern (torch==2.10.0+cu128, transformers==4.57.1) ...")
    make_venv(MODERN_VENV)
    py = str(MODERN_VENV / "bin/python")
    pkgs = [
        "transformers==4.57.1",
        "tokenizers==0.22.2",
        "huggingface-hub==0.36.2",
        "accelerate==1.11.0",
        "decord==0.6.0",
        "numpy==1.26.4",
        "pillow",
        "requests",
        "safetensors",
    ]
    torch_pkgs = ["torch==2.10.0+cu128", "torchvision==0.25.0+cu128"]
    if UV:
        subprocess.check_call([UV, "pip", "install", "--python", py, *torch_pkgs, "--index-url", "https://download.pytorch.org/whl/cu128"])
        subprocess.check_call([UV, "pip", "install", "--python", py, *pkgs])
    else:
        subprocess.check_call([py, "-m", "pip", "install", *torch_pkgs, "--index-url", "https://download.pytorch.org/whl/cu128"])
        subprocess.check_call([py, "-m", "pip", "install", *pkgs])
    assert venv_ok(MODERN_VENV, "4.57."), "venv_modern setup failed"

smoke = subprocess.check_output(
    [str(MODERN_VENV / "bin/python"), "-B", str(REPO / "scripts/path_c_modern_runtime.py"), "--smoke-test"],
    cwd=REPO,
    text=True,
).strip()
print("venv_modern meta smoke test PASS:", smoke)""",
            "c0000002",
        ),
        _cell(
            "code",
            """# Cell 3: Fetch & SHA-256 verify 28 StreamingBench MP4s + OneVision & InternVL3-hf weights
import os
import subprocess
from pathlib import Path

ROOT = Path("/root/autodl-tmp")
REPO = ROOT / "HERMES"
PY_PINNED = ROOT / "gate0_venv/bin/python"

env = dict(os.environ, HF_ENDPOINT=os.environ.get("HF_ENDPOINT", "https://hf-mirror.com"))
subprocess.check_call(
    [str(PY_PINNED), "-u", "-B", str(REPO / "scripts/fetch_path_c_assets.py"), "--root", str(ROOT), "--models", "all"],
    cwd=REPO,
    env=env,
)""",
            "c0000003",
        ),
        _cell(
            "code",
            """# Cell 4: C3 synthetic OOM smoke test (default + expandable_segments:True)
import os
import subprocess
from pathlib import Path

ROOT = Path("/root/autodl-tmp")
REPO = ROOT / "HERMES"
PY_PINNED = ROOT / "gate0_venv/bin/python"

for alloc_conf in (None, "expandable_segments:True"):
    env = os.environ.copy()
    if alloc_conf is None:
        env.pop("PYTORCH_CUDA_ALLOC_CONF", None)
    else:
        env["PYTORCH_CUDA_ALLOC_CONF"] = alloc_conf
    print(f"=== C3 Synthetic Smoke Test (alloc={alloc_conf or 'default'}) ===")
    subprocess.check_call(
        [str(PY_PINNED), "-u", "-B", str(REPO / "scripts/path_c_c3_worker.py"), "--smoke-test", "--target-mib", "2048"],
        cwd=REPO,
        env=env,
    )""",
            "c0000004",
        ),
        _cell(
            "code",
            """# Cell 4b: Single-worker 7B timing pilot (measures real decode + 7B replay seconds/worker cleanly)
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path("/root/autodl-tmp")
REPO = ROOT / "HERMES"
PY_PINNED = ROOT / "gate0_venv/bin/python"
PILOT_DIR = ROOT / "path-c-scratch/timing_pilot"
PILOT_DIR.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(REPO / "scripts"))
from run_streaming_gate1 import stage_clip

prep245 = json.loads((REPO / "evidence/archives/streaming-memory-32g-2026-12-11/prepared.json").read_text())["models"]["7b"]["245"]
t0 = time.perf_counter()
stage_clip(ROOT / "memory-study/media/sample_245_real.mp4", PILOT_DIR, prep245["schedule"][-1][0])
t_decode = time.perf_counter() - t0

pilot_job = {
    "id": "pilot-245-7b-f16-kv16000-all-lean",
    "stage": "c2",
    "cell": "245-7b-f16-kv16000-all",
    "sample": 245,
    "model": "7b",
    "frames": 16,
    "budget": 16000,
    "arm": "all",
    "mode": "lean",
    "dry": False,
    "checkpoint": str(ROOT / "memory-study/models/7b"),
    "frames_path": str(PILOT_DIR / "frames.npy"),
    "prefix": prep245["prefix"],
    "prompts": prep245["prompts"],
    "questions": prep245["questions"],
    "schedule": prep245["schedule"],
}
job_json = PILOT_DIR / "job.json"
out_json = PILOT_DIR / "result.json"
job_json.write_text(json.dumps(pilot_job, indent=2))
t1 = time.perf_counter()
env = dict(os.environ, HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", TOKENIZERS_PARALLELISM="false")
subprocess.check_call([str(PY_PINNED), "-u", "-B", str(REPO / "scripts/path_c_c2_worker.py"), str(job_json), str(out_json)], cwd=REPO, env=env)
t_gpu = time.perf_counter() - t1
res = json.loads(out_json.read_text())
shutil.rmtree(PILOT_DIR, ignore_errors=True)
print(f"TIMING PILOT OK: decode={t_decode:.1f}s, 7B replay={t_gpu:.1f}s, status={res['status']}, peak_alloc={res['peak_allocated_MiB']:.2f} MiB, peak_res={res['peak_reserved_MiB']:.2f} MiB")""",
            "c0000004b",
        ),
        _cell(
            "code",
            """# Cell 5: Stage 1 — C1 Modern Transformers Dynamic RoPE J=0 (venv_modern, 20 workers)
import os
import subprocess
from pathlib import Path

ROOT = Path("/root/autodl-tmp")
REPO = ROOT / "HERMES"
PY_MODERN = ROOT / "venv_modern/bin/python"
env = dict(os.environ, HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", TOKENIZERS_PARALLELISM="false")

subprocess.check_call(
    [str(PY_MODERN), "-u", "-B", str(REPO / "scripts/run_path_c_study.py"), "--stage", "c1", "--root", str(ROOT), "--resume", "--pack"],
    cwd=REPO,
    env=env,
)""",
            "c0000005",
        ),
        _cell(
            "code",
            """# Cell 6: Stage 2 — C2 24 Strictly Unseen Clips + 4 Controlled Pairs + LOCO (gate0_venv, 152 workers)
import os
import shutil
import subprocess
from pathlib import Path

ROOT = Path("/root/autodl-tmp")
REPO = ROOT / "HERMES"
PY_PINNED = ROOT / "gate0_venv/bin/python"
env = dict(os.environ, HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", TOKENIZERS_PARALLELISM="false")

subprocess.check_call(
    [str(PY_PINNED), "-u", "-B", str(REPO / "scripts/run_path_c_study.py"), "--stage", "c2", "--root", str(ROOT), "--resume", "--pack"],
    cwd=REPO,
    env=env,
)""",
            "c0000006",
        ),
        _cell(
            "code",
            """# Cell 7: Stage 3 — C3 Controlled 16/24 GiB OOM & Allocator Trials (gate0_venv, 34 workers)
import os
import shutil
import subprocess
from pathlib import Path

ROOT = Path("/root/autodl-tmp")
REPO = ROOT / "HERMES"
PY_PINNED = ROOT / "gate0_venv/bin/python"
CLEAR_ONEVISION_AFTER_C2 = globals().get("CLEAR_ONEVISION_AFTER_C2", False)
env = dict(os.environ, HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", TOKENIZERS_PARALLELISM="false")

subprocess.check_call(
    [str(PY_PINNED), "-u", "-B", str(REPO / "scripts/run_path_c_study.py"), "--stage", "c3", "--root", str(ROOT), "--resume", "--pack"],
    cwd=REPO,
    env=env,
)

if CLEAR_ONEVISION_AFTER_C2:
    for mdir in ("0.5b", "7b"):
        p = ROOT / "memory-study/models" / mdir
        if p.exists():
            shutil.rmtree(p)
            print("Cleared cached OneVision weights:", p)""",
            "c0000007",
        ),
        _cell(
            "code",
            """# Cell 8: Stage 4 — C4 InternVL3-1B-hf + 8B-hf Cross-Architecture Port (venv_modern, 32 workers)
import os
import subprocess
from pathlib import Path

ROOT = Path("/root/autodl-tmp")
REPO = ROOT / "HERMES"
PY_MODERN = ROOT / "venv_modern/bin/python"
env = dict(os.environ, HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", TOKENIZERS_PARALLELISM="false")

subprocess.check_call(
    [str(PY_MODERN), "-u", "-B", str(REPO / "scripts/run_path_c_study.py"), "--stage", "c4", "--root", str(ROOT), "--resume", "--pack"],
    cwd=REPO,
    env=env,
)""",
            "c0000008",
        ),
        _cell(
            "code",
            """# Cell 9: Full Path C validation summary (Wilson 95%, cluster CIs, LOCO, baselines) + ZIP SHA-256
import hashlib
import os
import subprocess
from pathlib import Path

try:
    from IPython.display import FileLink, display
except ImportError:
    FileLink = display = None

ROOT = Path("/root/autodl-tmp")
REPO = ROOT / "HERMES"
PY_PINNED = ROOT / "gate0_venv/bin/python"

subprocess.check_call(
    [str(PY_PINNED), "-u", "-B", str(REPO / "scripts/validate_path_c_evidence.py"), "--stage", "all", "--root", str(ROOT), "--pack"],
    cwd=REPO,
)

archive_dir = ROOT / "path-c-archives"
print("\\n=== Path C Archives Ready for Download ===")
for zp in sorted(archive_dir.glob("*.zip")):
    sha = hashlib.file_digest(zp.open("rb"), "sha256").hexdigest()
    print(f"{zp.name:28s} | {zp.stat().st_size:>12,d} B | sha256={sha}")
    if FileLink and zp.is_relative_to(Path.cwd()):
        display(FileLink(os.path.relpath(zp)))""",
            "c0000009",
        ),
    ]
    return {
        "cells": cells,
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3",
            },
            "language_info": {"name": "python", "version": "3.12"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }


def main():
    nb = build_notebook()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(nb, indent=1) + "\n", encoding="utf-8")
    print(f"WROTE {OUT} ({len(nb['cells'])} cells)")


if __name__ == "__main__":
    main()
