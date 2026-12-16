"""Generate the resumable Path C AutoDL execution notebook."""
from __future__ import annotations

import json
import uuid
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

Runs all 4 preregistered Path C workstreams cleanly and resumably on an RTX 5090 32 GiB AutoDL instance (194 workers total):
- **Stage 1 — C3 (14 workers, `gate0_venv`):** Controlled 16/24 GiB `set_per_process_memory_fraction` OOM & `expandable_segments:True` allocator trials (`path_c3_oom.zip`).
- **Stage 2 — C2 (128 workers, `gate0_venv`):** 24 stratified untargeted StreamingBench clips (`60 s` to `>=600 s`) + Leave-One-Clip-Out (LOCO) validation (`path_c2_untargeted.zip`).
- **Stage 3 — C1 (20 workers, `venv_modern`):** LLaVA-OneVision (`0.5B`/`7B`) under `transformers==4.57.1` dynamic RoPE (`J=0`) (`path_c1_modern_rope.zip`).
- **Stage 4 — C4 (32 workers, `venv_modern`):** `InternVL3-1B-hf` + `InternVL3-8B-hf` cross-architecture FIFO port (`path_c4_internvl.zip`).

Every stage is idempotent (`receipt.json` per worker) and archives its own verified `.zip` immediately upon completion.""",
            "c0000000",
        ),
        _cell(
            "code",
            """# Cell 1: Hardware/GPU verification, disk check, and branch sync (exp/path-c-v3)
import os
import shutil
import subprocess
from pathlib import Path

ROOT = Path("/root/autodl-tmp")
REPO = ROOT / "HERMES"
REPO_URL = "https://github.com/md-hameem/HERMES-reproduction.git"
BRANCH = "exp/path-c-v3"

os.environ["HF_ENDPOINT"] = os.environ.get("HF_ENDPOINT", "https://hf-mirror.com")
ROOT.mkdir(parents=True, exist_ok=True)

gpu_info = subprocess.check_output(
    ["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"],
    text=True,
).strip()
free_gib = shutil.disk_usage(ROOT).free / (1 << 30)
print(f"GPU: {gpu_info}")
print(f"Free disk on {ROOT}: {free_gib:.2f} GiB")
assert free_gib >= 40.0, f"Recommended >=40 GiB free on {ROOT} for dual venvs + InternVL3-hf + C2 media"

if not (REPO / ".git").is_dir():
    subprocess.check_call(["git", "clone", "-b", BRANCH, REPO_URL, str(REPO)])
else:
    subprocess.check_call(["git", "-C", str(REPO), "fetch", "origin", BRANCH])
    subprocess.check_call(["git", "-C", str(REPO), "checkout", BRANCH])
    subprocess.check_call(["git", "-C", str(REPO), "pull", "--ff-only", "origin", BRANCH])

head = subprocess.check_output(["git", "-C", str(REPO), "rev-parse", "--short", "HEAD"], text=True).strip()
print(f"Repo synced cleanly at {BRANCH} @ {head}")""",
            "c0000001",
        ),
        _cell(
            "code",
            """# Cell 2: Verify/create gate0_venv (transformers==4.45.0.dev0) and venv_modern (transformers==4.57.1)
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
    if UV:
        subprocess.check_call([UV, "pip", "install", "--python", py, "--no-deps", "-r", str(REPO / "requirements-gpu.txt")])
    else:
        subprocess.check_call([py, "-m", "pip", "install", "--no-deps", "-r", str(REPO / "requirements-gpu.txt")])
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
        "numpy>=2.0",
        "pillow",
        "requests",
        "safetensors",
    ]
    if UV:
        subprocess.check_call([UV, "pip", "install", "--python", py, "torch==2.10.0+cu128", "--index-url", "https://download.pytorch.org/whl/cu128"])
        subprocess.check_call([UV, "pip", "install", "--python", py, *pkgs])
    else:
        subprocess.check_call([py, "-m", "pip", "install", "torch==2.10.0+cu128", "--index-url", "https://download.pytorch.org/whl/cu128"])
        subprocess.check_call([py, "-m", "pip", "install", *pkgs])
    assert venv_ok(MODERN_VENV, "4.57."), "venv_modern setup failed"

print("Both Path C environments ready.")""",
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
            """# Cell 4: Stage 1 — C3 Controlled 16/24 GiB OOM & Allocator Trials (gate0_venv, 14 workers)
import os
import subprocess
from pathlib import Path

ROOT = Path("/root/autodl-tmp")
REPO = ROOT / "HERMES"
PY_PINNED = ROOT / "gate0_venv/bin/python"
env = dict(os.environ, HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", TOKENIZERS_PARALLELISM="false")

subprocess.check_call(
    [str(PY_PINNED), "-u", "-B", str(REPO / "scripts/run_path_c_study.py"), "--stage", "c3", "--root", str(ROOT), "--resume", "--pack"],
    cwd=REPO,
    env=env,
)""",
            "c0000004",
        ),
        _cell(
            "code",
            """# Cell 5: Stage 2 — C2 24 Stratified Untargeted Clips + LOCO (gate0_venv, 128 workers)
import os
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
            "c0000005",
        ),
        _cell(
            "code",
            """# Cell 6: Stage 3 — C1 Modern Transformers Dynamic RoPE J=0 (venv_modern, 20 workers)
import os
import subprocess
from pathlib import Path

ROOT = Path("/root/autodl-tmp")
REPO = ROOT / "HERMES"
PY_PINNED = ROOT / "gate0_venv/bin/python"
env = dict(os.environ, HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", TOKENIZERS_PARALLELISM="false")

subprocess.check_call(
    [str(PY_PINNED), "-u", "-B", str(REPO / "scripts/run_path_c_study.py"), "--stage", "c1", "--root", str(ROOT), "--resume", "--pack"],
    cwd=REPO,
    env=env,
)""",
            "c0000006",
        ),
        _cell(
            "code",
            """# Cell 7: Stage 4 — C4 InternVL3-1B-hf + 8B-hf Cross-Architecture Port (venv_modern, 32 workers)
import os
import subprocess
from pathlib import Path

ROOT = Path("/root/autodl-tmp")
REPO = ROOT / "HERMES"
PY_PINNED = ROOT / "gate0_venv/bin/python"
env = dict(os.environ, HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", TOKENIZERS_PARALLELISM="false")

subprocess.check_call(
    [str(PY_PINNED), "-u", "-B", str(REPO / "scripts/run_path_c_study.py"), "--stage", "c4", "--root", str(ROOT), "--resume", "--pack"],
    cwd=REPO,
    env=env,
)""",
            "c0000007",
        ),
        _cell(
            "code",
            """# Cell 8: Final Path C validation summary + download links & SHA-256 checksums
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
            "c0000008",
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
