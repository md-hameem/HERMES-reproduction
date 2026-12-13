"""AutoDL CPU preparation. Reuse verified v1 assets without changing its manifests."""
import os
if __name__ == "__main__":
    os.environ["CUDA_VISIBLE_DEVICES"] = ""

import importlib.metadata as metadata
import shutil
import sys
from pathlib import Path

import path_b_common as c

PIN = dict(torch="2.10.0+cu128", transformers="4.45.0.dev0", decord="0.6.0",
           tokenizers="0.19.1", numpy="1.26.4", accelerate="0.34.2",
           **{"huggingface-hub": "0.34.4"})
GIB = 1 << 30


def environment(root):
    c.require(Path(sys.prefix).resolve() == (root/"gate0_venv").resolve() and
              sys.version_info[:2] == (3, 12), "Use gate0_venv Python 3.12")
    os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
    os.environ.update(HF_HOME=str(root/"cache/hf"), PIP_CACHE_DIR=str(root/"cache/pip"),
                      XDG_CACHE_HOME=str(root/"cache/xdg"), TMPDIR=str(root/"tmp"))
    for name in ("HF_HOME", "PIP_CACHE_DIR", "XDG_CACHE_HOME", "TMPDIR"):
        Path(os.environ[name]).mkdir(parents=True, exist_ok=True)
    versions = {key: metadata.version(key) for key in PIN}
    c.require(versions == PIN, f"Package mismatch: {versions} vs {PIN}")
    return versions


def expected():
    p, _ = c.frozen()
    assets = {f"models/{model}/{name}": sha for model, files in p["model_sha256"].items()
              for name, sha in files.items()}
    assets.update({f"media/sample_{s}_real.mp4": p["prepared_media"][str(s)] for s in c.CLIPS})
    return {k: [p["asset_identity"][k][0], v] for k, v in assets.items()}


def inspect(root, full):
    versions = environment(root)
    files = {}
    for name, (size, sha) in expected().items():
        path = root/"memory-study"/name
        info = path.stat()
        c.require(info.st_size == size and (not full or c.study.sha(path) == sha),
                  f"Size/hash mismatch: {name}")
        files[name] = [size, sha, info.st_mtime_ns, info.st_ctime_ns, info.st_ino]
    c.require(shutil.disk_usage(root).free >= 15*GIB, "Need 15 GiB free after downloads")
    return dict(packages=versions, assets=files, calibration=c.CAL,
                plan=c.fingerprint(c.read(c.MATRIX)), scripts=c.script_hashes())


def preflight(root, full=False):
    manifest = c.read(root/"path_b_prepared.json")
    c.require(manifest == inspect(root, full), "Prepared identity changed. Run fetch_path_b_assets.py again.")
    return manifest


def main():
    root = c.DEFAULT
    environment(root)
    sys.path.insert(0, str(c.ROOT))
    import torch, decord, transformers
    from inference.llavaov_hermes import load_model
    from run_streaming_gate1 import fetch_media
    from huggingface_hub import snapshot_download

    import json
    from zipfile import ZipFile
    with ZipFile(c.BASE/"run.zip") as archive:
        hashes = json.loads(archive.read("run/preflight.json"))["hardware"]["source_sha256"]
    for file, sha in hashes.items():
        src = Path(transformers.__file__).parent/file
        c.require(c.digest(src.read_bytes().replace(b"\r\n", b"\n")) == sha, f"Dependency drift: {file}")
    c.require(torch.version.cuda == "12.8" and not torch.cuda.is_available(), "Expected CPU preparation")
    c.require(c.matrix() == c.read(c.MATRIX), "Matrix mismatch")
    assets = expected()
    work = root/"memory-study"
    media = c.study.study_media()
    clips = {str(s): media[str(s)] for s in c.CLIPS}
    missing = []
    for name, (size, sha) in assets.items():
        file = work/name
        if not file.is_file():
            missing.append(name)
        elif file.stat().st_size != size or c.study.sha(file) != sha:
            raise ValueError(f"Existing asset differs. Preserve and inspect before replacing: {file}")
    needed = sum(assets[n][0] for n in missing)
    c.require(shutil.disk_usage(root).free >= 15*GIB + needed,
              f"Need {needed/GIB:.2f} GiB of downloads plus 15 GiB free")
    print("Missing files:", len(missing), "bytes:", needed, flush=True)
    for model, path in c.study.checkpoints(work).items():
        prefix = f"models/{model}/"
        names = [n[len(prefix):] for n in missing if n.startswith(prefix)]
        if names:
            snapshot_download(c.study.REPO.format(model), revision=c.study.REVISIONS[model],
                              local_dir=path, allow_patterns=names, max_workers=2)
        schedules = c.study.geometry(path/"tokenizer.json", clips)
        parent, _ = c.frozen()
        c.require(all(schedules[s] == parent["models"][model][s] for s in clips), "Token schedule changed")
    fetch_media(work/"media", clips.values())
    doc = inspect(root, True)
    c.write(root/"path_b_prepared.json", doc)
    preflight(root)
    print("READY: 2 checkpoints, 8 clips, frozen calibration, 14 + 3 memory cells, 48 latency workers")


if __name__ == "__main__":
    main()
