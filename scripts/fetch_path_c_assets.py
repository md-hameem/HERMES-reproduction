"""Prepare and SHA-256 verify Path C StreamingBench media and HF checkpoints (CPU-only)."""
from __future__ import annotations

import argparse
import os
import shutil
from pathlib import Path

if __name__ == "__main__":
    os.environ["CUDA_VISIBLE_DEVICES"] = ""

import path_c_common as c

GIB = 1 << 30


def _ensure_hf_dirs(root: Path):
    os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
    for env_key, rel in (
        ("HF_HOME", "cache/hf"),
        ("PIP_CACHE_DIR", "cache/pip"),
        ("XDG_CACHE_HOME", "cache/xdg"),
        ("TMPDIR", "tmp"),
    ):
        os.environ[env_key] = str(root / rel)
        Path(os.environ[env_key]).mkdir(parents=True, exist_ok=True)


def media_valid(media_dir: Path, clip: dict) -> bool:
    path = media_dir / clip["filename"]
    return (
        path.is_file()
        and path.stat().st_size == clip["asset"]["bytes"]
        and c.sha_file(path) == clip["asset"]["sha256"]
    )


def model_ready(model_dir: Path) -> bool:
    if not (model_dir / "config.json").is_file() or not (model_dir / "tokenizer.json").is_file():
        return False
    return any(model_dir.glob("*.safetensors"))


def inspect_assets(root: Path, full_hash: bool = False):
    media_dir = root / "memory-study/media"
    specs = c.unique_media_specs()
    media_records = {}
    missing_media = []
    for clip in specs:
        path = media_dir / clip["filename"]
        if not path.is_file():
            missing_media.append(clip)
            continue
        stat = path.stat()
        c.require(stat.st_size == clip["asset"]["bytes"], f"Media byte-size mismatch: {clip['filename']}")
        if full_hash:
            c.require(c.sha_file(path) == clip["asset"]["sha256"], f"Media SHA-256 mismatch: {clip['filename']}")
        media_records[clip["filename"]] = dict(
            bytes=stat.st_size,
            sha256=clip["asset"]["sha256"],
            mtime_ns=stat.st_mtime_ns,
            ino=stat.st_ino,
        )

    models_status = {}
    for stage_key, repo_map in (("llava", c.LLAVA_REPOS), ("internvl", c.INTERNVL_REPOS)):
        for mkey, repo in repo_map.items():
            mdir = c.model_dir(root, "c4" if stage_key == "internvl" else "c1", mkey)
            models_status[f"{stage_key}/{mkey}"] = dict(
                repo=repo,
                path=str(mdir),
                ready=model_ready(mdir),
            )
    return dict(
        media_count=len(specs),
        missing_media=missing_media,
        media_records=media_records,
        models=models_status,
        calibration_sha256=c.CAL_SHA256,
        scripts=c.script_hashes(),
    )


def fetch_models(root: Path, selection: str):
    if selection == "none":
        return
    from huggingface_hub import snapshot_download

    _ensure_hf_dirs(root)
    allow = ["*.json", "*.txt", "*.safetensors", "*.model", "*.vocab", "*.jinja"]
    want_llava = selection in ("all", "pinned", "llava")
    want_iv = selection in ("all", "internvl")
    if want_llava:
        for mkey, repo in c.LLAVA_REPOS.items():
            target = c.model_dir(root, "c1", mkey)
            if not model_ready(target):
                print(f"Downloading {repo} -> {target}", flush=True)
                snapshot_download(
                    repo,
                    revision=c.LLAVA_REVISIONS[mkey],
                    local_dir=target,
                    allow_patterns=allow,
                    max_workers=2,
                )
    if want_iv:
        for mkey, repo in c.INTERNVL_REPOS.items():
            target = c.model_dir(root, "c4", mkey)
            if not model_ready(target):
                print(f"Downloading {repo} -> {target}", flush=True)
                snapshot_download(
                    repo,
                    local_dir=target,
                    allow_patterns=allow,
                    max_workers=2,
                )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=c.DEFAULT)
    parser.add_argument(
        "--models",
        default="all",
        choices=("all", "llava", "internvl", "none"),
        help="Which model checkpoints to verify/download",
    )
    parser.add_argument("--verify-only", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    specs = c.unique_media_specs()
    total_bytes = sum(s["asset"]["bytes"] for s in specs)
    if args.dry_run:
        print(
            f"[dry-run] Planned media: {len(specs)} unique MP4s ({total_bytes / GIB:.2f} GiB) -> "
            f"{args.root / 'memory-study/media'}",
            flush=True,
        )
        print(
            f"[dry-run] Planned models ({args.models}): "
            f"LLaVA-OV={list(c.LLAVA_REPOS.values())}, InternVL3-hf={list(c.INTERNVL_REPOS.values())}",
            flush=True,
        )
        return

    root = args.root.resolve()
    media_dir = root / "memory-study/media"
    state = inspect_assets(root, full_hash=args.verify_only)
    missing = state["missing_media"]
    needed = sum(m["asset"]["bytes"] for m in missing)
    print(f"Unique Path C MP4s: {len(specs)} ({total_bytes / GIB:.2f} GiB), missing={len(missing)} ({needed / GIB:.2f} GiB)", flush=True)

    if args.verify_only:
        c.require(not missing, f"Missing {len(missing)} MP4 files under {media_dir}")
        for name, info in state["models"].items():
            c.require(info["ready"], f"Missing model weights: {name} at {info['path']}")
        print("All Path C media and models verified OK", flush=True)
        return

    media_dir.mkdir(parents=True, exist_ok=True)
    if needed > 0:
        free = shutil.disk_usage(media_dir).free
        c.require(free >= needed + 5 * GIB, f"Need {needed / GIB:.2f} GiB media + 5 GiB buffer, only {free / GIB:.2f} GiB free")
        from run_streaming_gate1 import fetch_media

        fetch_media(media_dir, missing)

    fetch_models(root, args.models)
    verified = inspect_assets(root, full_hash=True)
    c.require(not verified["missing_media"], "Media still missing after fetch")
    manifest = dict(
        calibration_sha256=c.CAL_SHA256,
        scripts=c.script_hashes(),
        media_records=verified["media_records"],
        models=verified["models"],
    )
    c.write(root / "path_c_prepared.json", manifest)
    print("Prepared Path C assets ->", root / "path_c_prepared.json", flush=True)


if __name__ == "__main__":
    main()
