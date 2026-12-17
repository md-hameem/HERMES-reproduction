"""Resumable stage-by-stage coordinator for Path C (C3 -> C2 -> C1 -> C4)."""
from __future__ import annotations

import argparse
import itertools
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import path_c_common as c

STAGE_ORDER = ("c3", "c2", "c1", "c4")
ALL_STAGE_CHOICES = (*STAGE_ORDER, "c5", "all")


def _venv_python(venv_dir: Path) -> Path:
    unix = venv_dir / "bin/python"
    if unix.is_file():
        return unix
    win = venv_dir / "Scripts/python.exe"
    if win.is_file():
        return win
    raise FileNotFoundError(f"Python executable not found inside venv: {venv_dir}")


def _stage_list(stage_arg: str) -> tuple[str, ...]:
    return STAGE_ORDER if stage_arg == "all" else (stage_arg,)


def _out_dir(root: Path, stage: str, dry_run: bool) -> Path:
    base = root / ("path-c-mock" if dry_run else "path-c-out")
    return base / stage


def _worker_env(job: dict, dry_run: bool) -> dict[str, str]:
    env = os.environ.copy()
    if not dry_run:
        env["HF_HUB_OFFLINE"] = "1"
        env["TRANSFORMERS_OFFLINE"] = "1"
    if job["stage"] == "c3":
        if job["allocator_conf"] == "default":
            env.pop("PYTORCH_CUDA_ALLOC_CONF", None)
            env.pop("PYTORCH_ALLOC_CONF", None)
        else:
            env["PYTORCH_CUDA_ALLOC_CONF"] = job["allocator_conf"]
    return env


def _preflight(stage: str, args) -> dict:
    root = args.root.resolve()
    plan = c.read(c.MATRICES[stage])
    c.calibration_offsets()
    if args.dry_run:
        hw = {"gpu": "SIMULATED", "env": "dry-run"}
        prov = {"available": False, "dry": True}
        py = sys.executable
    else:
        venv_dir = args.venv_pinned if c.ENV_KIND[stage] == "pinned" else args.venv_modern
        py = str(_venv_python(venv_dir.resolve()))
        raw = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"],
            text=True,
            timeout=5,
        )
        lines = [line.strip() for line in raw.strip().splitlines() if line.strip()]
        c.require(len(lines) == 1, f"Expected single visible GPU, got {lines}")
        name, mem = lines[0].rsplit(",", 1)
        hw = {"gpu": name.strip(), "total_MiB": float(mem.strip())}
        prov = c.gpu_provenance()
        prep = root / "path_c_prepared.json"
        if prep.is_file():
            manifest = c.read(prep)
            c.require(manifest.get("calibration_sha256") == c.CAL_SHA256, "Stale calibration in path_c_prepared.json")
    return dict(
        stage=stage,
        dry=args.dry_run,
        python=py,
        hardware=hw,
        gpu_provenance=prov,
        scripts=c.script_hashes(),
        calibration_sha256=c.CAL_SHA256,
        plan_sha256=c.fingerprint(plan),
    )


def _spec(row: dict, manifest: dict, root: Path) -> dict:
    stage = row["stage"]
    sample = str(row["sample"])
    frames_dir = root / ("path-c-mock-scratch" if manifest["dry"] else "path-c-scratch") / stage / sample
    return dict(
        row,
        dry=manifest["dry"],
        checkpoint=str(c.model_dir(root, stage, row["model"])),
        frames_path=str(frames_dir / "frames.npy"),
        manifest_sha=c.fingerprint(manifest),
    )


def _load_receipt(folder: Path, job: dict) -> dict:
    receipt = c.read(folder / "receipt.json")
    c.require(c.read(folder / "job.json") == job, f"Wrong job in {folder}")
    c.require(receipt["job_sha"] == c.fingerprint(job), f"Job hash drift in {folder}")
    data = None
    for i, attempt in enumerate(receipt["attempts"], 1):
        res_file = folder / f"attempt{i}.json"
        log_file = folder / f"attempt{i}.log"
        c.require(c.sha_file(res_file) == attempt["sha256"], f"Corrupt attempt JSON {res_file}")
        c.require(c.sha_file(log_file) == attempt["log_sha256"], f"Corrupt attempt log {log_file}")
        data = c.read(res_file)
        c.require(
            data["job_sha"] == receipt["job_sha"]
            and data["cell"] == job["cell"]
            and data["mode"] == job["mode"]
            and data["status"] == attempt["status"],
            f"Worker identity mismatch in {res_file}",
        )
    c.require(data is not None and data["status"] in ("ok", "oom"), f"Unexpected terminal status in {folder}: {data}")
    return data


def _execute(folder: Path, job: dict, py_exe: str) -> dict:
    if (folder / "receipt.json").is_file():
        return _load_receipt(folder, job)
    folder.mkdir(parents=True, exist_ok=True)
    c.immutable(folder / "job.json", job)
    worker = str(c.worker_script_for_stage(job["stage"]))
    env = _worker_env(job, dry_run=bool(job["dry"]))
    attempts = []
    for i in (1, 2):
        result_path = folder / f"attempt{i}.json"
        log_path = folder / f"attempt{i}.log"
        if not result_path.is_file():
            if log_path.is_file():
                log_path.rename(folder / f"interrupted-{time.time_ns()}.log")
            with log_path.open("x", encoding="utf-8") as stream:
                proc = subprocess.run(
                    [py_exe, "-u", "-B", worker, str(folder / "job.json"), str(result_path)],
                    cwd=c.ROOT,
                    env=env,
                    stdout=stream,
                    stderr=subprocess.STDOUT,
                    check=False,
                )
            if proc.returncode:
                tail = log_path.read_text(encoding="utf-8", errors="replace").splitlines()[-20:]
                raise RuntimeError(f"Worker exit {proc.returncode} ({worker}): see {log_path}\n" + "\n".join(tail))
        data = c.read(result_path)
        attempts.append(dict(status=data["status"], sha256=c.sha_file(result_path), log_sha256=c.sha_file(log_path)))
        if data["status"] != "guard" or data.get("error") != c.GUARD:
            break
    c.write(folder / "receipt.json", dict(attempts=attempts, job_sha=c.fingerprint(job)))
    return _load_receipt(folder, job)


def run_stage(stage: str, args):
    root = args.root.resolve()
    out = _out_dir(root, stage, args.dry_run).resolve()
    manifest = _preflight(stage, args)
    queue = c.jobs(stage)
    print(f"[{stage}] env={c.ENV_KIND[stage]} python={manifest['python']} workers={len(queue)} dry={args.dry_run}", flush=True)
    out.mkdir(parents=True, exist_ok=True)
    c.immutable(out / "manifest.json", manifest)

    lean_by_cell = {}
    idx = 0
    for sample, group_iter in itertools.groupby(queue, key=lambda r: int(r["sample"])):
        group = list(group_iter)
        staged = False
        scratch = root / ("path-c-mock-scratch" if args.dry_run else "path-c-scratch") / stage / str(sample)
        scratch.mkdir(parents=True, exist_ok=True)
        target = scratch / "frames.npy"
        try:
            for row in group:
                idx += 1
                folder = out / row["id"]
                job = _spec(row, manifest, root)
                if row["mode"] == "attribution":
                    lean = lean_by_cell.get(row["cell"])
                    if lean is not None and lean["status"] == "oom":
                        print(f"[{stage}] {idx}/{len(queue)} skip attribution after lean OOM: {row['id']}", flush=True)
                        continue
                resume = (folder / "receipt.json").is_file()
                if resume and not args.resume:
                    print(f"[{stage}] {idx}/{len(queue)} reuse verified: {row['id']}", flush=True)
                elif not staged and not resume and not args.dry_run:
                    from run_streaming_gate1 import stage_clip

                    media_file = root / "memory-study/media" / f"sample_{sample}_real.mp4"
                    c.require(media_file.is_file(), f"Missing staged media: {media_file}")
                    target.unlink(missing_ok=True)
                    stage_clip(media_file, scratch, job["schedule"][-1][0])
                    staged = True
                data = _execute(folder, job, manifest["python"])
                if row["mode"] == "lean":
                    lean_by_cell[row["cell"]] = data
                print(f"[{stage}] {idx}/{len(queue)} {row['id']} -> {data['status']}", flush=True)
        finally:
            target.unlink(missing_ok=True)
            try:
                scratch.rmdir()
            except OSError:
                pass


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", required=True, choices=ALL_STAGE_CHOICES)
    parser.add_argument("--root", type=Path, default=c.DEFAULT)
    parser.add_argument("--venv-pinned", type=Path, default=None)
    parser.add_argument("--venv-modern", type=Path, default=None)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--pack", action="store_true", help="Validate and archive each completed stage ZIP")
    args = parser.parse_args()

    if args.venv_pinned is None:
        args.venv_pinned = args.root / "gate0_venv"
    if args.venv_modern is None:
        args.venv_modern = args.root / "venv_modern"

    stages = _stage_list(args.stage)
    for stage in stages:
        run_stage(stage, args)
        if args.pack:
            import validate_path_c_evidence as validator

            validator.validate_and_pack(stage, args.root.resolve(), args.dry_run, pack=True)


if __name__ == "__main__":
    main()
