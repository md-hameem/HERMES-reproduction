"""Path B coordinator. No changes to the frozen runtime or calibration."""
import argparse
import itertools
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time

import path_b_common as c
import fetch_path_b_assets as assets


def arguments():
    p = argparse.ArgumentParser()
    p.add_argument("--mode", required=True, choices=c.MODES)
    p.add_argument("--root", type=Path, default=c.DEFAULT)
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--check", action="store_true")
    p.add_argument("--quick", action="store_true", help="Check identities and hardware visibility only")
    return p.parse_args()


def output(args):
    return args.root/("path-b-mock" if args.dry_run else "path-b-out")/args.mode


def preflight(args):
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    plan = list(c.jobs(args.mode))
    if args.dry_run:
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
        hw, prepared = {"gpu": "SIMULATED"}, {}
    else:
        from path_b_worker import hardware
        prepared = assets.preflight(args.root)
        hw = hardware(args.mode)
    print(args.mode, hw, "planned maximum workers", len(plan), flush=True)
    return dict(run_mode=args.mode, dry=args.dry_run, hardware=hw, prepared=prepared,
                scripts=c.script_hashes(), calibration=c.CAL, plan=c.read(c.MATRIX))


def spec(row, manifest, root):
    parent, _ = c.frozen()
    key = str(row["sample"])
    return dict(row, **parent["models"][row["model"]][key], run_mode=manifest["run_mode"],
                dry=manifest["dry"], hardware=manifest["hardware"],
                checkpoint=str(root/"memory-study/models"/row["model"]),
                frames_path=str(root/"path_b_scratch"/manifest["run_mode"]/key/"frames.npy"),
                manifest_sha=c.fingerprint(manifest))


def load_receipt(folder, job):
    receipt = c.read(folder/"receipt.json")
    c.require(c.read(folder/"job.json") == job, f"Wrong job {folder}")
    c.require(receipt["job_sha"] == c.fingerprint(job), "Job changed")
    for i, attempt in enumerate(receipt["attempts"], 1):
        result = folder/f"attempt{i}.json"
        c.require(c.study.sha(result) == attempt["sha256"] and
                  c.study.sha(folder/f"attempt{i}.log") == attempt["log_sha256"], "Corrupt attempt")
        data = c.read(result)
        c.require(data["job_sha"] == receipt["job_sha"] and data["cell"] == job["cell"]
                  and data["mode"] == job["mode"] and data["status"] == attempt["status"], "Identity mismatch")
        if i == 1 and len(receipt["attempts"]) == 2:
            c.require(data["status"] == "guard" and data["error"] == c.GUARD, "Unauthorized retry")
    c.require(1 <= len(receipt["attempts"]) <= 2, "Attempt count")
    c.require(data["status"] == "ok" or (job["run_mode"] == c.MODES[1] and data["status"] == "OOM"),
              f"{folder}: {data.get('error')}. No further automatic retry.")
    return data


def execute(folder, job):
    if (folder/"receipt.json").exists():
        return load_receipt(folder, job)
    folder.mkdir(parents=True, exist_ok=True)
    c.study.immutable(folder/"job.json", job)
    attempts = []
    for i in (1, 2):
        result = folder/f"attempt{i}.json"
        log = folder/f"attempt{i}.log"
        if not result.exists():
            if log.exists():
                log.rename(folder/f"interrupted-{time.time_ns()}.log")
            with log.open("x", encoding="utf8") as stream:
                process = subprocess.run([sys.executable, "-u", "-B", str(Path(__file__).with_name("path_b_worker.py")),
                                str(folder/"job.json"), str(result)], cwd=c.ROOT,
                               stdout=stream, stderr=subprocess.STDOUT, check=False)
            if process.returncode:
                tail = log.read_text(encoding="utf8", errors="replace").splitlines()[-18:]
                raise RuntimeError(f"Worker exit {process.returncode}. See {log}\n" + "\n".join(tail))
        data = c.read(result)
        attempts.append(dict(status=data["status"], sha256=c.study.sha(result), log_sha256=c.study.sha(log)))
        if data["status"] != "guard" or data.get("error") != c.GUARD:
            break
        print("RoPE guard rejection", job["id"], i, flush=True)
    c.write(folder/"receipt.json", dict(attempts=attempts, job_sha=c.fingerprint(job)))
    return load_receipt(folder, job)


def run(args):
    root, out = args.root.resolve(), output(args).resolve()
    if getattr(args, "quick", False):
        if not args.dry_run:
            assets.preflight(root)
            raw = subprocess.check_output(["nvidia-smi", "--query-gpu=name,memory.total",
                                           "--format=csv,noheader,nounits"], text=True, timeout=3)
            name, size = raw.strip().rsplit(",", 1)
            c.require(len(raw.strip().splitlines()) == 1, "Expected a single GPU")
            c.check_device(args.mode, name, float(size))
            print("Quick check:", raw.strip(), c.allocator(), flush=True)
        return
    manifest = preflight(args)
    if not args.dry_run:
        c.study.study_media()  # Verify the FIFO policy archive as well as the models.
        print("Rehashing all assets before first replay", flush=True)
        c.require(assets.preflight(root, full=True) == manifest["prepared"], "Asset drift")
    if args.check:
        print("Preflight complete", flush=True)
        return
    out.mkdir(exist_ok=True, parents=True)
    lock = tempfile.TemporaryDirectory() if os.name == "nt" and args.dry_run else c.study.session_lock(out)
    with lock:
        c.study.immutable(out/"manifest.json", manifest)
        c.require(c.read(c.MATRIX) == manifest["plan"], "Plan changed after preflight")
        queue = list(c.jobs(args.mode))
        index = 0
        for sample, group in itertools.groupby(queue, key=lambda j: j["sample"]):
            staged = False
            scratch = root/"path_b_scratch"/args.mode/str(sample)
            if args.dry_run:
                scratch = out/"mock-scratch"/str(sample)
            c.require(scratch.resolve() == scratch, "Refusing scratch symlink")
            scratch.mkdir(parents=True, exist_ok=True)
            target = scratch/"frames.npy"
            lean = None
            try:
                for row in group:
                    index += 1
                    if row["mode"] == "attribution" and lean["status"] == "OOM":
                        print("Skip attribution after lean OOM", row["cell"], flush=True)
                        continue
                    folder = out/row["id"]
                    job = spec(row, manifest, root)
                    resume = (folder/"receipt.json").is_file()
                    if not staged and not resume and not args.dry_run:
                        from run_streaming_gate1 import stage_clip
                        target.unlink(missing_ok=True)
                        stage_clip(root/"memory-study/media"/f"sample_{sample}_real.mp4",
                                   scratch, job["schedule"][-1][0])
                        staged = True
                    print(f"{index}/{len(queue)}", "resume" if resume else "start", row["id"], flush=True)
                    data = execute(folder, job)
                    if data["status"] == "ok":
                        from validate_path_b_evidence import validate_answers
                        validate_answers(data, job)
                    print(row["id"], data["status"], data.get("error", ""), flush=True)
                    if row["mode"] == "lean":
                        lean = data
                    elif row["mode"] == "attribution" and data["status"] == "ok":
                        c.study.assert_parity(lean, data)
            finally:
                target.unlink(missing_ok=True)
                scratch.rmdir()
    print("Replay complete. Validate and archive.", flush=True)


if __name__ == "__main__":
    run(arguments())
