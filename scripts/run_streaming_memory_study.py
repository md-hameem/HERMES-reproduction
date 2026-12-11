"""Prepare, run or resume the registered four-hour OneVision experiment."""

import argparse
import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
import time
from contextlib import contextmanager
from pathlib import Path
from statistics import median
from zipfile import ZipFile

import streaming_memory_model as design
from streaming_memory_worker import write_json

ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = ROOT / "evidence/archives/HERMES_AutoDL_five_stage_evidence.zip"
REPO = "llava-hf/llava-onevision-qwen2-{}-ov-hf"
REVISIONS = {"0.5b": "74dd0bf867a4cda7950c17663794267c60cf4b40",
             "7b": "0d50680527681998e456c7b78950205bedd8a068"}
DEADLINES = {"preflight": 900, "anchor": 2700, "sweep": 9000, "parity": 13500, "archive": 14400}
SMALL_HASHES = {
    "config.json": "839a4fba0bd6949f0db22d4f840935cb0318f6ac28b29c9ce1a5b15735a4a740",
    "model.safetensors": "07b3362c3412de79baf2379e44e5b0b2a8f4b965ebebd11d7b5b3eb4450fe96e",
    "preprocessor_config.json": "3644c108b9f0fa53e62ff422a9be6639642f0e64dab4a71f961c7911d4386384",
    "tokenizer_config.json": "494a5592a446535be00acc531ccf7a53fd6c6c392c122d444c389160261572e0",
    "tokenizer.json": "3c0ce3213b50ff38d8aa1e91136a2d2cb142a3f569246170872e439cb2a29d15",
}
SYSTEM = ("<|im_start|>system \nYou are a helpful assistant.<|im_end|>"
          "<|im_start|>user ")


def read_json(path):
    return json.loads(path.read_bytes())


def sha(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def immutable(path, value):
    if path.exists():
        if read_json(path) != value:
            raise ValueError(f"Frozen record differs: {path}")
    else:
        write_json(path, value)


def study_media():
    from profile_streaming_gate0 import ARCHIVE_SHA256, sample_id

    if sha(ARCHIVE) != ARCHIVE_SHA256:
        raise ValueError("Benchmark archive hash differs")
    selected = (453, *design.HOLDOUT)
    results = {}
    with ZipFile(ARCHIVE) as archive:
        for sid in selected:
            start = ((sid - 1) // 50) * 50 + 1
            shard = f"{start}_{start + 49}"
            shard_records = json.loads(archive.read(f"data/streamingbench_{shard}.json"))
            assets = json.loads(archive.read(f"data/streamingbench_{shard}_assets.json"))
            matching = [i for i, item in enumerate(shard_records) if sample_id(item) == sid]
            if len(matching) != 1:
                raise ValueError(f"Expected one archived record for sample {sid}")
            index = matching[0]
            record = shard_records[index]
            if len(record["conversations"]) != 5:
                raise ValueError(f"Unexpected question count for sample {sid}")
            filename = f"sample_{sid}_real.mp4"
            results[str(sid)] = dict(record, filename=filename, sample=sid,
                                     shard_archive=f"Real-Time Visual Understanding_{start}-{start + 49}.zip",
                                     asset=assets["videos"][index])
    return results


def archived_prompts():
    path = ROOT / "evidence/autodl_2026-10-25/logs/streamingbench_50_kv50000.log"
    lines = path.read_text(encoding="utf-8").split("\n")
    return [lines[i - 1].strip().split(" question: ", 1)[1] for i in (5395, 5396)]


def geometry(tokenizer_file, clips):
    from tokenizers import Tokenizer

    tokenizer = Tokenizer.from_file(str(tokenizer_file))
    prefix = len(tokenizer.encode(SYSTEM).ids)
    if prefix != 13:
        raise ValueError("Pinned system prompt length differs")
    schedules = {}
    for sid, clip in clips.items():
        questions = clip["conversations"]
        prompts = [design.prompt_text(q) for q in questions]
        schedules[sid] = dict(prefix=prefix, prompts=prompts, questions=[q["question"] for q in questions],
                              schedule=[[q["end_time"], len(tokenizer.encode(prompt).ids)]
                                        for q, prompt in zip(questions, prompts, strict=True)])
    return schedules


def source_fingerprint():
    names = ("scripts/run_streaming_memory_study.py", "scripts/streaming_memory_model.py",
             "scripts/streaming_memory_worker.py", "scripts/profile_streaming_gate0.py",
             "scripts/run_siglip_vision_diagnostic.py", "scripts/run_streaming_gate1.py",
             "scripts/twinpast_backbone_model_cell.py",
             "inference/llavaov_hermes.py", "inference/reindex_1d.py", "inference/abstract_hermes.py")
    return {name: sha(ROOT / name) for name in names}


def checkpoints(work):
    return {model: work / "models" / model for model in design.MODELS}


def file_identity(path):
    stat = path.stat()
    return [stat.st_size, stat.st_mtime_ns, stat.st_ino]


def prepare(work, clips, fetch):
    from run_streaming_gate1 import fetch_media, media_valid
    from twinpast_backbone_model_cell import METADATA, SHARDS

    paths = checkpoints(work)
    if fetch:
        from huggingface_hub import snapshot_download

        for model, path in paths.items():
            snapshot_download(REPO.format(model), revision=REVISIONS[model], local_dir=path,
                              allow_patterns=["*.json", "*.txt", "*.safetensors", "*.model", "*.vocab"])
        fetch_media(work / "media", clips.values())
        return
    fingerprints = {}
    for model, path in paths.items():
        expected = SMALL_HASHES if model == "0.5b" else {
            name: digest for name, _, digest in (*METADATA, *SHARDS)}
        # This optional compatibility location is not required by the pinned loader.
        verified = {name: sha(path / name) for name in expected
                    if name != "video_processor/preprocessor_config.json" or (path / name).is_file()}
        if any(expected[name] != digest for name, digest in verified.items()):
            raise ValueError(f"{model} checkpoint does not match pinned hashes")
        fingerprints[model] = verified
    for clip in clips.values():
        if not media_valid(work / "media", clip):
            raise ValueError(f"Missing or modified media file: {clip['filename']}")
    files = [path / name for model, path in paths.items() for name in fingerprints[model]]
    files.extend(work / "media" / clip["filename"] for clip in clips.values())
    manifest = dict(source_sha256=source_fingerprint(),
                    asset_identity={str(path.relative_to(work)): file_identity(path) for path in files},
                    model_sha256=fingerprints, prepared_media={
                        sid: clip["asset"]["sha256"] for sid, clip in clips.items()},
                    models={name: geometry(path / "tokenizer.json", clips)
                            for name, path in paths.items()}, probe_prompts=archived_prompts())
    immutable(work / "prepared.json", manifest)
    print("Prepared both pinned checkpoints and 11 media files", flush=True)


@contextmanager
def session_lock(output):
    # flock is released by the OS even when tmux or the coordinator dies.
    import fcntl

    with (output / "session.lock").open("a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            yield
        finally:
            fcntl.flock(handle, fcntl.LOCK_UN)


def validate_worker(data, job):
    if data.get("status") != "ok" or (data.get("cell"), data.get("mode")) != (job["cell"], job["mode"]):
        raise ValueError("Worker result identity or status differs")
    for field in ("peak_allocated_MiB", "peak_reserved_MiB"):
        if not math.isfinite(data[field]) or data[field] <= 0:
            raise ValueError(f"Invalid worker field {field}")
    if data["peak_reserved_MiB"] < data["peak_allocated_MiB"]:
        raise ValueError("Reserved memory is below allocated memory")
    if not data.get("peak_rope") or data["peak_rope"]["peak_allocated_MiB"] != data["peak_allocated_MiB"]:
        raise ValueError("Missing RoPE row counts at allocated peak")
    if not data["chunks"] or not data["tensor_sha256"]:
        raise ValueError("Missing FIFO or tensor parity evidence")
    if [a["question"] for a in data["answers"]] != list(range(len(job["schedule"]))):
        raise ValueError("Worker did not answer every registered question")
    if any(not a["tokens"] or len(a["tokens"]) > 16 for a in data["answers"]):
        raise ValueError("Invalid greedy token evidence")
    if job["mode"] == "attribution" and set(data["stages"]) != set(design.STAGES):
        raise ValueError("Incomplete stage coverage")


def launch(job, folder, timeout, fake=False):
    folder.mkdir(parents=True, exist_ok=True)
    immutable(folder / "job.json", job)
    result = folder / "worker.json"
    receipt = folder / "receipt.json"
    if receipt.exists():
        data = read_json(result)
        if read_json(receipt)["sha256"] != sha(result):
            raise ValueError("Completed worker result hash differs")
        return data
    if timeout <= 0:
        raise TimeoutError("Block deadline reached")
    script = ROOT / "scripts" / (
        "test_streaming_memory_study.py" if fake else "streaming_memory_worker.py")
    temporary = folder / "attempt.json"
    if temporary.exists():
        temporary.unlink()
    command = [sys.executable, "-u", "-B", str(script), str(folder / "job.json"), str(temporary)]
    with (folder / "worker.log").open("ab") as log:
        run = subprocess.run(command, check=False, stdout=log, stderr=subprocess.STDOUT,
                             timeout=timeout, stdin=subprocess.DEVNULL)
    if not temporary.is_file():
        raise RuntimeError(f"Worker exited {run.returncode} without a result. See {folder / 'worker.log'}")
    data = read_json(temporary)
    if run.returncode == 42 and (data.get("status"), data.get("cell"), data.get("mode")) == (
            "cuda_oom", job["cell"], job["mode"]):
        if not job.get("capacity_boundary"):
            raise RuntimeError(f"OOM on predicted-fit cell {job['cell']}")
    elif run.returncode or data.get("status") != "ok":
        raise RuntimeError(f"Unexpected worker failure ({run.returncode}). See {folder / 'worker.log'}")
    elif job["mode"] != "probe":
        validate_worker(data, job)
    temporary.replace(result)
    immutable(receipt, dict(sha256=sha(result), returncode=run.returncode))
    return data


def offsets_file(output, anchors):
    anchor_hash = hashlib.sha256(json.dumps(anchors, sort_keys=True).encode()).hexdigest()
    record = dict(anchor_sha256=anchor_hash, offsets_MiB=design.fit_offsets(anchors),
                  backend="flash_or_efficient_sdpa")
    immutable(output / "calibration.json", record)
    return record["offsets_MiB"]


def assert_parity(reference, candidate):
    for key in ("answers", "chunks", "tensor_sha256"):
        if reference[key] != candidate[key]:
            raise ValueError(f"Parity failed ({key}): {reference['cell']} vs {candidate['cell']}")


def score_sweep(rows):
    # A completed full-stack boundary replay supplies a valid allocated peak.
    # Native 7B/50K remains a capacity control outside the numeric gate.
    fit = [row for row in rows if not row["capacity_boundary"] or
           (row["cell"].endswith("-all") and row["status"] == "ok")]
    for row in fit:
        observed = row["peak_allocated_MiB"]
        predicted = row["prediction"]["predicted_peak_MiB"]
        error = abs(predicted - observed)
        row["absolute_error_MiB"] = error
        row["relative_error"] = error / observed
        row["within_limits"] = error <= 300 and error <= .05 * observed
        stage = row.get("observed_stage")
        row["correct_stage"] = None if stage is None else row["prediction"]["predicted_winning_stage"] == stage
    naive = median(abs(row["prediction"]["naive_baseline_MiB"] - row["peak_allocated_MiB"])
                   for row in fit)
    staged = median(row["absolute_error_MiB"] for row in fit)
    return dict(fit_cells=len(fit), capacity_cells=sum(row["capacity_boundary"] for row in rows),
                median_naive_error_MiB=naive, median_staged_error_MiB=staged,
                observed_stages=sorted({row["observed_stage"] for row in fit if "observed_stage" in row}),
                stage_scored=sum(row["correct_stage"] is not None for row in fit),
                stage_matches=sum(row["correct_stage"] is True for row in fit),
                error_gate_pass=all(row["within_limits"] for row in fit),
                beats_naive=staged < naive)


class Study:
    def __init__(self, work, output, manifest, clips, start, fake=False):
        self.work, self.output, self.manifest, self.clips = work, output, manifest, clips
        self.start, self.fake = start, fake

    def remaining(self, block):
        return DEADLINES[block] - (time.time() - self.start)

    def frames(self, sample, block):
        if self.fake:
            return "synthetic"
        if self.remaining(block) <= 0:
            raise TimeoutError(f"{block} deadline reached before staging")
        from run_streaming_gate1 import stage_clip

        scratch = self.work / "scratch"
        scratch.mkdir(exist_ok=True)
        ready = scratch / "ready.json"
        identity = dict(sample=sample, sha256=self.manifest["prepared_media"][str(sample)])
        if ready.exists() and read_json(ready) == identity and (scratch / "frames.npy").is_file():
            return str(scratch / "frames.npy")
        if ready.exists():
            ready.unlink()
        clip = self.clips[str(sample)]
        # Kill a blocked decoder at the same deadline as a blocked GPU worker.
        code = ("import sys; from pathlib import Path; from run_streaming_gate1 import stage_clip; "
                "stage_clip(Path(sys.argv[1]), Path(sys.argv[2]), float(sys.argv[3]))")
        subprocess.run([sys.executable, "-B", "-c", code,
                        str(self.work / "media" / clip["filename"]), str(scratch),
                        str(clip["conversations"][-1]["end_time"])], cwd=ROOT / "scripts",
                       check=True, timeout=max(.001, self.remaining(block)))
        write_json(ready, identity)
        return str(scratch / "frames.npy")

    def schedule(self, cell):
        return self.manifest["models"][cell.model][str(cell.sample)]

    def cell(self, cell, block, offsets, profile=True):
        folder = self.output / "cells" / cell.key
        folder.mkdir(parents=True, exist_ok=True)
        geometry = self.schedule(cell)
        if block == "anchor" or block == "sweep":
            predicted = design.prediction(cell, geometry["schedule"], geometry["prefix"], offsets)
            immutable(folder / "prediction.json", dict(cell=cell.key, **predicted))
            print(json.dumps(dict(event="prediction_before_worker", cell=cell.key, **predicted)), flush=True)
        else:
            predicted = None
        existing = folder / "result.json"
        if existing.exists():
            row = read_json(existing)
            for mode in ("lean", "attribution") if profile and row["status"] == "ok" else ("lean",):
                attempt = folder / mode
                if sha(attempt / "worker.json") != read_json(attempt / "receipt.json")["sha256"]:
                    raise ValueError(f"Completed worker hash differs: {cell.key}")
            if row.get("cell") != cell.key or (predicted is not None and row["prediction"] != predicted):
                raise ValueError(f"Completed cell provenance differs: {cell.key}")
            return row
        job = dict(geometry, cell=cell.key, arm=cell.arm, budget=cell.budget, frames=cell.frames,
                   capacity_boundary=cell.capacity_boundary,
                   checkpoint=str(checkpoints(self.work)[cell.model]),
                   frames_path=self.frames(cell.sample, block))
        lean = launch(dict(job, mode="lean"), folder / "lean", self.remaining(block), self.fake)
        preflight_hardware = read_json(self.output / "preflight.json").get("hardware")
        if not self.fake and lean["status"] == "ok" and lean["hardware"] != preflight_hardware:
            raise ValueError("Replay hardware or pinned runtime differs from preflight")
        row = dict(cell=cell.key, capacity_boundary=cell.capacity_boundary, prediction=predicted, **{
            k: v for k, v in lean.items() if k != "cell"})
        if lean["status"] == "ok" and profile:
            attributed = launch(dict(job, mode="attribution"), folder / "attribution",
                                self.remaining(block), self.fake)
            if attributed["status"] == "ok":
                if not self.fake and attributed["hardware"] != preflight_hardware:
                    raise ValueError("Attribution hardware or runtime differs from preflight")
                assert_parity(lean, attributed)
                stages = attributed["stages"]
                measured = {stage: stages[stage]["peak_allocated_MiB"] for stage in design.STAGES}
                row.update(observed_stages_MiB=measured, observed_stage=max(measured, key=measured.get),
                           stage_profile_sha256=sha(folder / "attribution/worker.json"),
                           attribution_minus_lean_MiB=attributed["peak_allocated_MiB"] -
                           lean["peak_allocated_MiB"])
            else:
                row["attribution_status"] = "cuda_oom"
        if lean["status"] == "ok" and (cell.model, cell.budget, cell.arm) == ("7b", 784, "all"):
            row["under_16384_MiB"] = {
                "allocated": lean["peak_allocated_MiB"] < 16384,
                "reserved": lean["peak_reserved_MiB"] < 16384}
        immutable(existing, row)
        return row

    def block(self, block):
        done = self.output / f"{block}.json"
        if done.exists() and block != "archive":
            if block == "sweep" and not read_json(done)["error_gate_pass"]:
                raise ValueError("Stored sweep fails the allocated-peak error gate")
            return
        order = list(DEADLINES)
        if block != "archive" and order.index(block) and not (
                self.output / f"{order[order.index(block) - 1]}.json").exists():
            raise ValueError(f"Complete preceding block before {block}")
        if self.remaining(block) <= 0:
            raise TimeoutError(f"{block} deadline passed")
        if block == "preflight":
            if not self.fake and any(file_identity(self.work / name) != signature
                                    for name, signature in self.manifest["asset_identity"].items()):
                raise ValueError("A hash-verified model or media file changed after preparation")
            probe_dir = self.output / "probe"
            job = dict(cell="preflight", mode="probe", arm="native", budget=50000,
                       checkpoint=str(checkpoints(self.work)["0.5b"]),
                       probe_prompts=self.manifest["probe_prompts"],
                       partial=str(probe_dir / "partial.json"))
            data = launch(job, probe_dir, min(120, self.remaining(block)), self.fake)
            if data.get("forced_backend") != "flash_or_efficient_sdpa" or len(data["rows"]) != 6:
                raise ValueError("Preflight did not establish the registered fused backend")
        elif block == "anchor":
            anchors = [self.cell(cell, block, design.ZERO) for cell in design.ANCHOR]
            for arm in anchors[1:]:
                assert_parity(anchors[0], arm)
            data = dict(cells=[row["cell"] for row in anchors], offsets_MiB=offsets_file(self.output, anchors))
        elif block == "sweep":
            anchor_rows = [read_json(self.output / "cells" / cell.key / "result.json")
                           for cell in design.ANCHOR]
            offsets = offsets_file(self.output, anchor_rows)
            rows = [self.cell(cell, block, offsets) for cell in design.SWEEP]
            data = dict(score_sweep(rows), rows=rows)
            data["capacity_status"] = {
                row["cell"]: ("predicted_capacity_limit_observed" if row["status"] == "cuda_oom"
                              else "boundary_cell_completed")
                for row in rows if row["capacity_boundary"]
            }
        elif block == "parity":
            if not read_json(self.output / "sweep.json")["error_gate_pass"]:
                raise ValueError("Stored sweep fails the allocated-peak error gate")
            data = dict(questions=50, clips=10, model_question_pairs=100, pairs=[])
            offsets = read_json(self.output / "calibration.json")["offsets_MiB"]
            for left, right in zip(design.PARITY[::2], design.PARITY[1::2], strict=True):
                a, b = (self.cell(cell, block, offsets, profile=False) for cell in (left, right))
                assert_parity(a, b)
                data["pairs"].append(dict(native=a["cell"], combined=b["cell"], questions=len(a["answers"])))
        else:
            archive = self.output.with_suffix(".zip")
            temporary = archive.with_suffix(".zip.tmp")
            subprocess.run([sys.executable, "-m", "zipfile", "-c", str(temporary), str(self.output)],
                           check=True, timeout=self.remaining(block))
            data = dict(archive=str(archive), sha256=sha(temporary))
            temporary.replace(archive)
            write_json(done, data)
            return
        immutable(done, data)
        print(json.dumps(dict(event="block_complete", block=block, remaining_s=self.remaining(block))), flush=True)
        if block == "sweep" and not data["error_gate_pass"]:
            raise ValueError("Held-out 300 MiB / 5% peak-error kill criterion triggered")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, default=Path("/root/autodl-tmp/memory-study"))
    parser.add_argument("--block", required=True,
                        choices=["fetch", "prepare", "plan", *DEADLINES, "all"])
    parser.add_argument("--session-start", type=int, help="Unix seconds at start of GPU billing")
    args = parser.parse_args()
    work = args.work.resolve()
    work.mkdir(parents=True, exist_ok=True)
    clips = study_media()
    if args.block in ("fetch", "prepare"):
        prepare(work, clips, args.block == "fetch")
        return
    prepared = read_json(work / "prepared.json")
    if source_fingerprint() != prepared["source_sha256"]:
        raise ValueError("Run sources differ from prepared manifest")
    output = work / "run"
    if args.block == "plan":
        for cell in design.SWEEP:
            details = prepared["models"][cell.model][str(cell.sample)]
            print(json.dumps(dict(cell=cell.key, capacity_boundary=cell.capacity_boundary,
                                  **design.prediction(cell, details["schedule"], details["prefix"],
                                                      design.ZERO))))
        return
    output.mkdir(exist_ok=True)
    with session_lock(output):
        state = output / "session.json"
        start = args.session_start
        if state.exists() and start is None:
            start = read_json(state)["session_start"]
        if start is None or start > time.time():
            raise ValueError("Provide the session start timestamp from the start of GPU billing")
        immutable(state, dict(session_start=start, prepared_sha256=sha(work / "prepared.json")))
        study = Study(work, output, prepared, clips, start)
        try:
            for block in DEADLINES if args.block == "all" else (args.block,):
                study.block(block)
        except Exception:
            if args.block == "all" and study.remaining("archive") > 0:
                study.block("archive")
            raise


if __name__ == "__main__":
    main()
