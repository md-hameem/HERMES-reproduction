"""Complete the registered partial run without changing its runtime or frozen offsets."""

import argparse
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import run_streaming_memory_study as study
import streaming_memory_model as design
import streaming_memory_worker as worker

PARENT_SHA = "b456f90e26e19d0424e2df67b1bb9d5dd6f28301c208dd9034f2bb6791bc9f16"
HARD_STOP = 3600
ARCHIVE_RESERVE = 120
FULL, NATIVE = design.SWEEP[-2:]
GUARD = "Shared RoPE requires identical cos_cached buffers across layers"
SCRIPT = Path(__file__).resolve()


def digest(data):
    return hashlib.sha256(data).hexdigest()


def check_equal(actual, expected, message):
    if actual != expected:
        raise ValueError(message)


class Parent:
    def __init__(self, archive, prepared):
        check_equal(study.sha(archive), PARENT_SHA, "Parent ZIP hash differs")
        self.archive = archive
        with ZipFile(archive) as bundle:
            check_equal(bundle.testzip(), None, "Parent ZIP CRC failure")
            self.members = {n[4:]: bundle.read(n) for n in bundle.namelist()
                            if n.startswith("run/") and not n.endswith("/")}
        self.prepared_bytes = prepared.read_bytes()
        self.session = self.read("session.json")
        check_equal(digest(self.prepared_bytes), self.session["prepared_sha256"],
                    "Prepared manifest does not belong to this session")
        self.manifest = json.loads(self.prepared_bytes)
        check_equal(study.source_fingerprint(), self.manifest["source_sha256"],
                    "Pinned runtime hashes differ")
        self.hardware = self.read("preflight.json")["hardware"]
        anchors = [self.read(f"cells/{c.key}/result.json") for c in design.ANCHOR]
        self.calibration = self.read("calibration.json")
        check_equal(digest(json.dumps(anchors, sort_keys=True).encode()),
                    self.calibration["anchor_sha256"], "Frozen calibration anchor hash differs")
        self.offsets = self.calibration["offsets_MiB"]
        check_equal(set(self.offsets), set(design.ZERO), "Unexpected frozen offsets")
        check_equal(self.read("anchor.json")["offsets_MiB"], self.offsets, "Anchor offsets differ")
        self.completed = [self.complete_row(cell) for cell in design.SWEEP[:-2]]
        self.full_lean = self.replay(FULL, "lean")
        self.full_prediction = self.archived_prediction(FULL)
        self.failed_job = self.read(f"cells/{FULL.key}/attribution/job.json")
        failed_prefix = f"cells/{FULL.key}/attribution/"
        self.failed_log = self.members[failed_prefix + "worker.log"]
        if (f"ValueError: {GUARD}" not in self.failed_log.decode(errors="replace").splitlines()
                or failed_prefix + "receipt.json" in self.members
                or "sweep.json" in self.members or "parity.json" in self.members
                or any(n.startswith(f"cells/{NATIVE.key}/") for n in self.members)):
            raise ValueError("Parent is not the registered partial failure")
        lean_job = self.read(f"cells/{FULL.key}/lean/job.json")
        check_equal(self.failed_job, dict(lean_job, mode="attribution"), "Archived jobs differ")
        self.parity = {cell.key: self.replay(cell, "lean")
                       for cell in design.PARITY if cell.sample == 245}

    def read(self, member):
        return json.loads(self.members[member])

    def prediction(self, cell):
        spec = self.manifest["models"][cell.model][str(cell.sample)]
        return design.prediction(cell, spec["schedule"], spec["prefix"], self.offsets)

    def archived_prediction(self, cell):
        expected = self.prediction(cell)
        check_equal(self.read(f"cells/{cell.key}/prediction.json"),
                    dict(cell=cell.key, **expected), "Frozen prediction differs")
        return expected

    def replay(self, cell, mode):
        prefix = f"cells/{cell.key}/{mode}/"
        output = self.read(prefix + "worker.json")
        check_equal(self.read(prefix + "receipt.json"),
                    dict(sha256=digest(self.members[prefix + "worker.json"]), returncode=0),
                    "Reused worker receipt differs")
        job = self.read(prefix + "job.json")
        check_equal((job["cell"], job["mode"]), (cell.key, mode), "Archived job identity differs")
        study.validate_worker(output, job)
        check_equal(output["hardware"], self.hardware, "Reused worker hardware differs")
        return output

    def complete_row(self, cell):
        lean, attributed = (self.replay(cell, mode) for mode in ("lean", "attribution"))
        study.assert_parity(lean, attributed)
        row = self.read(f"cells/{cell.key}/result.json")
        check_equal(row["prediction"], self.archived_prediction(cell), "Saved cell prediction differs")
        for name in ("answers", "chunks", "tensor_sha256", "peak_allocated_MiB", "peak_reserved_MiB"):
            check_equal(row[name], lean[name], "Saved cell differs from lean receipt")
        peaks = stage_peaks(attributed)
        check_equal(row["observed_stages_MiB"], peaks, "Saved attribution stage measurements differ")
        check_equal(row["observed_stage"], max(peaks, key=peaks.get),
                    "Saved winning stage differs")
        return row


def stage_peaks(attributed):
    return {name: attributed["stages"][name]["peak_allocated_MiB"] for name in design.STAGES}


def write_row(lean, prediction, attributed=None):
    row = dict(lean, prediction=prediction, capacity_boundary=True)
    if attributed is not None and attributed["status"] == "ok":
        study.assert_parity(lean, attributed)
        stages = stage_peaks(attributed)
        row.update(observed_stages_MiB=stages, observed_stage=max(stages, key=stages.get))
    elif attributed is not None:
        row["attribution_status"] = attributed["status"]
    return row


def run_child(action, *args, timeout, log):
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="") if action in {"_stage", "_diagnostic", "_archive"} else None
    with log.open("ab") as stream:
        return subprocess.run([sys.executable, "-u", "-B", str(SCRIPT), action, *map(str, args)],
                              timeout=timeout, stdout=stream, stderr=subprocess.STDOUT, check=False, env=env)


def assert_assets(work, parent):
    for path, identity in parent.manifest["asset_identity"].items():
        if study.file_identity(work / path) != identity:
            raise ValueError(f"Prepared asset identity changed: {path}")


class Completion:
    def __init__(self, work, directory, parent, deadline, child=run_child, launch=study.launch):
        self.work, self.directory, self.parent, self.deadline = work, directory, parent, deadline
        self.child, self.launch = child, launch

    def remaining(self, ceiling=HARD_STOP):
        remaining = min(ceiling, self.deadline - time.monotonic() - ARCHIVE_RESERVE)
        if remaining <= 0:
            raise TimeoutError("Work deadline reached; preserving archive window")
        return remaining

    def preserve(self):
        (self.directory / "calibration.json").write_bytes(self.parent.members["calibration.json"])
        (self.directory / "prepared.json").write_bytes(self.parent.prepared_bytes)
        prefix = self.directory / "original_failure"
        prefix.mkdir()
        (prefix / "worker.log").write_bytes(self.parent.failed_log)
        study.write_json(prefix / "job.json", self.parent.failed_job)
        study.write_json(self.directory / "provenance.json", dict(
            parent_archive_sha256=PARENT_SHA, parent_session=self.parent.session,
            frozen_calibration_sha256=digest(self.parent.members["calibration.json"]),
            parent_preflight_hardware=self.parent.hardware,
            runtime_source_sha256=self.parent.manifest["source_sha256"],
            completion_driver_sha256=study.sha(SCRIPT),
            reused_sweep_cells=[cell.key for cell in design.SWEEP[:-2]],
            reused_boundary_lean=FULL.key, reused_parity_lean=list(self.parent.parity)))

    def hardware(self):
        path = self.directory / "hardware.json"
        result = self.child("_hardware", path, timeout=self.remaining(60),
                            log=self.directory / "hardware.log")
        result.check_returncode()
        check_equal(study.read_json(path), self.parent.hardware,
                    "Completion hardware or pinned software differs from parent")

    def stage(self, sample, target):
        clip = study.study_media()[str(sample)]
        run = self.child("_stage", self.work / "media" / clip["filename"], target,
                         clip["conversations"][-1]["end_time"], timeout=self.remaining(),
                         log=self.directory / "staging.log")
        run.check_returncode()
        return target / "frames.npy"

    def job(self, cell, mode, frames):
        spec = self.parent.manifest["models"][cell.model][str(cell.sample)]
        return dict(spec, cell=cell.key, mode=mode, arm=cell.arm, frames=cell.frames,
                    budget=cell.budget, capacity_boundary=cell.capacity_boundary,
                    checkpoint=str(study.checkpoints(self.work)[cell.model]), frames_path=str(frames))

    def predict(self, cell):
        row = self.parent.prediction(cell)
        folder = self.directory / "cells" / cell.key
        folder.mkdir(parents=True, exist_ok=True)
        study.immutable(folder / "prediction.json", row)
        print(json.dumps(dict(event="frozen_prediction", cell=cell.key, **row)), flush=True)
        return row

    def retry(self, frames):
        folder = self.directory / "cells" / FULL.key / "attribution"
        folder.mkdir(parents=True, exist_ok=False)
        job = dict(self.parent.failed_job, frames_path=str(frames),
                   checkpoint=str(study.checkpoints(self.work)[FULL.model]))
        study.immutable(folder / "job.json", job)
        output = folder / "worker.json"
        captured = folder / "rope_capture.pt"
        result = self.child("_retry", folder / "job.json", output, captured,
                            timeout=self.remaining(), log=folder / "worker.log")
        if result.returncode:
            if captured.is_file() and result.returncode == 1:
                report = folder / "rope_diagnostic.json"
                try:
                    diagnostic = self.child("_diagnostic", captured, report, timeout=self.remaining(60),
                                            log=folder / "diagnostic.log")
                    diagnostic.check_returncode()
                except (TimeoutError, subprocess.TimeoutExpired, subprocess.CalledProcessError) as exc:
                    study.write_json(folder / "diagnostic_status.json", dict(error=str(exc)))
                raise RuntimeError("Second shared RoPE guard rejection. No further GPU work.")
            result.check_returncode()
        data = study.read_json(output)
        study.validate_worker(data, job)
        check_equal(data["hardware"], self.parent.hardware, "Retry hardware differs from parent")
        study.immutable(folder / "receipt.json", dict(sha256=study.sha(output), returncode=0))
        return data

    def replay(self, cell, mode, frames):
        job = self.job(cell, mode, frames)
        folder = self.directory / "cells" / cell.key / mode
        result = self.launch(job, folder, self.remaining())
        if result["status"] == "ok":
            check_equal(result["hardware"], self.parent.hardware, "Completion worker hardware differs")
        return result

    def parity(self, scratch):
        pairs = []
        for sample in design.HOLDOUT:
            cells = [c for c in design.PARITY if c.sample == sample]
            frames = None if sample == 245 else self.stage(sample, scratch)
            for left, right in zip(cells[::2], cells[1::2], strict=True):
                a, b = (self.parent.parity[c.key] if sample == 245 else self.replay(c, "lean", frames)
                        for c in (left, right))
                study.assert_parity(a, b)
                pairs.append(dict(sample=sample, model=left.model, questions=len(a["answers"]),
                                  reused=sample == 245, native=left.key, combined=right.key))
                study.write_json(self.directory / "parity_progress.json", dict(pairs=pairs))
                print(json.dumps(dict(event="parity_pair", **pairs[-1])), flush=True)
        totals = {model: sum(row["questions"] for row in pairs if row["model"] == model)
                  for model in design.MODELS}
        check_equal(totals, {"0.5b": 50, "7b": 50}, "Incomplete parity coverage")
        check_equal(len({row["sample"] for row in pairs}), 10, "Incomplete clip coverage")
        study.write_json(self.directory / "parity.json", dict(
            clips=10, questions=50, model_question_pairs=sum(totals.values()),
            exact_greedy_pairs=sum(totals.values()), exact_choice_pairs=sum(totals.values()),
            questions_per_model=totals, pairs=pairs))

    def execute(self):
        self.preserve()
        assert_assets(self.work, self.parent)
        self.hardware()
        with tempfile.TemporaryDirectory(prefix="scratch-", dir=self.directory.parent) as directory:
            scratch = Path(directory)
            frames = self.stage(245, scratch)
            self.predict(FULL)
            attributed = self.retry(frames)
            full = write_row(self.parent.full_lean, self.parent.full_prediction, attributed)
            study.write_json(self.directory / "cells" / FULL.key / "result.json", full)
            print(json.dumps(dict(event="attribution_retry_passed", cell=FULL.key)), flush=True)
            native_prediction = self.predict(NATIVE)
            lean = self.replay(NATIVE, "lean", frames)
            attributed = self.replay(NATIVE, "attribution", frames) if lean["status"] == "ok" else None
            native = write_row(lean, native_prediction, attributed)
            study.write_json(self.directory / "cells" / NATIVE.key / "result.json", native)
            rows = [*self.parent.completed, full, native]
            score = design_score(rows)
            study.write_json(self.directory / "sweep.json", score)
            print(json.dumps(dict(event="combined_sweep", error_gate_pass=score["error_gate_pass"],
                                  stage_matches=score["stage_matches"], stage_scored=score["stage_scored"])),
                  flush=True)
            if not score["error_gate_pass"]:
                raise RuntimeError("Frozen 300 MiB / 5% peak-error gate failed")
            self.parity(scratch)


def design_score(rows):
    return dict(study.score_sweep(rows), rows=rows, capacity_status={
        row["cell"]: row["status"] for row in rows if row["capacity_boundary"]
    })


def capture_rope_failure(model, error, target):
    import torch

    reference = model.language_model.model.layers[0].self_attn.rotary_emb.cos_cached
    for index, layer in enumerate(model.language_model.model.layers):
        attention = layer.self_attn
        value = attention.rotary_emb.cos_cached
        compatible = (value.device == attention.q_proj.weight.device and value.dtype == reference.dtype
                      and value.shape == reference.shape and not value.is_meta and not reference.is_meta)
        if compatible and torch.equal(value.contiguous().view(torch.uint8),
                                      reference.contiguous().view(torch.uint8)):
            continue
        def snapshot(tensor):
            return dict(device=str(tensor.device), dtype=str(tensor.dtype), shape=list(tensor.shape),
                        tensor=None if tensor.is_meta else tensor.detach().cpu().contiguous())
        torch.save(dict(layer=index, buffer="cos_cached", reference_layer=0, error=str(error),
                        reference=snapshot(reference), failing=snapshot(value),
                        weight_device=str(attention.q_proj.weight.device)), target)
        return
    raise RuntimeError("Failed to isolate the reported cos_cached predicate")


def guarded_retry(job_path, output, capture):
    import torch
    from inference.llavaov_hermes import LlavaOneVision_Hermes

    original = LlavaOneVision_Hermes._share_qwen2_rope_tables

    def instrumented(model):
        try:
            return original(model)
        except ValueError as error:
            if str(error) == GUARD:
                capture_rope_failure(model, error, capture)
            raise

    job = study.read_json(job_path)
    check_equal((job["cell"], job["mode"]), (FULL.key, "attribution"), "Unexpected retry job")
    LlavaOneVision_Hermes._share_qwen2_rope_tables = instrumented
    try:
        with torch.inference_mode():
            device = worker.hardware(torch)
            result = worker.replay(torch, job)
        study.write_json(output, dict(result, hardware=device))
    finally:
        LlavaOneVision_Hermes._share_qwen2_rope_tables = original


def diagnose(capture, target):
    import torch

    data = torch.load(capture, weights_only=True, map_location="cpu")
    reference, failing = data["reference"].pop("tensor"), data["failing"].pop("tensor")
    data.update(max_float_difference=None, max_ulp_difference=None, unequal_bytes=None)
    if reference is not None and failing is not None and reference.shape == failing.shape:
        finite = torch.isfinite(reference) & torch.isfinite(failing)
        data["nonfinite_pairs"] = int((~finite).sum())
        if finite.any():
            data["max_float_difference"] = float((reference[finite].double() - failing[finite].double()).abs().max())
        if reference.dtype == failing.dtype:
            data["unequal_bytes"] = int((reference.view(torch.uint8) != failing.view(torch.uint8)).sum())
            bits = {torch.float16: torch.int16, torch.bfloat16: torch.int16, torch.float32: torch.int32}
            if reference.dtype in bits and finite.any():
                def ordered(tensor):
                    raw = tensor.view(bits[tensor.dtype]).to(torch.int64)
                    sign = 1 << (8 * tensor.element_size() - 1)
                    return torch.where(raw < 0, -(raw + sign), raw)
                data["max_ulp_difference"] = int((ordered(reference)[finite] - ordered(failing)[finite]).abs().max())
    study.write_json(target, data)


def package(directory, receipt, archive):
    temporary = archive.with_suffix(".zip.tmp")
    with ZipFile(temporary, "x", compression=ZIP_DEFLATED) as bundle:
        for path in sorted(directory.rglob("*")):
            if path.is_file():
                bundle.write(path, path.relative_to(directory.parent))
    with ZipFile(temporary) as bundle:
        check_equal(bundle.testzip(), None, "Completion archive failed CRC validation")
        provenance = json.loads(bundle.read("run/provenance.json"))
        check_equal(provenance["parent_archive_sha256"], PARENT_SHA, "Completion archive parent differs")
        check_equal(digest(bundle.read("run/calibration.json")), provenance["frozen_calibration_sha256"],
                    "Packaged calibration differs")
    value = dict(parent_archive_sha256=PARENT_SHA, sha256=study.sha(temporary),
                 archive=archive.name, status=study.read_json(directory / "completion.json")["status"])
    temporary.replace(archive)
    study.immutable(receipt, value)


def main():
    deadline = time.monotonic() + HARD_STOP
    internal = sys.argv[1:2]
    if internal == ["_hardware"]:
        import torch
        study.write_json(Path(sys.argv[2]), worker.hardware(torch))
        return
    if internal == ["_stage"]:
        from run_streaming_gate1 import stage_clip
        stage_clip(Path(sys.argv[2]), Path(sys.argv[3]), float(sys.argv[4]))
        return
    if internal == ["_retry"]:
        sys.path.insert(0, str(study.ROOT))
        guarded_retry(*map(Path, sys.argv[2:]))
        return
    if internal == ["_diagnostic"]:
        diagnose(*map(Path, sys.argv[2:]))
        return
    if internal == ["_archive"]:
        package(*map(Path, sys.argv[2:]))
        return

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, default=Path("/root/autodl-tmp/memory-study"))
    parser.add_argument("--parent", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--check", action="store_true", help="Verify parent and local assets without CUDA")
    args = parser.parse_args()
    work = args.work.resolve()
    archive = (args.parent or work / "run.zip").resolve()
    parent = Parent(archive, work / "prepared.json")
    assert_assets(work, parent)
    if args.check:
        print("CPU CHECK OK: original parent, runtime hashes, frozen calibration and local assets", flush=True)
        return
    output = (args.output or work / "completion-32g").resolve()
    protected = (work / "run", work / "models", work / "media", work / "scratch")
    if any(output.is_relative_to(path.resolve()) for path in protected):
        raise ValueError("Completion output would modify the original study or its assets")
    output.mkdir(parents=True, exist_ok=False)
    directory = output / "run"
    directory.mkdir()
    completion = Completion(work, directory, parent, deadline)
    failure = None
    try:
        completion.execute()
    except (Exception, KeyboardInterrupt) as error:
        failure = error
    study.write_json(directory / "completion.json", dict(
        status="complete" if failure is None else "stopped",
        error=None if failure is None else f"{type(failure).__name__}: {failure}",
        elapsed_s=HARD_STOP - (deadline - time.monotonic())))
    receipt, bundle = output / "completion_archive.json", output / "completion_run.zip"
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise TimeoutError("Hard stop reached before packaging")
    run_child("_archive", directory, receipt, bundle, timeout=remaining,
              log=output / "archive.log").check_returncode()
    print(json.dumps(study.read_json(receipt)), flush=True)
    if failure:
        raise failure


if __name__ == "__main__":
    main()
