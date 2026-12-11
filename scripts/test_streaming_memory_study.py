"""CPU dry run with real subprocess boundaries and synthetic worker outputs."""

import contextlib
import io
import json
import sys
import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import run_streaming_memory_study as runner
import streaming_memory_model as design
from streaming_memory_worker import align_mask_storage, hardware, write_json


def fake_worker(job_path, output):
    job = runner.read_json(job_path)
    common = dict(cell=job["cell"], mode=job["mode"])
    if job["mode"] == "probe":
        write_json(output, dict(common, status="ok", rows=[{}] * 6,
                                forced_backend="flash_or_efficient_sdpa"))
        return 0
    if (job["capacity_boundary"] and not job.get("force_fit")) or job.get("force_oom"):
        write_json(output, dict(common, status="cuda_oom", error="synthetic CUDA OOM"))
        return 42
    sample, model, frames, budget, arm = job["cell"].split("-")
    cell = design.Cell(int(sample), model, int(frames[1:]), int(budget[2:]), arm)
    predicted = design.prediction(cell, job["schedule"], job["prefix"], design.ZERO)
    measured = {stage: amount + i + 5.0 for i, (stage, amount) in
                enumerate(predicted["stages_MiB"].items())}
    peak = max(measured.values())
    stages = {stage: dict(peak_allocated_MiB=amount) for stage, amount in measured.items()}
    write_json(output, dict(common, status="ok", stages=stages, peak_allocated_MiB=peak,
                            peak_reserved_MiB=peak + 32.0, tensor_sha256="dummy",
                            chunks=[[0, 0, 1, 1, 1, 1, 1]],
                            peak_rope=dict(peak_allocated_MiB=peak, rope_rows_before=[32768],
                                           rope_rows_after=[32768], rope_rows_at_peak=[32768]),
                            answers=[dict(question=i, tokens=[20, 21], choice="A")
                                     for i in range(len(job["schedule"]))]))
    return 0


class DryRun(unittest.TestCase):
    def test_prepare_imports_hashes_without_notebook_setup(self):
        from twinpast_backbone_model_cell import METADATA, SHARDS

        expected = {"0.5b": runner.SMALL_HASHES, "7b": {
            name: sha for name, _, sha in (*METADATA, *SHARDS)
        }}
        clips = runner.study_media()
        geometry = {"453": {"prefix": 13, "schedule": [[1, 1]]}}
        with tempfile.TemporaryDirectory() as directory:
            work = Path(directory)
            for model, hashes in expected.items():
                root = runner.checkpoints(work)[model]
                for name in hashes:
                    item = root / name
                    item.parent.mkdir(parents=True, exist_ok=True)
                    item.touch()
            (work / "media").mkdir()
            for clip in clips.values():
                (work / "media" / clip["filename"]).touch()
            with patch.object(runner, "sha", side_effect=lambda path: (
                expected[path.relative_to(work).parts[1]][
                    Path(*path.relative_to(work).parts[2:]).as_posix()]
                if path.is_relative_to(work) else "source-sha"
            )), patch.object(runner, "geometry", return_value=geometry), patch(
                "run_streaming_gate1.media_valid", return_value=True
            ), contextlib.redirect_stdout(io.StringIO()):
                runner.prepare(work, clips, fetch=False)
            manifest = runner.read_json(work / "prepared.json")
            self.assertEqual(manifest["model_sha256"], expected)
            self.assertEqual(len(manifest["prepared_media"]), 11)
            self.assertIn("scripts/twinpast_backbone_model_cell.py", manifest["source_sha256"])

    def test_hardware_uses_capacity_and_logs_actual_device(self):
        cuda = SimpleNamespace(device_count=lambda: 1,
                               get_device_name=lambda _: "NVIDIA GeForce RTX 4080 test device",
                               get_device_properties=lambda _: SimpleNamespace(total_memory=32760 * design.MIB))
        torch = SimpleNamespace(cuda=cuda, __version__="2.10.0+cu128",
                                version=SimpleNamespace(cuda="12.8"))
        with patch("subprocess.check_output", return_value="595.71.05\n"):
            result = hardware(torch)
            self.assertEqual(result["gpu"], "NVIDIA GeForce RTX 4080 test device")
            self.assertEqual(result["total_MiB"], 32760)
            cuda.get_device_properties = lambda _: SimpleNamespace(total_memory=24000 * design.MIB)
            self.assertEqual(hardware(torch)["total_MiB"], 24000)
            cuda.get_device_properties = lambda _: SimpleNamespace(total_memory=23999 * design.MIB)
            with self.assertRaisesRegex(ValueError, "Unexpected GPU/runtime"):
                hardware(torch)
            cuda.device_count = lambda: 2
            with self.assertRaisesRegex(ValueError, "exactly one visible CUDA GPU"):
                hardware(torch)

    def test_registered_media_and_sweep(self):
        media = runner.study_media()
        self.assertEqual(tuple(map(int, media)), (453, *design.HOLDOUT))
        self.assertEqual(sum(len(media[str(i)]["conversations"]) for i in design.HOLDOUT), 50)
        self.assertEqual(len(design.SWEEP), 16)
        self.assertEqual([cell for cell in design.SWEEP if cell.capacity_boundary],
                         list(design.SWEEP[-2:]))
        self.assertEqual([cell.arm for cell in design.SWEEP[-2:]], ["all", "native"])
        self.assertEqual(len(runner.archived_prompts()), 2)

    def test_real_subprocess_dry_run_resume_and_oom(self):
        geometry = dict(prefix=13, schedule=[[21, 20], [149, 20], [287, 20], [423, 20], [556, 20]],
                        prompts=["prompt"] * 5, questions=["question"] * 5)
        manifest = dict(probe_prompts=["local", "global"],
                        models={model: {str(i): geometry for i in (453, *design.HOLDOUT)}
                                for model in design.MODELS})
        with tempfile.TemporaryDirectory() as directory, contextlib.redirect_stdout(io.StringIO()) as log:
            work = Path(directory)
            output = work / "run"
            output.mkdir()
            study = runner.Study(work, output, manifest, {}, time.time(), fake=True)
            for block in runner.DEADLINES:
                study.block(block)
            calibration = (output / "calibration.json").read_bytes()
            study.block("anchor")
            study.block("sweep")
            self.assertEqual(calibration, (output / "calibration.json").read_bytes())
            self.assertEqual(set(runner.read_json(output / "calibration.json")["offsets_MiB"]),
                             set(design.ZERO))
            sweep = runner.read_json(output / "sweep.json")
            self.assertEqual(sweep["fit_cells"], 14)
            self.assertEqual(sweep["capacity_cells"], 2)
            self.assertTrue(sweep["error_gate_pass"])
            for cell, row in zip(design.SWEEP[-2:], sweep["rows"][-2:], strict=True):
                self.assertEqual(row["status"], "cuda_oom")
                self.assertEqual(sweep["capacity_status"][cell.key], "predicted_capacity_limit_observed")
                receipt = output / "cells" / cell.key / "lean" / "receipt.json"
                self.assertEqual(runner.read_json(receipt)["returncode"], 42)
            self.assertEqual(runner.read_json(output / "parity.json")["model_question_pairs"], 100)
            self.assertTrue((work / "run.zip").is_file())
            events = [json.loads(line) for line in log.getvalue().splitlines()
                      if line.startswith("{")]
            blind = [row for row in events if row.get("event") == "prediction_before_worker"][5:]
            self.assertEqual([row["cell"] for row in blind], [cell.key for cell in design.SWEEP])
            for row in blind:
                self.assertIn("predicted_peak_MiB", row)
                self.assertIn("predicted_winning_stage", row)
                self.assertIn("naive_baseline_MiB", row)
            anchor = [runner.read_json(output / "cells" / c.key / "result.json") for c in design.ANCHOR]
            anchor[0]["peak_allocated_MiB"] += 1
            with self.assertRaisesRegex(ValueError, "Frozen record differs"):
                runner.offsets_file(output, anchor)
            with self.assertRaisesRegex(RuntimeError, "predicted-fit cell"):
                runner.launch(dict(cell="fit", mode="lean", capacity_boundary=False, force_oom=True),
                              work / "fault", 10, fake=True)
            with self.assertRaises(TimeoutError):
                runner.launch(dict(cell="fit", mode="lean"), work / "deadline", 0, fake=True)
            (output / "parity.json").unlink()
            runner.write_json(output / "sweep.json", dict(sweep, error_gate_pass=False))
            with self.assertRaisesRegex(ValueError, "Stored sweep fails"):
                study.block("parity")
            study.block("archive")
            self.assertEqual(runner.read_json(output / "archive.json")["sha256"],
                             runner.sha(work / "run.zip"))

    def test_alignment_preserves_mask_values(self):
        import torch

        original = torch.arange(21, dtype=torch.float16).reshape(1, 1, 3, 7)
        aligned = align_mask_storage(original)
        self.assertTrue(torch.equal(aligned, original))
        self.assertEqual(aligned.stride(-2) % 8, 0)
        self.assertIs(align_mask_storage(aligned), aligned)
        self.assertIsNone(align_mask_storage(None))

    def test_completed_full_stack_boundary_is_scored(self):
        cell = design.SWEEP[-2]
        plan = dict(schedule=[[556, 61]], prefix=13)
        forecast = design.prediction(cell, plan["schedule"], plan["prefix"], design.ZERO)
        job = dict(plan, cell=cell.key, mode="lean", capacity_boundary=True, force_fit=True)
        with tempfile.TemporaryDirectory() as directory:
            measured = runner.launch(job, Path(directory), 10, fake=True)
        row = dict(measured, prediction=forecast, capacity_boundary=True,
                   observed_stage=forecast["predicted_winning_stage"])
        scored = runner.score_sweep([row])
        self.assertTrue(scored["error_gate_pass"])
        self.assertEqual(scored["fit_cells"], 1)
        self.assertEqual(scored["stage_scored"], 1)
        row["peak_allocated_MiB"] += 301
        self.assertFalse(runner.score_sweep([row])["error_gate_pass"])
        del row["observed_stage"]  # Attribution replay can OOM after a successful lean replay.
        self.assertEqual(runner.score_sweep([row])["stage_scored"], 0)


if __name__ == "__main__":
    if len(sys.argv) == 3 and Path(sys.argv[1]).name == "job.json":
        raise SystemExit(fake_worker(*map(Path, sys.argv[1:])))
    unittest.main()
