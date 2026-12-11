"""CPU checks against the actual archived parent."""

import contextlib
import copy
import io
import subprocess
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

import run_streaming_memory_completion as completion
import run_streaming_memory_study as study

EVIDENCE = study.ROOT / "evidence/archives/streaming-memory-32g-2026-12-11"


class CompletionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.parent = completion.Parent(EVIDENCE / "run.zip", EVIDENCE / "prepared.json")

    def fixture(self, native_oom=False, reject_retry=False, retry_mismatch=False, deadline=None):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        output = Path(temp.name) / "run"
        output.mkdir()
        calls = []
        stages = {name: {"peak_allocated_MiB": 100 - index}
                  for index, name in enumerate(completion.design.STAGES)}

        def child(action, *args, timeout, log):
            self.assertGreater(timeout, 0)
            calls.append(action)
            if action == "_hardware":
                study.write_json(args[0], self.parent.hardware)
            elif action == "_stage":
                (args[1] / "frames.npy").touch()
            elif action == "_retry":
                job, destination, capture = args
                self.assertEqual(study.read_json(job)["cell"], completion.FULL.key)
                if reject_retry:
                    log.write_text(f"ValueError: {completion.GUARD}\n")
                    capture.touch()
                    return subprocess.CompletedProcess(action, 1)
                row = dict(self.parent.full_lean, mode="attribution", stages=stages)
                if retry_mismatch:
                    row["tensor_sha256"] = "different-tensor"
                study.write_json(destination, row)
            elif action == "_diagnostic":
                study.write_json(args[1], dict(layer=4, max_ulp_difference=1))
            else:
                self.fail(f"Unexpected child: {action}")
            return subprocess.CompletedProcess(action, 0)

        def launch(job, _folder, timeout):
            self.assertGreater(timeout, 0)
            calls.append((job["cell"], job["mode"]))
            if native_oom and job["cell"] == completion.NATIVE.key:
                return dict(status="cuda_oom", cell=job["cell"], mode=job["mode"])
            row = copy.deepcopy(self.parent.full_lean)
            row.update(cell=job["cell"], mode=job["mode"])
            if job["mode"] == "attribution":
                row["stages"] = stages
            return row

        task = completion.Completion(
            Path(temp.name), output, self.parent,
            time.monotonic() + 3600 if deadline is None else deadline, child=child, launch=launch)
        return task, calls

    def run_fixture(self, task):
        with patch.object(completion, "assert_assets"), contextlib.redirect_stdout(io.StringIO()):
            task.execute()

    def test_links_parent_and_preserves_frozen_bytes(self):
        original = {name: study.sha(EVIDENCE / name) for name in ("run.zip", "prepared.json", "archive.json")}
        task, _ = self.fixture()
        task.work = task.directory.parent / "original-study"
        original_run = task.work / "run"
        original_run.mkdir(parents=True)
        marker = original_run / "session.log"
        marker.write_bytes(b"original session evidence\n")
        self.run_fixture(task)
        folder = task.directory
        calibration = folder / "calibration.json"
        self.assertEqual(calibration.read_bytes(), self.parent.members["calibration.json"])
        self.assertEqual(study.read_json(folder / "provenance.json")["parent_archive_sha256"],
                         original["run.zip"])
        self.assertEqual(original, {name: study.sha(EVIDENCE / name) for name in original})
        self.assertEqual(marker.read_bytes(), b"original session evidence\n")
        self.assertEqual(list(original_run.iterdir()), [marker])
        study.write_json(folder / "completion.json", dict(status="complete"))
        archive, receipt = (folder.parent / name for name in ("completion_run.zip", "completion_archive.json"))
        completion.package(folder, receipt, archive)
        self.assertEqual(study.read_json(receipt)["sha256"], study.sha(archive))
        calibration.write_bytes(calibration.read_bytes() + b"\n")
        with self.assertRaisesRegex(ValueError, "Packaged calibration differs"):
            completion.package(folder, folder.parent / "unused.json", folder.parent / "tampered.zip")
        with self.assertRaisesRegex(ValueError, "Parent ZIP hash differs"):
            completion.Parent(archive, EVIDENCE / "prepared.json")

    def test_one_retry_then_native_then_36_new_parity_workers(self):
        task, calls = self.fixture()
        self.run_fixture(task)
        self.assertEqual(calls[:5], ["_hardware", "_stage", "_retry",
                                    (completion.NATIVE.key, "lean"), (completion.NATIVE.key, "attribution")])
        self.assertEqual(calls.count("_retry"), 1)
        self.assertEqual(calls.count("_stage"), 10)
        parity = study.read_json(task.directory / "parity.json")
        self.assertEqual((parity["clips"], parity["questions"], parity["exact_greedy_pairs"],
                          parity["exact_choice_pairs"]), (10, 50, 100, 100))
        self.assertEqual(sum(isinstance(call, tuple) for call in calls[5:]), 36)
        self.assertEqual(sum(row["reused"] for row in parity["pairs"]), 2)
        result = study.read_json(task.directory / "sweep.json")
        self.assertEqual(len(result["rows"]), 16)
        self.assertEqual(result["rows"][-2]["peak_allocated_MiB"],
                         self.parent.full_lean["peak_allocated_MiB"])

    def test_second_guard_failure_diagnoses_and_stops(self):
        task, calls = self.fixture(reject_retry=True)
        with self.assertRaisesRegex(RuntimeError, "Second shared RoPE"):
            self.run_fixture(task)
        self.assertEqual(calls, ["_hardware", "_stage", "_retry", "_diagnostic"])
        self.assertIn(completion.GUARD, (task.directory / "original_failure/worker.log").read_text(
            encoding="utf-8"))
        retry = task.directory / "cells" / completion.FULL.key / "attribution"
        self.assertEqual(study.read_json(retry / "rope_diagnostic.json")["layer"], 4)
        self.assertFalse((task.directory / "parity.json").exists())

    def test_retry_mismatch_stops_before_native(self):
        task, calls = self.fixture(retry_mismatch=True)
        with self.assertRaisesRegex(ValueError, "Parity failed"):
            self.run_fixture(task)
        self.assertEqual(calls, ["_hardware", "_stage", "_retry"])

    def test_hard_stop_keeps_archive_reserve(self):
        task, calls = self.fixture(deadline=time.monotonic() + completion.ARCHIVE_RESERVE - 1)
        with self.assertRaisesRegex(TimeoutError, "archive window"):
            self.run_fixture(task)
        self.assertEqual(calls, [])
        self.assertTrue((task.directory / "original_failure/worker.log").is_file())

    def test_boundary_native_oom_skips_attribution_and_continues(self):
        task, calls = self.fixture(native_oom=True)
        self.run_fixture(task)
        self.assertIn((completion.NATIVE.key, "lean"), calls)
        self.assertNotIn((completion.NATIVE.key, "attribution"), calls)
        self.assertEqual(study.read_json(task.directory / "sweep.json")["rows"][-1]["status"], "cuda_oom")
        self.assertEqual(study.read_json(task.directory / "parity.json")["model_question_pairs"], 100)

    def test_diagnostic_reports_exact_float_and_ulp(self):
        import torch
        from test_shared_rope_tables import SharedRoPETests, rotaries

        with tempfile.TemporaryDirectory() as directory:
            capture, result = [Path(directory) / name for name in ("failure.pt", "diagnostic.json")]
            model = SharedRoPETests().model(share=True)
            value = rotaries(model)[2].cos_cached[0, 0]
            value.copy_(torch.nextafter(value, torch.zeros_like(value)))
            with self.assertRaisesRegex(ValueError, completion.GUARD) as failure:
                model._share_qwen2_rope_tables()
            completion.capture_rope_failure(model, failure.exception, capture)
            completion.diagnose(capture, result)
            data = study.read_json(result)
            self.assertEqual(data["layer"], 2)
            self.assertEqual(data["reference"]["device"], "cpu")
            self.assertEqual(data["failing"]["dtype"], "torch.float16")
            self.assertEqual(data["failing"]["shape"], list(rotaries(model)[2].cos_cached.shape))
            self.assertEqual(data["max_ulp_difference"], 1)
            self.assertEqual(data["max_float_difference"], 2**-11)


if __name__ == "__main__":
    unittest.main()
