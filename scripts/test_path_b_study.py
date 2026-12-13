"""CPU contract tests. Add --notebook to execute both modes in isolated kernels."""
import argparse
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch
from types import SimpleNamespace
from zipfile import ZipFile

import path_b_common as c
import path_b_worker as worker
import run_path_b_study as runner
import validate_path_b_evidence as validator


class PathBTests(unittest.TestCase):
    def test_freeze(self):
        subprocess.run(["git", "diff", "--exit-code", "v1.0-experiments-frozen", "--",
                        "inference", "video_qa", "scripts/streaming_memory_model.py",
                        "scripts/streaming_memory_worker.py", "scripts/run_streaming_memory_*.py",
                        "evidence", ":(glob)**/calibration.json"], check=True, cwd=c.ROOT)
        c.frozen()

    def test_predictions(self):
        plan = c.read(c.MATRIX)
        self.assertEqual(c.matrix(), plan)
        self.assertEqual(len(plan["B1"]), 14)
        self.assertEqual(len(plan["B2b"]), 3)
        self.assertTrue(all(r["lead_mib"] > 10 for r in plan["B1"]))
        self.assertEqual([r["predicted_winning_stage"] for r in plan["B1"][-2:]],
                         ["qa_decode", "chunk_prefill"])
        self.assertEqual([round(r["predicted_peak_MiB"], 2) for r in plan["B2b"]],
                         [18278.83, 24322.69, 25023.38])
        self.assertEqual([len(list(c.jobs(mode))) for mode in c.MODES], [76, 6])

    def test_archived_records(self):
        import json
        completion = c.BASE.parent/"streaming-memory-completion-32g-2026-12-11/completion_run.zip"
        with ZipFile(c.BASE/"run.zip") as parent, ZipFile(completion) as child:
            for row in c.jobs(c.MODES[1]):
                base = f"run/cells/{row['cell']}/{row['mode']}/"
                z = parent if base+"worker.json" in parent.namelist() else child
                validator.validate_answers(json.loads(z.read(base+"worker.json")),
                                           json.loads(z.read(base+"job.json")))

    def test_assets_and_splits(self):
        import fetch_path_b_assets as assets
        files = assets.expected()
        self.assertEqual(sum(k.startswith("media/") for k in files), 8)
        clips = c.study.study_media()
        for sample in c.CLIPS:
            clip = clips[str(sample)]
            self.assertEqual(files["media/"+clip["filename"]],
                             [clip["asset"]["bytes"], clip["asset"]["sha256"]])
        for model in c.m.MODELS:
            cuts = [v[0] for v in c.frozen()[0]["models"][model]["453"]["schedule"]]
            self.assertEqual(cuts, [4, 199, 402, 606, 804])

    def test_order(self):
        queue = list(c.jobs(c.MODES[0]))
        self.assertEqual([j["arm"] for j in queue[28:]], ["native", "all", "all", "native"]*12)
        self.assertEqual([j["sample"] for j in queue[28:]], [453]*48)

    def test_device(self):
        c.check_device(c.MODES[0], "NVIDIA GeForce RTX 4080 SUPER", 32230)
        c.check_device(c.MODES[1], "NVIDIA GeForce RTX 4090", 22500)
        for name, size in (("RTX 4080", 24500), ("RTX 4090", 32000), ("RTX 4090", 16000)):
            with self.assertRaises(ValueError):
                c.check_device(c.MODES[1], name, size)

    def test_token_boundary(self):
        events = []
        times = iter([1., 1.01, 2., 3.])
        clock = worker.TokenClock(lambda: events.append("sync"), lambda: next(times))

        class Model:
            def question_answering(self):
                output_ids = []
                for token in [2, 3]:
                    output_ids.append(token)
                    events.append("forward")
        # Frozen hook executes with module globals. Supply the test event list there.
        model = Model()
        with patch.dict(globals(), events=events):
            worker.frozen.capture_tokens(model, clock)
            model.question_answering()
        metrics = clock.finish(0, .5)
        self.assertEqual(events, ["sync", "forward", "forward", "sync"])
        self.assertEqual(clock.tokens, [2, 3])
        self.assertEqual(metrics, dict(stream_ttft_ms=1000, qa_ttft_ms=500, answer_ms=3000,
                                       decode_s=1, decode_tps=1))
        self.assertIsNone(worker.timing(0, 0, 1, 1, 2, 1)["decode_tps"])

    def test_oom_guard(self):
        class OOM(RuntimeError):
            pass
        cuda = SimpleNamespace(OutOfMemoryError=OOM, max_memory_allocated=lambda: 2**20,
                               max_memory_reserved=lambda: 2**21)
        def fail():
            raise OOM("specific error")
        self.assertEqual(worker.guarded(SimpleNamespace(cuda=cuda), fail),
                         dict(status="OOM", error="specific error", peak_allocated_MiB=1, peak_reserved_MiB=2))
        with self.assertRaises(ValueError):
            worker.guarded(SimpleNamespace(cuda=cuda), lambda: int("bad"))

    def test_guard_retry(self):
        with tempfile.TemporaryDirectory() as td:
            args = options(td)
            job = runner.spec(next(c.jobs(args.mode)), runner.preflight(args), args.root)
            for outcome in ("ok", "guard"):
                folder = Path(td)/outcome
                folder.mkdir()
                c.write(folder/"job.json", job)
                for i, status in enumerate(("guard", outcome), 1):
                    c.write(folder/f"attempt{i}.json", dict(status=status, job_sha=c.fingerprint(job),
                            cell=job["cell"], mode=job["mode"], error=c.GUARD))
                    (folder/f"attempt{i}.log").touch()
                if outcome == "ok":
                    self.assertEqual(runner.execute(folder, job)["status"], "ok")
                else:
                    for _ in range(2):
                        with self.assertRaises(ValueError):
                            runner.execute(folder, job)
                self.assertFalse((folder/"attempt3.json").exists())

    def test_resume_and_corruption(self):
        with tempfile.TemporaryDirectory() as td:
            args = options(td)
            out = runner.output(args)
            execute = runner.execute
            count = 0
            def interrupt(folder, job):
                nonlocal count
                count += 1
                if count == 3:
                    raise InterruptedError
                return execute(folder, job)
            with patch.object(runner, "execute", interrupt), self.assertRaises(InterruptedError):
                runner.run(args)
            receipt = next(out.glob("*/receipt.json"))
            stamp = receipt.stat().st_mtime_ns
            runner.run(args)
            self.assertEqual(stamp, receipt.stat().st_mtime_ns)
            report = validator.validate(args)
            self.assertEqual(report["workers"], 5)
            self.assertEqual(report["memory"][-1]["status"], "OOM")
            (receipt.parent/"attempt1.json").write_text("{}")
            with self.assertRaisesRegex(ValueError, "Corrupt"):
                validator.validate(args)


def options(root):
    return argparse.Namespace(root=Path(root), mode=c.MODES[1], dry_run=True, check=False)


def notebooks():
    import nbformat
    if sys.platform == "win32":
        import asyncio
        asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())
    from nbclient import NotebookClient
    source = c.ROOT/"notebooks/autodl/hermes-path-b-v2.ipynb"
    for mode in c.MODES:
        book = nbformat.read(source, as_version=4)
        cells = [cell for cell in book.cells if cell.cell_type == "code"]
        assert all(not cell.outputs and cell.execution_count is None for cell in cells)
        cells[0].source = cells[0].source.replace('RUN_MODE = "32g_b1_b2a"', f'RUN_MODE = "{mode}"')
        with tempfile.TemporaryDirectory() as td:
            env = dict(os.environ, CUDA_VISIBLE_DEVICES="", PATH_B_CPU_MOCK="1",
                       PATH_B_TEST_ROOT=td, PATH_B_TEST_REPO=str(c.ROOT), PYTHONDONTWRITEBYTECODE="1")
            NotebookClient(book, kernel_name="python3", timeout=240).execute(cwd=td, env=env)
            assert all(cell.execution_count and all(o.output_type != "error" for o in cell.outputs)
                       for cell in cells)
            args = options(td)
            args.mode = mode
            out = runner.output(args)
            zip_path, = out.parent.glob("*.zip")
            assert c.read(zip_path.with_suffix(".json"))["sha256"] == c.study.sha(zip_path)
            with ZipFile(zip_path) as z:
                assert z.testzip() is None
                z.extractall(Path(td)/"unpacked")
            with patch.object(runner, "output", return_value=Path(td)/"unpacked"):
                summary = validator.validate(args)
            assert summary == c.read(out/"summary.json")
            print(mode, "PASS", len(cells), "cells", summary["workers"], "workers",
                  [v["status"] for v in summary["memory"]], summary.get("latency", {}).get("exact_pairs"))


if __name__ == "__main__":
    if "--notebook" in sys.argv:
        notebooks()
    else:
        unittest.main()
