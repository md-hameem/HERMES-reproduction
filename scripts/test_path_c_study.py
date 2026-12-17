"""CPU tests and end-to-end --dry-run verification for Path C (C1-C4)."""
from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from zipfile import ZipFile

sys.path.insert(0, str(Path(__file__).resolve().parent))

import path_c_common as c
import path_c_memory_models as pm
import path_c_modern_runtime as mr
import run_path_c_study as runner
import streaming_memory_model as m
import validate_path_c_evidence as validator


class PathCStudyTests(unittest.TestCase):
    def test_matrices_and_job_counts(self):
        c3 = c.jobs("c3")
        c2 = c.jobs("c2")
        c1 = c.jobs("c1")
        c4 = c.jobs("c4")
        c5 = c.jobs("c5")
        self.assertEqual(len(c3), 34)
        self.assertEqual(len(c2), 152)
        self.assertEqual(len(c1), 20)
        self.assertEqual(len(c4), 32)
        self.assertEqual(len(c5), 14)
        self.assertEqual(len(c3) + len(c2) + len(c1) + len(c4), 238)
        self.assertEqual(len(c.unique_media_specs()), 28)
        c2_plan = c.read(c.MATRICES["c2"])
        self.assertEqual(c2_plan["unseen_clip_count"], 24)
        self.assertEqual(c2_plan["untargeted_cell_count"], 72)
        self.assertEqual(c2_plan["controlled_cell_count"], 4)
        self.assertEqual(c2_plan["overlap_parity"], [])
        self.assertEqual(c2_plan["overlap_path_b"], [])
        ctrl_rows = [r for r in c2_plan["cells"] if r.get("cohort") == "controlled_schedule_flip"]
        self.assertEqual(len(ctrl_rows), 4)
        for cr in ctrl_rows:
            if cr["cell"].endswith("-cp"):
                self.assertEqual(cr["cal_stage"], "chunk_prefill")
                self.assertLessEqual(cr["qd_minus_cp_cal_mib"], -40.0)
            else:
                self.assertEqual(cr["cal_stage"], "qa_decode")
                self.assertGreaterEqual(cr["qd_minus_cp_cal_mib"], 40.0)
        c4_plan = c.read(c.MATRICES["c4"])
        for cr in c4_plan["cells"]:
            l1 = cr["lemma1_slope_check"]
            if cr["model"] == "1b" and cr["frames"] == 16:
                self.assertFalse(l1["chunk_slope_ok"])
                self.assertFalse(l1["all_hold"])
            else:
                self.assertTrue(l1["all_hold"])
        c3_plan = c.read(c.MATRICES["c3"])
        self.assertIn("falsifiable_outcome_rule", c3_plan)
        measured_cnt = sum(1 for r in c3_plan["runs"] if r["measured_32g_allocated_mib"] is not None)
        self.assertGreaterEqual(measured_cnt, 12)

    def test_calibration_and_pinned_equations_unchanged(self):
        offsets = c.calibration_offsets()
        parent = c.read(c.PARENT_PREPARED_JSON)
        nl = c.read(c.ROOT / "paper/numbers_lock.json")
        for row in nl["merged"]["sweep"]:
            cell = m.Cell(row["sample"], row["model"], row["frames"], row["kv_budget"], row["arm"])
            spec = parent["models"][row["model"]][str(row["sample"])]
            pred_pinned = m.prediction(cell, spec["schedule"], spec["prefix"], offsets)
            self.assertAlmostEqual(pred_pinned["predicted_peak_MiB"], row["predicted_peak_MiB"], places=6)
            self.assertEqual(pred_pinned["predicted_winning_stage"], row["predicted_winning_stage"])

        c1_plan = c.read(c.MATRICES["c1"])
        row0 = c1_plan["cells"][0]
        cell_c1 = m.Cell(row0["sample"], row0["model"], row0["frames"], row0["budget"], row0["arm"])
        sp0 = parent["models"][row0["model"]][str(row0["sample"])]
        pred_dyn = pm.prediction_dynamic(cell_c1, sp0["schedule"], sp0["prefix"], offsets)
        self.assertAlmostEqual(pred_dyn["predicted_peak_MiB"], row0["dynamic_cal_peak_mib"], places=2)

        c4_plan = c.read(c.MATRICES["c4"])
        iv0 = c4_plan["cells"][0]
        cell_c4 = m.Cell(iv0["sample"], iv0["model"], iv0["frames"], iv0["budget"], iv0["arm"])
        sp_iv = c4_plan["specs"][str(iv0["sample"])]
        pred_iv = pm.internvl_prediction(cell_c4, sp_iv["schedule"], sp_iv["prefix"])
        self.assertAlmostEqual(pred_iv["predicted_peak_MiB"], iv0["raw_peak_mib"], places=2)

    def test_dynamic_cache_and_rotary_delta_math(self):
        import torch
        from transformers import DynamicCache, Qwen2Config
        from transformers.models.qwen2.modeling_qwen2 import Qwen2RotaryEmbedding, apply_rotary_pos_emb

        cfg = Qwen2Config(
            hidden_size=128,
            intermediate_size=256,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            max_position_embeddings=32768,
            rope_theta=1000000.0,
        )
        rotary = Qwen2RotaryEmbedding(config=cfg)
        torch.manual_seed(7)
        q = torch.randn((1, 4, 3, 32), dtype=torch.float32)
        k_raw = torch.randn((1, 2, 3, 32), dtype=torch.float32)
        v_raw = torch.randn((1, 2, 3, 32), dtype=torch.float32)

        old_pos = torch.tensor([[0, 32005, 32010]], dtype=torch.long)
        new_pos = torch.tensor([[0, 1, 2]], dtype=torch.long)
        cos_old, sin_old = rotary(k_raw, old_pos)
        cos_new, sin_new = rotary(k_raw, new_pos)

        _, k_old = apply_rotary_pos_emb(q, k_raw, cos_old, sin_old)
        _, k_direct_new = apply_rotary_pos_emb(q, k_raw, cos_new, sin_new)

        cos_d, sin_d = mr.rotary_delta(cos_old, sin_old, cos_new, sin_new)
        k_rerot = mr.apply_rotary_pos_emb_1d(k_old, cos_d, sin_d)
        self.assertTrue(torch.allclose(k_rerot, k_direct_new, atol=1e-5, rtol=1e-5))

        cache = DynamicCache()
        for layer_idx in range(2):
            cache.update(k_rerot.clone(), v_raw.clone(), layer_idx)
        self.assertEqual(mr.cache_seq_len(cache), 3)
        mr.cache_truncate(cache, 2)
        self.assertEqual(mr.cache_seq_len(cache), 2)
        k0, _ = mr.cache_get_kv(cache, 0)
        self.assertEqual(tuple(k0.shape), (1, 2, 2, 32))

    def test_gpu_provenance_parser(self):
        sample = """==============NVSMI LOG==============
Driver Version                            : 580.105.08
CUDA Version                              : 12.8
GPU 00000000:01:00.0
    Product Name                          : NVIDIA GeForce RTX 4080 SUPER
    Product Architecture                  : Ada Lovelace
    VBIOS Version                         : 95.03.45.00.80
    PCI
        Bus Id                            : 00000000:01:00.0
        Device Id                         : 0x270210DE
        Sub System Id                     : 0x408010DE
    FB Memory Usage
        Total                             : 32760 MiB
"""
        parsed = c.parse_nvidia_smi_q(sample)
        self.assertTrue(parsed["available"])
        self.assertEqual(parsed["vbios_version"], "95.03.45.00.80")
        self.assertEqual(parsed["pci_device_id"], "0x270210DE")
        self.assertEqual(parsed["pci_subsystem_id"], "0x408010DE")
        self.assertEqual(parsed["fb_memory_total"], "32760 MiB")

    def test_notebook_schema(self):
        nb_path = c.ROOT / "notebooks/autodl/hermes-path-c-v3.ipynb"
        self.assertTrue(nb_path.is_file())
        nb = json.loads(nb_path.read_text(encoding="utf-8"))
        self.assertEqual(len(nb["cells"]), 11)
        self.assertEqual(nb["cells"][0]["cell_type"], "markdown")
        for cell in nb["cells"][1:]:
            self.assertEqual(cell["cell_type"], "code")

    def test_smoke_tests_cpu(self):
        sm_mod = subprocess.run(
            [sys.executable, "-B", str(c.ROOT / "scripts/path_c_modern_runtime.py"), "--smoke-test"],
            cwd=c.ROOT,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(sm_mod.returncode, 0, sm_mod.stdout + sm_mod.stderr)
        sm_c3 = subprocess.run(
            [sys.executable, "-B", str(c.ROOT / "scripts/path_c_c3_worker.py"), "--smoke-test", "--dry-run"],
            cwd=c.ROOT,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(sm_c3.returncode, 0, sm_c3.stdout + sm_c3.stderr)
        self.assertTrue(json.loads(sm_c3.stdout)["oom_triggered"])

    def test_end_to_end_dry_run_all_stages(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            proc = subprocess.run(
                [
                    sys.executable,
                    "-B",
                    str(c.ROOT / "scripts/run_path_c_study.py"),
                    "--stage",
                    "all",
                    "--root",
                    str(root),
                    "--dry-run",
                    "--pack",
                ],
                cwd=c.ROOT,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, proc.stdout + "\n" + proc.stderr)

            val = subprocess.run(
                [
                    sys.executable,
                    "-B",
                    str(c.ROOT / "scripts/validate_path_c_evidence.py"),
                    "--stage",
                    "all",
                    "--root",
                    str(root),
                    "--dry-run",
                    "--pack",
                ],
                cwd=c.ROOT,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(val.returncode, 0, val.stdout + "\n" + val.stderr)
            summary = json.loads(val.stdout.splitlines()[-1]) if False else None
            archives_dir = root / "path-c-mock-archives"
            for stage in runner.STAGE_ORDER:
                archive_name = c.ARCHIVES[stage]
                zp = archives_dir / archive_name
                self.assertTrue(zp.is_file(), f"Missing archive {zp}")
                with ZipFile(zp) as zf:
                    names = zf.namelist()
                    self.assertIn(f"{stage}/summary.json", names)
                    self.assertIn(f"{stage}/SHA256SUMS.txt", names)
                    sdata = json.loads(zf.read(f"{stage}/summary.json"))
                    if stage == "c3":
                        self.assertEqual(sdata["total_runs"], 34)
                    elif stage == "c2":
                        self.assertEqual(sdata["cells"], 72)
                        self.assertEqual(sdata["loco_analysis"]["clips_evaluated"], 24)
                        self.assertIn("frozen_transfer_analysis", sdata)
                        fta = sdata["frozen_transfer_analysis"]
                        self.assertEqual(fta["untargeted_cells"], 72)
                        self.assertEqual(fta["controlled_schedule_flip_summary"]["cells"], 4)
                        self.assertIn("saturation_split", fta)
                        self.assertIn("baselines", fta)
                        self.assertIn("majority_class", fta["baselines"])
                        self.assertIn("heuristic_stage_rule", fta["baselines"])
                        self.assertIn("margin_bins_cal", fta)
                    elif stage == "c1":
                        self.assertEqual(sdata["cells"], 10)
                    elif stage == "c4":
                        self.assertEqual(sdata["cells"], 16)

            c5_root = root / "c5_check"
            c5_proc = subprocess.run(
                [sys.executable, "-B", str(c.ROOT / "scripts/run_path_c_study.py"), "--stage", "c5", "--root", str(c5_root), "--dry-run", "--pack"],
                cwd=c.ROOT,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(c5_proc.returncode, 0, c5_proc.stdout + "\n" + c5_proc.stderr)
            c5_zip = c5_root / "path-c-mock-archives" / c.ARCHIVES["c5"]
            self.assertTrue(c5_zip.is_file())
            with ZipFile(c5_zip) as zf:
                s5 = json.loads(zf.read("c5/summary.json"))
                self.assertEqual(s5["cells"], 10)
                self.assertEqual(s5["ok_cells"], 10)


if __name__ == "__main__":
    unittest.main()
