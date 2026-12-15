"""CPU-only checks against archived schedules and prospective predictions."""
import json
from pathlib import Path
import unittest

from screen_streaming_config import ABSTAIN, EXCEEDS, SAFE, Result, screen
from streaming_memory_model import SWEEP

ROOT = Path(__file__).resolve().parents[1]
LOCK = json.loads((ROOT / "paper/numbers_lock.json").read_bytes())
SPECS = json.loads((ROOT / LOCK["sources"]["prepared"]["path"]).read_bytes())["models"]
ROWS = {r["cell"]: r for r in LOCK["merged"]["sweep"]}


def check(cell=SWEEP[0], **options):
    spec = SPECS[cell.model][str(cell.sample)]
    args = dict(schedule=spec["schedule"], prefix=spec["prefix"],
                offsets=LOCK["merged"]["calibration_offsets_mib"],
                capacity_mib=32768, runtime_supported=True, schedule_complete=True)
    return screen(cell, **{**args, **options})


class ScreenTests(unittest.TestCase):
    def test_no_forecast(self):
        for options in [dict(runtime_supported=False), dict(schedule_complete=False),
                        dict(schedule=[]), dict(schedule=[[2, 1], [1, 1]]),
                        dict(capacity_mib=None), dict(capacity_mib=float("nan"))]:
            self.assertEqual(check(**options), Result(ABSTAIN))

    def test_invalid_allowance(self):
        for margin in (None, -1, float("nan"), float("inf"), True):
            self.assertEqual(check(margin_mib=margin, headroom_known=True), check())
        self.assertEqual(check(margin_mib=1).decision, ABSTAIN)

    def test_boundaries(self):
        peak = ROWS[SWEEP[0].key]["predicted_peak_MiB"]
        self.assertEqual(check(capacity_mib=peak-1).decision, EXCEEDS)
        for margin, expected in [(0, SAFE), (1, ABSTAIN), (2, ABSTAIN)]:
            self.assertEqual(check(capacity_mib=peak+1, margin_mib=margin,
                                   headroom_known=True).decision, expected)
        self.assertEqual(check(capacity_mib=peak, margin_mib=0, headroom_known=True).decision, ABSTAIN)

    def test_heldout(self):
        self.assertEqual(len(ROWS), 16)
        self.assertEqual(set(ROWS), {cell.key for cell in SWEEP})
        crossings = set()
        for cell in SWEEP:
            row = ROWS[cell.key]
            peak = row["predicted_peak_MiB"]
            for gib in (16, 24, 32):
                cap = gib * 1024
                result = check(cell, capacity_mib=cap)
                self.assertEqual(result, Result(EXCEEDS if peak > cap else ABSTAIN,
                                                peak, row["predicted_winning_stage"]))
                if row["allocated_mib"] < cap < row["reserved_mib"]:
                    self.assertEqual(result.decision, ABSTAIN)
                    crossings.add((cell.key, gib))
        self.assertEqual(crossings, {("245-7b-f16-kv784-all", 16),
                                     ("245-7b-f16-kv50000-all", 24)})

    def test_numpy_numeric_scalars(self):
        import numpy as np
        peak = ROWS[SWEEP[0].key]["predicted_peak_MiB"]
        offsets = {k: np.float64(v) for k, v in LOCK["merged"]["calibration_offsets_mib"].items()}
        spec = SPECS[SWEEP[0].model][str(SWEEP[0].sample)]
        schedule = [(np.float64(t), np.int64(q)) for t, q in spec["schedule"]]
        res_exceeds = check(capacity_mib=np.float64(peak - 1), offsets=offsets,
                            prefix=np.int64(spec["prefix"]), schedule=schedule)
        self.assertEqual(res_exceeds.decision, EXCEEDS)
        res_safe = check(capacity_mib=np.float64(peak + 10), margin_mib=np.float64(5),
                         headroom_known=True, offsets=offsets,
                         prefix=np.int64(spec["prefix"]), schedule=schedule)
        self.assertEqual(res_safe.decision, SAFE)


if __name__ == "__main__":
    unittest.main()
