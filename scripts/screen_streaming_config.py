"""Pre-replay exceedance screen for the frozen FIFO forecast. All sizes in MiB."""
from math import isfinite
from numbers import Integral, Real
from typing import NamedTuple

if __package__:
    from .streaming_memory_model import ARMS, MODELS, STAGES, prediction
else:
    from streaming_memory_model import ARMS, MODELS, STAGES, prediction

ABSTAIN = "BOUNDARY ABSTAIN (target-device allocator verification required)"
EXCEEDS = "PROJECTED EXCEEDS CAPACITY"


class Result(NamedTuple):
    decision: str
    peak_mib: float | None = None
    stage: str | None = None


def finite(x):
    return isinstance(x, Real) and not isinstance(x, bool) and isfinite(float(x))


def positive_int(x):
    return isinstance(x, Integral) and not isinstance(x, bool) and int(x) > 0


def screen(cell, schedule, prefix, offsets, *, capacity_mib,
           runtime_supported, schedule_complete, margin_mib=None, headroom_known=False):
    """Pre-replay stage targeting and conservative capacity-exceedance screen.

    Safe-fit certification is not validated in this study, so estimates at or below
    ``capacity_mib`` always return ``ABSTAIN`` for target-device verification.
    """
    del margin_mib, headroom_known  # safe-fit margin is uncalibrated; kept only for call compatibility
    if (runtime_supported is not True or schedule_complete is not True
            or not finite(capacity_mib) or float(capacity_mib) <= 0
            or cell.model not in MODELS or cell.arm not in ARMS
            or any(not positive_int(n) for n in (prefix, cell.frames, cell.budget))
            or not isinstance(offsets, dict)
            or not all(finite(offsets.get(k)) for k in (*STAGES, "naive"))
            or not isinstance(schedule, (list, tuple)) or not schedule):
        return Result(ABSTAIN)
    previous = 0
    clean_schedule = []
    for pair in schedule:
        if not isinstance(pair, (list, tuple)) or len(pair) != 2:
            return Result(ABSTAIN)
        cutoff, tokens = pair
        if not finite(cutoff) or float(cutoff) < previous or not positive_int(tokens):
            return Result(ABSTAIN)
        previous = float(cutoff)
        clean_schedule.append((int(cutoff) if isinstance(cutoff, Integral) else float(cutoff), int(tokens)))
    clean_offsets = {k: float(offsets[k]) for k in (*STAGES, "naive")}
    forecast = prediction(cell, clean_schedule, int(prefix), clean_offsets)
    peak = forecast["predicted_peak_MiB"]
    stage = forecast["predicted_winning_stage"]
    cap = float(capacity_mib)
    decision = EXCEEDS if peak > cap else ABSTAIN
    return Result(decision, peak, stage)
