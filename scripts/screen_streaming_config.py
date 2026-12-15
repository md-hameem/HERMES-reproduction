"""Conditional capacity screen for the frozen FIFO forecast. All sizes in MiB."""
from math import isfinite
from numbers import Integral, Real
from typing import NamedTuple

if __package__:
    from .streaming_memory_model import ARMS, MODELS, STAGES, prediction
else:
    from streaming_memory_model import ARMS, MODELS, STAGES, prediction

ABSTAIN = "BOUNDARY ABSTAIN (requires target-device verification)"
EXCEEDS = "PROJECTED EXCEEDS CAPACITY"
SAFE = "PROJECTED SAFE"


class Result(NamedTuple):
    decision: str
    peak_mib: float | None = None
    stage: str | None = None


def finite(x):
    return isinstance(x, Real) and not isinstance(x, bool) and isfinite(float(x))


def positive_int(x):
    return isinstance(x, Integral) and not isinstance(x, bool) and int(x) > 0


def screen(cell, schedule, prefix, offsets, *, capacity_mib, margin_mib=None,
           runtime_supported, schedule_complete, headroom_known=False):
    """Caller certifies the runtime and schedule envelope. No reserve is inferred."""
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
    if peak > cap:
        decision = EXCEEDS
    elif (headroom_known is not True or not finite(margin_mib)
          or float(margin_mib) < 0 or peak + float(margin_mib) >= cap):
        decision = ABSTAIN
    else:
        decision = SAFE
    return Result(decision, peak, stage)
