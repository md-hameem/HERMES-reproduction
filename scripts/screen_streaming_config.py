"""Conditional capacity screen for the frozen FIFO forecast. All sizes in MiB."""
from math import isfinite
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
    return type(x) in (int, float) and isfinite(x)


def screen(cell, schedule, prefix, offsets, *, capacity_mib, margin_mib=None,
           runtime_supported, schedule_complete, headroom_known=False):
    """Caller certifies the runtime and schedule envelope. No reserve is inferred."""
    if (runtime_supported is not True or schedule_complete is not True
            or not finite(capacity_mib) or capacity_mib <= 0
            or cell.model not in MODELS or cell.arm not in ARMS
            or any(type(n) is not int or n <= 0 for n in (prefix, cell.frames, cell.budget))
            or not isinstance(offsets, dict)
            or not all(finite(offsets.get(k)) for k in (*STAGES, "naive"))
            or not isinstance(schedule, (list, tuple)) or not schedule):
        return Result(ABSTAIN)
    previous = 0
    for pair in schedule:
        if not isinstance(pair, (list, tuple)) or len(pair) != 2:
            return Result(ABSTAIN)
        cutoff, tokens = pair
        if not finite(cutoff) or cutoff < previous or type(tokens) is not int or tokens <= 0:
            return Result(ABSTAIN)
        previous = cutoff
    forecast = prediction(cell, schedule, prefix, offsets)
    peak = forecast["predicted_peak_MiB"]
    stage = forecast["predicted_winning_stage"]
    if peak > capacity_mib:
        decision = EXCEEDS
    elif (headroom_known is not True or not finite(margin_mib)
          or margin_mib < 0 or peak + margin_mib >= capacity_mib):
        decision = ABSTAIN
    else:
        decision = SAFE
    return Result(decision, peak, stage)
