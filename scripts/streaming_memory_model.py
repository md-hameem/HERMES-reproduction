"""Frozen byte equations and experiment matrix for the OneVision memory study."""

from dataclasses import dataclass
from math import ceil
from statistics import median

MIB = 2**20
STAGES = ("vision_tower", "projector_pool", "chunk_prefill", "compression",
          "qa_prefill", "qa_decode")
HOLDOUT = (245, 255, 228, 111, 227, 127, 193, 408, 16, 415)
ARMS = {
    "native": (False, False, False),
    "logits16": (True, False, False),
    "capture": (True, True, False),
    "share_rope": (True, False, True),
    "all": (True, True, True),
}


@dataclass(frozen=True)
class Backbone:
    layers: int
    heads: int
    kv_heads: int
    dim: int
    mlp: int
    vocab: int
    weights: int

    @property
    def hidden(self):
        return self.heads * self.dim

    @property
    def kv(self):
        return 4 * self.layers * self.kv_heads * self.dim


MODELS = {
    "0.5b": Backbone(24, 14, 2, 64, 4864, 152000, 1787351104),
    "7b": Backbone(28, 28, 4, 128, 18944, 152128, 16061615168),
}


@dataclass(frozen=True)
class Cell:
    sample: int
    model: str
    frames: int
    budget: int
    arm: str

    @property
    def key(self):
        return f"{self.sample}-{self.model}-f{self.frames}-kv{self.budget}-{self.arm}"

    @property
    def capacity_boundary(self):
        return self.model == "7b" and self.budget == 50000


ANCHOR = tuple(Cell(453, "0.5b", 16, 784, arm) for arm in ARMS)
SWEEP = (
    Cell(245, "0.5b", 8, 784, "native"),
    Cell(245, "0.5b", 8, 784, "all"),
    Cell(245, "0.5b", 16, 784, "native"),
    Cell(245, "0.5b", 16, 784, "all"),
    Cell(245, "0.5b", 16, 4000, "native"),
    Cell(245, "0.5b", 16, 4000, "all"),
    Cell(245, "0.5b", 8, 16000, "all"),
    Cell(245, "0.5b", 16, 50000, "all"),
    *(Cell(245, "7b", 16, budget, arm)
      for budget in (784, 4000, 16000) for arm in ("native", "all")),
    Cell(245, "7b", 16, 50000, "all"),
    Cell(245, "7b", 16, 50000, "native"),
)
PARITY = tuple(Cell(sample, model, 16, 4000, arm)
               for sample in HOLDOUT for model in MODELS for arm in ("native", "all"))


def prompt_text(question):
    choices = "\n".join(f"({letter}) {choice}" for letter, choice in
                        zip("ABCDEFGH", question["choices"]))
    return (f"\nQuestion: {question['question']}\nOptions:\n{choices}\nOnly give the best option."
            "<|im_end|><|im_start|>assistant\nBest option: (")


def stage_bytes(cell, schedule, prefix, *, rope_mode="pinned"):
    """Calculate each stage maximum prospectively, using the fixed 16-step QA cap."""
    if rope_mode not in ("pinned", "dynamic"):
        raise ValueError(f"Unsupported rope_mode: {rope_mode}")
    m = MODELS[cell.model]
    logits, capture, share = ARMS[cell.arm]
    copies = 0 if rope_mode == "dynamic" else (1 if share else m.layers)
    widths = dict.fromkeys(STAGES, 0)
    capacity = 32768
    physical, logical, cursor = prefix, prefix, 0

    def positions(n):
        return 8 * m.layers * n

    def base(rows):
        return m.weights + 4 * m.dim * rows + 2 * m.layers * m.dim + 8 * 729

    def record(stage, value):
        widths[stage] = max(widths[stage], value)

    def forward(stage, c, q, start, overhead, logit_rows):
        nonlocal capacity
        k = c + q
        raw_mask = 2 * q * (k + 1) if q > 1 and c else 0
        mask = 2 * q * ((k + 8) // 8) * 8 if raw_mask else 0
        dyn_rope = 4 * q * m.dim if rope_mode == "dynamic" else 0
        attention = 4 * q * m.hidden + 4 * k * m.hidden + mask
        mlp = 4 * q * m.hidden + 6 * q * m.mlp + mask
        projection = 6 * m.vocab * logit_rows
        old = capacity
        capacity = max(capacity, start + q)
        mask_copy = raw_mask + mask if mask != raw_mask else mask
        record(stage, base(copies * capacity) + overhead + dyn_rope + max(attention, mlp, projection, mask_copy))
        if copies > 0 and capacity > old:
            growth = m.dim * (16 * capacity + 4 * old)
            for updated in range(1, copies + 1):
                rows = updated * capacity + (copies - updated) * old
                record(stage, base(rows) + overhead + attention + growth)

    for cutoff, question_tokens in schedule:
        stop = ceil(cutoff / 2)
        while cursor < stop:
            f = min(cell.frames, stop - cursor)
            q = 196 * f
            x = 2 * f * 3 * 384**2
            a = 2 * f * 729 * 1152
            mlp = 2 * f * 729 * 4304
            y = 2 * q * m.hidden
            z = 2 * f * 729 * m.hidden
            entry = base(copies * capacity) + positions(physical) + m.kv * physical + x
            record("vision_tower", entry + max((0 if capture else 25) * a + 2 * a + 2 * mlp,
                                               (2 if capture else 28) * a))
            record("projector_pool", entry + (1 if capture else 28) * a + max(2 * z, z + y))
            k = physical + q
            forward("chunk_prefill", physical, q, logical,
                    positions(physical) + x + y + m.kv * (physical + k), 1 if logits else q)
            logical += q
            retained = min(k, prefix + cell.budget)
            reset = k > retained and logical - 1 > 31744
            compression = base(copies * capacity) + m.kv * k + positions(k)
            if k > retained:
                compression += m.kv * retained + positions(k) + 2 * positions(retained)
                if reset:
                    compression += 2 * retained * (m.hidden + 12 * m.dim + 3 * m.kv_heads * m.dim)
            record("compression", compression)
            logical = retained if reset else logical
            physical = retained
            cursor += f
        q = question_tokens
        forward("qa_prefill", physical, q, logical,
                positions(physical + q) + 8 * q + 2 * q * m.hidden + m.kv * (2 * physical + q), q)
        for step in range(16):
            c = physical + q + step
            forward("qa_decode", c, 1, logical + q + step,
                    positions(c + 1) + 8 + 2 * m.hidden + m.kv * (physical + 2 * c + 1)
                    + 4 * m.vocab * (q if step == 0 else 1), 1)
    return widths


def prediction(cell, schedule, prefix, offsets, *, rope_mode="pinned"):
    stages = stage_bytes(cell, schedule, prefix, rope_mode=rope_mode)
    stages = {stage: size / MIB + offsets[stage] for stage, size in stages.items()}
    winner = max(stages, key=stages.get)
    m = MODELS[cell.model]
    return dict(predicted_peak_MiB=stages[winner], predicted_winning_stage=winner,
                naive_baseline_MiB=(m.weights + m.kv * (prefix + cell.budget)) / MIB
                + offsets["naive"], stages_MiB=stages)


def fit_offsets(anchor):
    if [row["cell"] for row in anchor] != [cell.key for cell in ANCHOR]:
        raise ValueError("Calibration requires the five registered 0.5B anchor arms in order")
    offsets = {stage: median(row["observed_stages_MiB"][stage] -
                             row["prediction"]["stages_MiB"][stage] for row in anchor)
               for stage in STAGES}
    offsets["naive"] = median(row["peak_allocated_MiB"] -
                              row["prediction"]["naive_baseline_MiB"] for row in anchor)
    return offsets


ZERO = dict.fromkeys((*STAGES, "naive"), 0.0)
