"""Additive Path C memory equations (dynamic RoPE J=0 & InternVL3-hf).

Kept separate from frozen scripts/streaming_memory_model.py so pinned SHA-256 checks
in Path A, Path B, and lock_paper_numbers.py remain byte-identical.
"""
from __future__ import annotations

from math import ceil

from streaming_memory_model import (
    ARMS,
    MIB,
    MODELS,
    STAGES,
    ZERO,
    Backbone,
    Cell,
    prediction as frozen_pinned_prediction,
)

# transformers==4.57.1 PreTrainedModel.tie_embeddings_and_encoder_decoder checks
# config.get_text_config(decoder=True).tie_word_embeddings (Qwen2Config defaults False),
# and HF safetensors store distinct lm_head.weight & embed_tokens.weight tensors, so both
# remain allocated in VRAM on cuda:0 (exact sum of BF16 safetensors tensor bytes).
INTERNVL_MODELS = {
    "1b": Backbone(24, 14, 2, 64, 4864, 151674, 1876386048),
    "8b": Backbone(28, 28, 4, 128, 18944, 151674, 15888747520),
}
INTERNVL_REPOS = {
    "1b": "OpenGVLab/InternVL3-1B-hf",
    "8b": "OpenGVLab/InternVL3-8B-hf",
}


def lemma1_check(m: Backbone, frames: int, tokens_per_frame: int, max_q_tokens: int) -> dict:
    """Check Proposition 1 / Lemma 1 attention-active decode slope dominance conditions."""
    q = tokens_per_frame * frames
    d = m.hidden
    k = m.kv
    reset_workspace = 2 * (d + 12 * m.dim + 3 * m.kv_heads * m.dim)
    chunk_ceils = (2 * q, 4 * q - 4 * d)
    qa_ceils = (2 * max_q_tokens, 4 * max_q_tokens - 4 * d)
    comp_bound = 24 * m.layers + reset_workspace
    chunk_ok = k > max(chunk_ceils)
    qa_ok = k > max(qa_ceils)
    comp_ok = (k + 4 * d) > comp_bound
    return dict(
        q=q,
        max_q_tokens=max_q_tokens,
        kappa=k,
        two_q=2 * q,
        four_q_minus_4d=4 * q - 4 * d,
        four_Q_minus_4d=4 * max_q_tokens - 4 * d,
        kappa_plus_4d=k + 4 * d,
        comp_bound=comp_bound,
        chunk_slope_ok=chunk_ok,
        qa_slope_ok=qa_ok,
        comp_slope_ok=comp_ok,
        all_hold=chunk_ok and qa_ok and comp_ok,
    )


def _dynamic_forward_bytes(m: Backbone, base: int, c: int, q: int, overhead: int, logit_rows: int) -> int:
    """Peak bytes for one Qwen2ForCausalLM forward under dynamic RoPE (J=0, transformers>=4.57).

    Inside Qwen2RotaryEmbedding.forward, float32 freqs/emb/cos/sin peak at 18*q*d_h bytes
    with overhead live before returning (cos, sin) of 4*q*d_h bytes held across attention/MLP/lm_head.
    """
    k = c + q
    raw_mask = 2 * q * (k + 1) if q > 1 and c else 0
    mask = 2 * q * ((k + 8) // 8) * 8 if raw_mask else 0
    dyn_rope_out = 4 * q * m.dim
    dyn_rope_fwd = 18 * q * m.dim
    attention = 4 * q * m.hidden + 4 * k * m.hidden + mask
    mlp = 4 * q * m.hidden + 6 * q * m.mlp + mask
    projection = 6 * m.vocab * logit_rows
    mask_copy = raw_mask + mask if mask != raw_mask else mask
    return base + overhead + max(dyn_rope_fwd, dyn_rope_out + max(attention, mlp, projection, mask_copy))


def stage_bytes_dynamic(cell: Cell, schedule, prefix: int):
    """LLaVA-OneVision stage peaks under transformers>=4.57 dynamic RoPE (J=0)."""
    m = MODELS[cell.model]
    logits, capture, _ = ARMS[cell.arm]
    widths = dict.fromkeys(STAGES, 0)
    physical, logical, cursor = prefix, prefix, 0

    def positions(n):
        return 8 * m.layers * n

    base = m.weights + 2 * m.dim + 8 * 729

    def record(stage, value):
        widths[stage] = max(widths[stage], value)

    def forward(stage, c, q, overhead, logit_rows):
        record(stage, _dynamic_forward_bytes(m, base, c, q, overhead, logit_rows))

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
            entry = base + positions(physical) + m.kv * physical + x
            record("vision_tower", entry + max((0 if capture else 25) * a + 2 * a + 2 * mlp,
                                               (2 if capture else 28) * a))
            record("projector_pool", entry + (1 if capture else 28) * a + max(2 * z, z + y))
            k = physical + q
            forward("chunk_prefill", physical, q,
                    positions(physical) + x + y + m.kv * (physical + k), 1 if logits else q)
            logical += q
            retained = min(k, prefix + cell.budget)
            reset = k > retained and logical - 1 > 31744
            compression = base + m.kv * k + positions(k)
            if k > retained:
                compression += m.kv * retained + positions(k) + 2 * positions(retained)
                if reset:
                    compression += 2 * retained * (m.hidden + 12 * m.dim + 3 * m.kv_heads * m.dim)
            record("compression", compression)
            logical = retained if reset else logical
            physical = retained
            cursor += f
        q = question_tokens
        forward("qa_prefill", physical, q,
                positions(physical + q) + 8 * q + 2 * q * m.hidden + m.kv * (2 * physical + q), q)
        for step in range(16):
            c = physical + q + step
            forward("qa_decode", c, 1,
                    positions(c + 1) + 8 + 2 * m.hidden + m.kv * (physical + 2 * c + 1)
                    + 4 * m.vocab * (q if step == 0 else 1), 1)
    return widths


def prediction_dynamic(cell: Cell, schedule, prefix: int, offsets=ZERO):
    stages = stage_bytes_dynamic(cell, schedule, prefix)
    stages = {stage: size / MIB + offsets[stage] for stage, size in stages.items()}
    winner = max(stages, key=stages.get)
    m = MODELS[cell.model]
    return dict(predicted_peak_MiB=stages[winner], predicted_winning_stage=winner,
                naive_baseline_MiB=(m.weights + m.kv * (prefix + cell.budget)) / MIB + offsets["naive"],
                stages_MiB=stages)


def internvl_stage_bytes(cell: Cell, schedule, prefix: int):
    """Prospective stage peaks for InternVL3-hf (InternViT-300M 448px->256 tok/frame, Qwen2 dynamic RoPE)."""
    m = INTERNVL_MODELS[cell.model]
    logits, _, _ = ARMS[cell.arm]
    widths = dict.fromkeys(STAGES, 0)
    physical, logical, cursor = prefix, prefix, 0

    def positions(n):
        return 8 * m.layers * n

    base = m.weights + 2 * m.dim

    def record(stage, value):
        widths[stage] = max(widths[stage], value)

    def forward(stage, c, q, overhead, logit_rows):
        record(stage, _dynamic_forward_bytes(m, base, c, q, overhead, logit_rows))

    for cutoff, question_tokens in schedule:
        stop = ceil(cutoff / 2)
        while cursor < stop:
            f = min(cell.frames, stop - cursor)
            q = 256 * f
            x = 2 * f * 3 * 448**2
            a_v = 2 * f * 1025 * 1024
            mlp_v = 2 * f * 1025 * 4096
            a_grid = 2 * f * 1024 * 1024
            y = 2 * q * m.hidden
            entry = base + positions(physical) + m.kv * physical + x
            record("vision_tower", entry + 2 * a_v + 2 * mlp_v)
            record("projector_pool", entry + a_v + a_grid + max(a_grid, 2 * y))
            k = physical + q
            forward("chunk_prefill", physical, q,
                    positions(physical) + x + y + m.kv * (physical + k), 1 if logits else q)
            logical += q
            retained = min(k, prefix + cell.budget)
            reset = k > retained and logical - 1 > 31744
            compression = base + m.kv * k + positions(k)
            if k > retained:
                compression += m.kv * retained + positions(k) + 2 * positions(retained)
                if reset:
                    compression += 2 * retained * (m.hidden + 12 * m.dim + 3 * m.kv_heads * m.dim)
            record("compression", compression)
            logical = retained if reset else logical
            physical = retained
            cursor += f
        q = question_tokens
        forward("qa_prefill", physical, q,
                positions(physical + q) + 8 * q + 2 * q * m.hidden + m.kv * (2 * physical + q), q)
        for step in range(16):
            c = physical + q + step
            forward("qa_decode", c, 1,
                    positions(c + 1) + 8 + 2 * m.hidden + m.kv * (physical + 2 * c + 1)
                    + 4 * m.vocab * (q if step == 0 else 1), 1)
    return widths


def internvl_prediction(cell: Cell, schedule, prefix: int, offsets=ZERO):
    stages = internvl_stage_bytes(cell, schedule, prefix)
    stages = {stage: size / MIB + offsets[stage] for stage, size in stages.items()}
    winner = max(stages, key=stages.get)
    m = INTERNVL_MODELS[cell.model]
    return dict(predicted_peak_MiB=stages[winner], predicted_winning_stage=winner,
                naive_baseline_MiB=(m.weights + m.kv * (prefix + cell.budget)) / MIB + offsets["naive"],
                stages_MiB=stages)
