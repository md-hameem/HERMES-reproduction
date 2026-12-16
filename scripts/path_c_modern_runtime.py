"""Isolated transformers>=4.57 streaming runtime for Path C (C1 dynamic RoPE & C4 InternVL3-hf).

Never imports or mutates the frozen inference/llavaov_hermes.py runtime.
"""
from __future__ import annotations

import hashlib
from contextlib import contextmanager
from math import ceil

MIB = 1 << 20


def rotate_half(x):
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return x.new_zeros(()) if x.numel() == 0 else _cat_neg(x2, x1)


def _cat_neg(x2, x1):
    import torch

    return torch.cat((-x2, x1), dim=-1)


def apply_rotary_pos_emb_1d(x, cos, sin):
    if cos.dim() == 3 and x.dim() == 4:
        cos = cos.unsqueeze(1)
        sin = sin.unsqueeze(1)
    return (x * cos) + (_cat_neg(x[..., x.shape[-1] // 2 :], x[..., : x.shape[-1] // 2]) * sin)


def rotary_delta(cos_old, sin_old, cos_new, sin_new):
    cos_delta = cos_new * cos_old + sin_new * sin_old
    sin_delta = sin_new * cos_old - cos_new * sin_old
    return cos_delta, sin_delta


def cache_num_layers(cache) -> int:
    if cache is None:
        return 0
    if hasattr(cache, "key_cache"):
        return len(cache.key_cache)
    if hasattr(cache, "layers"):
        return len(cache.layers)
    return len(cache)


def cache_seq_len(cache, layer_idx: int = 0) -> int:
    if cache is None:
        return 0
    if hasattr(cache, "get_seq_length"):
        return int(cache.get_seq_length(layer_idx))
    k, _ = cache_get_kv(cache, layer_idx)
    return int(k.shape[-2])


def cache_get_kv(cache, layer_idx: int):
    if hasattr(cache, "key_cache"):
        return cache.key_cache[layer_idx], cache.value_cache[layer_idx]
    if hasattr(cache, "layers"):
        layer = cache.layers[layer_idx]
        return layer.keys, layer.values
    return cache[layer_idx]


def cache_set_kv(cache, layer_idx: int, k, v):
    k = k.contiguous()
    v = v.contiguous()
    if hasattr(cache, "key_cache"):
        cache.key_cache[layer_idx] = k
        cache.value_cache[layer_idx] = v
    elif hasattr(cache, "layers"):
        layer = cache.layers[layer_idx]
        layer.keys = k
        layer.values = v
    else:
        raise TypeError(f"Unsupported mutable cache type: {type(cache)}")


def cache_truncate(cache, keep_len: int):
    if cache is None:
        return
    for i in range(cache_num_layers(cache)):
        k, v = cache_get_kv(cache, i)
        if k.shape[-2] > keep_len:
            cache_set_kv(cache, i, k[:, :, :keep_len, :], v[:, :, :keep_len, :])
    if hasattr(cache, "_seen_tokens"):
        cache._seen_tokens = keep_len


def align_mask_storage(mask):
    if mask is None or not hasattr(mask, "ndim") or mask.ndim != 4 or mask.stride(-2) % 8 == 0:
        return mask
    width = mask.shape[-1]
    backing = mask.new_empty((*mask.shape[:-1], ((width + 7) // 8) * 8))
    view = backing[..., :width]
    view.copy_(mask)
    return view


def patch_qwen2_causal_mask(text_model):
    """Ensure 4D attention masks maintain 8-element stride alignment for efficient SDPA."""
    from functools import wraps
    import transformers.models.qwen2.modeling_qwen2 as qm

    def align_any(mask):
        if isinstance(mask, dict):
            return {k: align_mask_storage(v) for k, v in mask.items()}
        return align_mask_storage(mask)

    if hasattr(text_model, "_update_causal_mask"):
        orig_update = text_model._update_causal_mask

        @wraps(orig_update)
        def aligned_update(*args, **kwargs):
            return align_any(orig_update(*args, **kwargs))

        text_model._update_causal_mask = aligned_update

    if hasattr(qm, "create_causal_mask") and not getattr(qm.create_causal_mask, "_hermes_aligned", False):
        orig_create = qm.create_causal_mask

        @wraps(orig_create)
        def aligned_create(*args, **kwargs):
            return align_any(orig_create(*args, **kwargs))

        aligned_create._hermes_aligned = True
        qm.create_causal_mask = aligned_create


@contextmanager
def use_fused_sdpa(torch):
    from torch.nn.attention import SDPBackend, sdpa_kernel

    with sdpa_kernel([SDPBackend.FLASH_ATTENTION, SDPBackend.EFFICIENT_ATTENTION]):
        yield


def resolve_vlm_parts(model):
    inner = getattr(model, "model", model)
    vision_tower = getattr(model, "vision_tower", None) or inner.vision_tower
    projector = getattr(model, "multi_modal_projector", None) or inner.multi_modal_projector
    lm_container = getattr(model, "language_model", None) or inner.language_model
    if hasattr(lm_container, "lm_head") and hasattr(lm_container, "model"):
        text_model = lm_container.model
        lm_head = lm_container.lm_head
    else:
        text_model = lm_container
        lm_head = model.lm_head
    return inner, vision_tower, projector, text_model, lm_head


class ModernStageRecorder:
    """Matches streaming_memory_worker.StageRecorder without static cos_cached hooks."""

    def __init__(self, torch, attributed: bool):
        self.cuda = torch.cuda
        self.attributed = attributed
        self.rows = {}
        self.location = None
        self.stage = None

    def mark(self):
        self.cuda.synchronize()
        peak = self.cuda.max_memory_allocated() / MIB
        reserved = self.cuda.max_memory_reserved() / MIB
        prev = self.rows.get(self.stage)
        if prev is None or peak > prev["peak_allocated_MiB"]:
            self.rows[self.stage] = dict(
                peak_allocated_MiB=peak,
                peak_reserved_MiB=reserved,
                location=self.location,
            )
        elif reserved > prev["peak_reserved_MiB"]:
            prev["peak_reserved_MiB"] = reserved
        self.cuda.reset_peak_memory_stats()

    def call(self, stage: str, operation, *args, **kwargs):
        if not self.attributed:
            return operation(*args, **kwargs)
        self.cuda.synchronize()
        self.cuda.reset_peak_memory_stats()
        self.stage = stage
        try:
            return operation(*args, **kwargs)
        finally:
            self.mark()
            self.stage = None


class ModernStreamingDriver:
    """Deterministic FIFO eviction + dynamic-RoPE compaction + 6-stage attribution."""

    def __init__(
        self,
        torch,
        model,
        processor,
        *,
        kv_size: int,
        limit_logits: bool,
        system_prompt: str,
        embed_chunk_fn,
    ):
        self.torch = torch
        self.model = model
        self.processor = processor
        self.kv_size = int(kv_size)
        self.limit_logits = bool(limit_logits)
        self.system_prompt = system_prompt
        self.embed_chunk_fn = embed_chunk_fn

        _, _, _, text_model, lm_head = resolve_vlm_parts(model)
        self.text_model = text_model
        self.lm_head = lm_head
        self.embed_tokens = text_model.get_input_embeddings()
        self.rotary_emb = getattr(text_model, "rotary_emb", None)
        if self.rotary_emb is None:
            self.rotary_emb = text_model.layers[0].self_attn.rotary_emb
        self.config = text_model.config
        self.num_layers = int(self.config.num_hidden_layers)
        self.head_dim = int(getattr(self.config, "head_dim", self.config.hidden_size // self.config.num_attention_heads))
        self.max_position_embeddings = int(getattr(self.config, "max_position_embeddings", 32768))
        self.device = next(text_model.parameters()).device
        self.dtype = next(text_model.parameters()).dtype

        self.kv_cache = None
        self.pos_ids_cache = [None] * self.num_layers
        self.prefix_len = 0
        self.recorder = None

    def clear_cache(self):
        self.kv_cache = None
        self.pos_ids_cache = [None] * self.num_layers
        self.prefix_len = 0

    def _next_start_pos(self) -> int:
        if self.pos_ids_cache[0] is None or self.pos_ids_cache[0].numel() == 0:
            return 0
        return int(self.pos_ids_cache[0][-1].item()) + 1

    def encode_init_prompt(self):
        from transformers import DynamicCache

        ids = self.processor.tokenizer(self.system_prompt, add_special_tokens=False).input_ids
        input_ids = self.torch.as_tensor([ids], device=self.device, dtype=self.torch.long)
        inputs_embeds = self.embed_tokens(input_ids)
        q_len = int(inputs_embeds.shape[1])
        position_ids = self.torch.arange(0, q_len, device=self.device, dtype=self.torch.long).unsqueeze(0)
        cache = DynamicCache()
        out = self.text_model(
            inputs_embeds=inputs_embeds,
            past_key_values=cache,
            position_ids=position_ids,
            use_cache=True,
            return_dict=True,
        )
        self.kv_cache = out.past_key_values
        base_pos = position_ids[0].contiguous()
        self.pos_ids_cache = [base_pos.clone() for _ in range(self.num_layers)]
        self.prefix_len = q_len

    def _lm_step(self, stage: str, inputs_embeds, *, limit_logits: bool):
        q_len = int(inputs_embeds.shape[1])
        start_pos = self._next_start_pos()
        position_ids = self.torch.arange(
            start_pos, start_pos + q_len, device=self.device, dtype=self.torch.long
        ).unsqueeze(0)

        def op():
            out = self.text_model(
                inputs_embeds=inputs_embeds,
                past_key_values=self.kv_cache,
                position_ids=position_ids,
                use_cache=True,
                return_dict=True,
            )
            hidden = out.last_hidden_state
            selected = hidden[:, -1:, :] if limit_logits else hidden
            logits = self.lm_head(selected)
            return out.past_key_values, logits

        past_key_values, logits = self.recorder.call(stage, op)
        self.kv_cache = past_key_values
        step_pos = position_ids[0]
        for i in range(self.num_layers):
            self.pos_ids_cache[i] = self.torch.cat((self.pos_ids_cache[i], step_pos), dim=0)
        return logits

    def encode_video_chunk(self, chunk_frames):
        embeds = self.embed_chunk_fn(self.recorder, chunk_frames)
        self._lm_step("chunk_prefill", embeds, limit_logits=self.limit_logits)

    def fifo_compress(self):
        def op():
            curr_len = cache_seq_len(self.kv_cache)
            retained = min(curr_len, self.prefix_len + self.kv_size)
            if curr_len <= retained:
                return
            keep_idx = self.torch.cat(
                (
                    self.torch.arange(self.prefix_len, device=self.device, dtype=self.torch.long),
                    self.torch.arange(curr_len - self.kv_size, curr_len, device=self.device, dtype=self.torch.long),
                )
            )
            compact_threshold = self.max_position_embeddings - 1024
            current_max_pos = int(self.pos_ids_cache[0][-1].item())
            should_compact = current_max_pos > compact_threshold
            new_pos = self.torch.arange(len(keep_idx), device=self.device, dtype=self.torch.long)

            if should_compact:
                old_pos = self.pos_ids_cache[0].index_select(0, keep_idx)
                dummy = self.torch.empty((1, len(keep_idx), self.head_dim), device=self.device, dtype=self.dtype)
                cos_old, sin_old = self.rotary_emb(dummy, old_pos.unsqueeze(0))
                cos_new, sin_new = self.rotary_emb(dummy, new_pos.unsqueeze(0))
                cos_d, sin_d = rotary_delta(cos_old, sin_old, cos_new, sin_new)

            for i in range(self.num_layers):
                k_l, v_l = cache_get_kv(self.kv_cache, i)
                k_k = k_l.index_select(2, keep_idx)
                v_k = v_l.index_select(2, keep_idx)
                if should_compact:
                    k_k = apply_rotary_pos_emb_1d(k_k, cos_d, sin_d)
                cache_set_kv(self.kv_cache, i, k_k, v_k)
                if should_compact:
                    self.pos_ids_cache[i] = new_pos.clone()
                else:
                    self.pos_ids_cache[i] = self.pos_ids_cache[i].index_select(0, keep_idx).contiguous()

            if hasattr(self.kv_cache, "_seen_tokens"):
                self.kv_cache._seen_tokens = retained

        self.recorder.call("compression", op)

    def answer_question(self, prompt_str: str, *, expected_prompt_len: int, max_new_tokens: int = 16):
        tok = self.processor.tokenizer
        eos = tok.eos_token_id
        stop_ids = set(eos if isinstance(eos, (list, tuple)) else ([eos] if eos is not None else []))
        im_end = tok.convert_tokens_to_ids("<|im_end|>")
        if isinstance(im_end, int) and im_end >= 0:
            stop_ids.add(im_end)

        ids = tok(prompt_str, add_special_tokens=False).input_ids
        if len(ids) != expected_prompt_len:
            raise ValueError(f"Tokenizer schedule differs: {len(ids)} vs {expected_prompt_len}")
        past_len = cache_seq_len(self.kv_cache)
        input_ids = self.torch.as_tensor([ids], device=self.device, dtype=self.torch.long)
        inputs_embeds = self.embed_tokens(input_ids)
        logits = self._lm_step("qa_prefill", inputs_embeds, limit_logits=False)

        output_ids = []
        rep_penalty = 1.1
        for _ in range(max_new_tokens):
            last_logits = logits[0, -1, :].clone()
            if output_ids:
                for tid in set(output_ids):
                    if last_logits[tid] < 0:
                        last_logits[tid] *= rep_penalty
                    else:
                        last_logits[tid] /= rep_penalty
            _, top = self.torch.topk(last_logits, 1)
            token = int(top[0].item())
            output_ids.append(token)
            if token in stop_ids:
                break
            step_ids = self.torch.as_tensor([[token]], device=self.device, dtype=self.torch.long)
            step_embeds = self.embed_tokens(step_ids)
            logits = self._lm_step("qa_decode", step_embeds, limit_logits=True)

        text = tok.decode(
            output_ids,
            skip_special_tokens=True,
            spaces_between_special_tokens=False,
            clean_up_tokenization_spaces=True,
        ).strip()
        clipping = text.find(")")
        choice = text[clipping - 1] if clipping > 0 else None

        cache_truncate(self.kv_cache, past_len)
        for i in range(self.num_layers):
            self.pos_ids_cache[i] = self.pos_ids_cache[i][:past_len].contiguous()
        return dict(tokens=output_ids, choice=choice, decoded=text)


def run_modern_replay(torch, driver: ModernStreamingDriver, frames, job: dict, gate_fn):
    import numpy as np

    cap = int(job["frames"])
    if len(frames) < 16:
        raise ValueError("A real full-chunk tensor gate requires 16 staged frames")

    with use_fused_sdpa(torch):
        gate_arr = gate_fn(frames[:16].copy())
        tensor_sha256 = hashlib.sha256(gate_arr).hexdigest()

        # Unmeasured warmup pass mirrors frozen streaming_memory_worker.replay.
        driver.recorder = ModernStageRecorder(torch, attributed=False)
        driver.encode_init_prompt()
        if driver.prefix_len != job["prefix"]:
            raise ValueError(f"Model prompt length differs: {driver.prefix_len} vs {job['prefix']}")
        driver.encode_video_chunk(frames[0:cap].copy())
        driver.fifo_compress()
        driver.answer_question(job["prompts"][0], expected_prompt_len=job["schedule"][0][1], max_new_tokens=16)

        driver.clear_cache()
        attributed = job["mode"] == "attribution"
        driver.recorder = ModernStageRecorder(torch, attributed=attributed)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()

        driver.encode_init_prompt()
        answers, chunks = [], []
        cursor = 0
        for qi, (cutoff, prompt_len) in enumerate(job["schedule"]):
            stop = ceil(cutoff / 2)
            while cursor < stop:
                end = min(cursor + cap, stop)
                driver.recorder.location = [qi, cursor, end]
                driver.encode_video_chunk(frames[cursor:end].copy())
                before_lasts = [int(p[-1].item()) for p in driver.pos_ids_cache]
                before_slots = [int(p.numel()) for p in driver.pos_ids_cache]
                driver.fifo_compress()
                after_slots = [int(p.numel()) for p in driver.pos_ids_cache]
                lasts = [int(p[-1].item()) for p in driver.pos_ids_cache]
                if any(
                    after != min(before, job["prefix"] + job["budget"])
                    for before, after in zip(before_slots, after_slots, strict=True)
                ):
                    raise ValueError("Unexpected FIFO slot count")
                chunks.append([qi, cursor, end, before_slots, after_slots, before_lasts, lasts])
                cursor = end
            driver.recorder.location = [qi, None, None]
            ans = driver.answer_question(job["prompts"][qi], expected_prompt_len=prompt_len, max_new_tokens=16)
            answers.append(dict(question=qi, tokens=ans["tokens"], choice=ans["choice"]))

        torch.cuda.synchronize()
        allocated = torch.cuda.max_memory_allocated() / MIB
        reserved = torch.cuda.max_memory_reserved() / MIB
        stages = driver.recorder.rows if attributed else {}
        if attributed:
            allocated = max(row["peak_allocated_MiB"] for row in stages.values())
            reserved = max(row["peak_reserved_MiB"] for row in stages.values())

    return dict(
        status="ok",
        cell=job["cell"],
        mode=job["mode"],
        answers=answers,
        chunks=chunks,
        tensor_sha256=tensor_sha256,
        peak_allocated_MiB=allocated,
        peak_reserved_MiB=reserved,
        stages=stages,
        dtype=str(driver.dtype),
        rope_mode="dynamic",
        dry=False,
    )


def run_meta_smoke_test() -> dict:
    """Fast CPU-only smoke check verifying DynamicCache, Qwen2RotaryEmbedding, and VLMs in venv_modern."""
    import torch
    import transformers
    from transformers import (
        DynamicCache,
        InternVLForConditionalGeneration,
        LlavaOnevisionForConditionalGeneration,
        Qwen2Config,
    )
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
    q = torch.randn((1, 4, 4, 32), dtype=torch.float32)
    k = torch.randn((1, 2, 4, 32), dtype=torch.float32)
    v = torch.randn((1, 2, 4, 32), dtype=torch.float32)
    old_pos = torch.tensor([[0, 32001, 32002, 32003]], dtype=torch.long)
    new_pos = torch.tensor([[0, 1, 2, 3]], dtype=torch.long)
    cos_o, sin_o = rotary(k, old_pos)
    cos_n, sin_n = rotary(k, new_pos)
    _, k_old = apply_rotary_pos_emb(q, k, cos_o, sin_o)
    _, k_new = apply_rotary_pos_emb(q, k, cos_n, sin_n)
    cos_d, sin_d = rotary_delta(cos_o, sin_o, cos_n, sin_n)
    k_rerot = apply_rotary_pos_emb_1d(k_old, cos_d, sin_d)
    if not torch.allclose(k_rerot, k_new, atol=1e-5, rtol=1e-5):
        raise AssertionError("Qwen2 dynamic rotary delta mismatch in venv_modern")

    cache = DynamicCache()
    for li in range(2):
        cache.update(k_rerot.clone(), v.clone(), li)
    if cache_seq_len(cache) != 4:
        raise AssertionError("DynamicCache seq_len mismatch")
    cache_truncate(cache, 2)
    if cache_seq_len(cache) != 2:
        raise AssertionError("DynamicCache truncate mismatch")

    return dict(
        status="ok",
        torch=str(torch.__version__),
        transformers=str(transformers.__version__),
        llava_cls=LlavaOnevisionForConditionalGeneration.__name__,
        internvl_cls=InternVLForConditionalGeneration.__name__,
        cache_backend="key_cache" if hasattr(cache, "key_cache") else "layers",
    )


if __name__ == "__main__":
    import json
    import sys

    if "--smoke-test" in sys.argv[1:]:
        print(json.dumps(run_meta_smoke_test()), flush=True)

