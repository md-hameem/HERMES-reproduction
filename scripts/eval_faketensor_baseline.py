"""Deterministic CPU FakeTensor single-forward dry-run baseline.

Evaluates an isolated single-forward pass (batch=1, seq=196*F visual tokens)
under ``torch._subclasses.fake_tensor.FakeTensorMode`` without downloading model
weights, comparing its peak live storage estimate against the locked 16-cell
sweep (Table 6) and 14-cell transition schedule suite (Table 10).
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
from statistics import median
import sys
import time
from unittest.mock import patch
import weakref

try:
    from . import streaming_memory_model as smm
except ImportError:
    import streaming_memory_model as smm

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "results/faketensor_baseline.json"
SCHEDULE_OUTPUT = ROOT / "results/faketensor_schedule_aware.json"
LOCK = ROOT / "paper/numbers_lock.json"
PREPARED = ROOT / "evidence/archives/streaming-memory-32g-2026-12-11/prepared.json"
SWEEP_CELL_KEYS = ("0.5b", "7b")
CONFIGS = (
    ("0.5b", 8, "native"),
    ("0.5b", 8, "all"),
    ("0.5b", 16, "native"),
    ("0.5b", 16, "all"),
    ("7b", 16, "native"),
    ("7b", 16, "all"),
)


def _live_tracker_cls():
    import torch
    from torch.utils._python_dispatch import TorchDispatchMode

    class LiveFakeTracker(TorchDispatchMode):
        def __init__(self, param_bytes: int, fixed_cdatas: set[int]):
            super().__init__()
            self.param_bytes = param_bytes
            self.fixed_cdatas = fixed_cdatas
            self.live_bytes = param_bytes
            self.peak_bytes = param_bytes
            self.live_storages: dict[int, tuple[int, list[weakref.ref]]] = {}

        def _track(self, obj) -> None:
            if isinstance(obj, torch.Tensor):
                st = obj.untyped_storage()
                cdata = st._cdata
                if cdata in self.fixed_cdatas:
                    return
                entry = self.live_storages.get(cdata)
                ref = weakref.ref(obj)
                if entry is None:
                    nbytes = st.nbytes()
                    self.live_storages[cdata] = (nbytes, [ref])
                    self.live_bytes += nbytes
                    if self.live_bytes > self.peak_bytes:
                        self.peak_bytes = self.live_bytes
                else:
                    entry[1].append(ref)
            elif isinstance(obj, (list, tuple)):
                for item in obj:
                    self._track(item)
            elif isinstance(obj, dict):
                for item in obj.values():
                    self._track(item)

        def _sweep(self) -> None:
            dead = []
            for cdata, (nbytes, refs) in self.live_storages.items():
                alive = [ref for ref in refs if ref() is not None]
                if alive:
                    self.live_storages[cdata] = (nbytes, alive)
                else:
                    dead.append(cdata)
            for cdata in dead:
                nbytes, _ = self.live_storages.pop(cdata)
                self.live_bytes -= nbytes

        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            out = func(*args, **(kwargs or {}))
            self._sweep()
            self._track(out)
            return out

    return LiveFakeTracker


def _build_fake_modules(model_key: str):
    import torch
    from transformers import (
        PreTrainedModel,
        Qwen2Config,
        Qwen2ForCausalLM,
        SiglipVisionConfig,
        SiglipVisionModel,
    )
    from unittest.mock import patch

    b = smm.MODELS[model_key]
    v_kw = dict(
        hidden_size=1152,
        intermediate_size=4304,
        num_hidden_layers=26,
        num_attention_heads=16,
        num_channels=3,
        image_size=384,
        patch_size=14,
        attn_implementation="sdpa",
    )
    if "vision_use_head" in SiglipVisionConfig().to_dict():
        v_kw["vision_use_head"] = False
    v_cfg = SiglipVisionConfig(**v_kw)
    l_cfg = Qwen2Config(
        vocab_size=b.vocab,
        hidden_size=b.hidden,
        intermediate_size=b.mlp,
        num_hidden_layers=b.layers,
        num_attention_heads=b.heads,
        num_key_value_heads=b.kv_heads,
        max_position_embeddings=32768,
        tie_word_embeddings=(model_key == "0.5b"),
        attn_implementation="sdpa",
        use_cache=True,
    )
    with patch.object(PreTrainedModel, "initialize_weights", lambda self: None):
        vision = SiglipVisionModel(v_cfg)
        if hasattr(vision, "head"):
            vision.use_head = False
            vision.head = torch.nn.Identity()
        if hasattr(vision, "vision_model") and hasattr(vision.vision_model, "head"):
            vision.vision_model.use_head = False
            vision.vision_model.head = torch.nn.Identity()
        proj = torch.nn.Sequential(
            torch.nn.Linear(1152, b.hidden),
            torch.nn.GELU(),
            torch.nn.Linear(b.hidden, b.hidden),
        )
        llm = Qwen2ForCausalLM(l_cfg)
        llm.tie_weights()
        vision.eval()
        proj.eval()
        llm.eval()
        uniq: dict[int, int] = {}
        for mod in (vision, proj, llm):
            for tensor in list(mod.parameters()) + list(mod.buffers()):
                st = tensor.untyped_storage()
                uniq[st._cdata] = st.nbytes()
    return b, vision, proj, llm, sum(uniq.values()), set(uniq.keys())


def trace_schedule_aware(lock_path: Path = LOCK, prepared_path: Path = PREPARED) -> dict:
    """Replay full schedules across ANCHOR, Table 6 (sweep), and Table 10 (extra) using FakeTensorMode."""
    from math import ceil
    import torch
    from torch._subclasses.fake_tensor import FakeTensorMode
    from transformers import DynamicCache
    from transformers.models.qwen2.modeling_qwen2 import apply_rotary_pos_emb

    from zipfile import ZipFile

    LiveFakeTracker = _live_tracker_cls()
    lock = json.loads(lock_path.read_bytes())
    prep = json.loads(prepared_path.read_bytes())["models"]
    run_zip = ROOT / "evidence/archives/streaming-memory-32g-2026-12-11/run.zip"
    with ZipFile(run_zip) as zf:
        anchor_rows = []
        for ac in smm.ANCHOR:
            w_attr = json.loads(zf.read(f"run/cells/{ac.key}/attribution/worker.json"))
            w_lean = json.loads(zf.read(f"run/cells/{ac.key}/lean/worker.json"))
            anchor_rows.append(dict(
                arm=ac.arm,
                peak_allocated_MiB=w_lean["peak_allocated_MiB"],
                observed_stages_MiB={st: w_attr["stages"][st]["peak_allocated_MiB"] for st in smm.STAGES},
            ))
    sweep_rows = lock["merged"]["sweep"]
    extra_rows = lock["session_a"]["rows"]

    old_dtype = torch.get_default_dtype()
    torch.set_default_dtype(torch.float16)
    cache_memo: dict[tuple, tuple[float, float]] = {}

    def _run_event(ctx, sig: tuple) -> tuple[float, float]:
        if sig in cache_memo:
            return cache_memo[sig]
        model_key, b, vision, proj, llm, pbytes, fixed = ctx
        kind = sig[1]
        t_start = time.perf_counter()

        def make_cache(k_len: int):
            if k_len == 0:
                return DynamicCache(), set(fixed)
            cache = DynamicCache()
            fset = set(fixed)
            for li in range(b.layers):
                kk = torch.empty((1, b.kv_heads, k_len, b.dim), dtype=torch.float16)
                vv = torch.empty((1, b.kv_heads, k_len, b.dim), dtype=torch.float16)
                cache.update(kk, vv, li)
                fset.add(kk.untyped_storage()._cdata)
                fset.add(vv.untyped_storage()._cdata)
            return cache, fset

        if kind == "vision_proj":
            _, _, f, capture = sig
            pixels = torch.empty((f, 3, 384, 384), dtype=torch.float16)
            fset = set(fixed)
            fset.add(pixels.untyped_storage()._cdata)
            with torch.no_grad(), LiveFakeTracker(0, fset) as tr:
                v_out = vision(pixel_values=pixels, output_hidden_states=not capture, return_dict=True)
                v_delta = tr.peak_bytes
            with torch.no_grad(), LiveFakeTracker(0, fset) as tr_p:
                v_out2 = vision(pixel_values=pixels, output_hidden_states=not capture, return_dict=True)
                feats = v_out2.last_hidden_state if capture else v_out2.hidden_states[-1]
                del v_out2
                p_out = proj(feats)
                del feats
                pooled = torch.nn.functional.avg_pool2d(
                    p_out.view(f, 27, 27, b.hidden).permute(0, 3, 1, 2),
                    kernel_size=2,
                    stride=2,
                    ceil_mode=True,
                )
                embeds = pooled.permute(0, 2, 3, 1).reshape(1, 196 * f, b.hidden)
                del p_out, pooled, embeds
                p_delta = tr_p.peak_bytes
            del v_out, pixels
            dt_ms = (time.perf_counter() - t_start) * 1000.0
            res = (v_delta / smm.MIB, p_delta / smm.MIB, dt_ms)
            cache_memo[sig] = res
            return res

        if kind == "lm":
            _, _, physical, q_len, keep_one, extra_live_rows = sig
            kv_bytes = b.kv * physical
            extra_logit_bytes = 2 * extra_live_rows * b.vocab if extra_live_rows else 0
            cache, fset = make_cache(physical)
            emb = torch.empty((1, q_len, b.hidden), dtype=torch.float16)
            pos = torch.arange(physical, physical + q_len, dtype=torch.long).unsqueeze(0)
            fset.add(emb.untyped_storage()._cdata)
            fset.add(pos.untyped_storage()._cdata)
            kw = {"logits_to_keep": 1} if keep_one else {}
            with torch.no_grad(), LiveFakeTracker(pbytes + kv_bytes + extra_logit_bytes, fset) as tr:
                out = llm(inputs_embeds=emb, past_key_values=cache, position_ids=pos, use_cache=True, return_dict=True, **kw)
                peak = tr.peak_bytes
                del out
            del cache, emb, pos
            dt_ms = (time.perf_counter() - t_start) * 1000.0
            res = (peak / smm.MIB, dt_ms)
            cache_memo[sig] = res
            return res

        if kind == "compression":
            _, _, k_len, retained, prefix_len, budget, reset = sig
            kv_bytes = b.kv * k_len
            if k_len <= retained:
                dt_ms = (time.perf_counter() - t_start) * 1000.0
                res = ((pbytes + kv_bytes) / smm.MIB, dt_ms)
                cache_memo[sig] = res
                return res
            cache, fset = make_cache(k_len)
            with torch.no_grad(), LiveFakeTracker(pbytes + kv_bytes, fset) as tr:
                keep_idx = torch.cat((torch.arange(prefix_len), torch.arange(k_len - budget, k_len)))
                new_pos = torch.arange(retained, dtype=torch.long).unsqueeze(0)
                if reset:
                    rot = llm.model.rotary_emb
                    dummy = torch.empty((1, retained, b.dim), dtype=torch.float16)
                    cos_o, sin_o = rot(dummy, keep_idx.unsqueeze(0))
                    cos_n, sin_n = rot(dummy, new_pos)
                    cos_d = cos_n * cos_o + sin_n * sin_o
                    sin_d = sin_n * cos_o - cos_n * sin_o
                for li in range(b.layers):
                    kk = cache.layers[li].keys if hasattr(cache, "layers") else cache.key_cache[li]
                    vv = cache.layers[li].values if hasattr(cache, "layers") else cache.value_cache[li]
                    ks = kk.index_select(2, keep_idx).contiguous()
                    vs = vv.index_select(2, keep_idx).contiguous()
                    if reset:
                        _, ks = apply_rotary_pos_emb(ks, ks, cos_d, sin_d)
                    del ks, vs
                peak = tr.peak_bytes
            del cache
            dt_ms = (time.perf_counter() - t_start) * 1000.0
            res = (peak / smm.MIB, dt_ms)
            cache_memo[sig] = res
            return res

        raise AssertionError(f"Unknown sig: {sig}")

    try:
        with FakeTensorMode():
            contexts = {mk: (mk, *_build_fake_modules(mk)) for mk in SWEEP_CELL_KEYS}

            def eval_cell(cell: smm.Cell, schedule, prefix: int):
                ctx = contexts[cell.model]
                logits_flag, capture_flag, _ = smm.ARMS[cell.arm]
                stage_peaks = dict.fromkeys(smm.STAGES, 0.0)
                physical, logical, cursor = prefix, prefix, 0
                uncached_ms = 0.0
                seen_sigs: dict[tuple, float] = {}
                t_sched_start = time.perf_counter()

                for cutoff, q_tokens in schedule:
                    stop = ceil(cutoff / 2)
                    while cursor < stop:
                        f = min(cell.frames, stop - cursor)
                        q = 196 * f
                        sig_vp = (cell.model, "vision_proj", f, capture_flag)
                        v_delta, p_delta, dt = _run_event(ctx, sig_vp)
                        base_mib = (ctx[5] + ctx[1].kv * physical) / smm.MIB
                        stage_peaks["vision_tower"] = max(stage_peaks["vision_tower"], base_mib + v_delta)
                        stage_peaks["projector_pool"] = max(stage_peaks["projector_pool"], base_mib + p_delta)
                        uncached_ms += dt
                        seen_sigs.setdefault(sig_vp, dt)

                        sig_cp = (cell.model, "lm", physical, q, logits_flag, 0)
                        cp, dt = _run_event(ctx, sig_cp)
                        stage_peaks["chunk_prefill"] = max(stage_peaks["chunk_prefill"], cp)
                        uncached_ms += dt
                        seen_sigs.setdefault(sig_cp, dt)

                        k = physical + q
                        logical += q
                        retained = min(k, prefix + cell.budget)
                        reset = k > retained and logical - 1 > 31744
                        sig_cmp = (cell.model, "compression", k, retained, prefix, cell.budget, reset)
                        comp, dt = _run_event(ctx, sig_cmp)
                        stage_peaks["compression"] = max(stage_peaks["compression"], comp)
                        uncached_ms += dt
                        seen_sigs.setdefault(sig_cmp, dt)

                        logical = retained if reset else logical
                        physical = retained
                        cursor += f

                    sig_qp = (cell.model, "lm", physical, q_tokens, False, 0)
                    qp, dt = _run_event(ctx, sig_qp)
                    stage_peaks["qa_prefill"] = max(stage_peaks["qa_prefill"], qp)
                    uncached_ms += dt
                    seen_sigs.setdefault(sig_qp, dt)
                    sig_d0 = (cell.model, "lm", physical + q_tokens, 1, True, q_tokens)
                    sig_d15 = (cell.model, "lm", physical + q_tokens + 15, 1, True, 1)
                    dp0, dt0 = _run_event(ctx, sig_d0)
                    dp15, dt15 = _run_event(ctx, sig_d15)
                    stage_peaks["qa_decode"] = max(stage_peaks["qa_decode"], dp0, dp15)
                    uncached_ms += dt0 + 15.0 * dt15
                    seen_sigs.setdefault(sig_d0, dt0)
                    seen_sigs.setdefault(sig_d15, dt15)

                cached_ms = (time.perf_counter() - t_sched_start) * 1000.0
                standalone_memo_ms = sum(seen_sigs.values())
                win_stage = max(stage_peaks, key=stage_peaks.get)
                return dict(
                    stages_mib=stage_peaks,
                    raw_peak_mib=stage_peaks[win_stage],
                    raw_stage=win_stage,
                    naive_raw_mib=(ctx[1].weights + ctx[1].kv * (prefix + cell.budget)) / smm.MIB,
                    cached_ms=round(cached_ms, 3),
                    standalone_memo_ms=round(standalone_memo_ms, 1),
                    uncached_ms=round(uncached_ms, 1),
                )

            anchor_evals = []
            for row in anchor_rows:
                cell = smm.Cell(453, "0.5b", 16, 784, row["arm"])
                sp = prep["0.5b"]["453"]
                anchor_evals.append((row, eval_cell(cell, sp["schedule"], sp["prefix"])))

            offsets = {
                st: median(r["observed_stages_MiB"][st] - ev["stages_mib"][st] for r, ev in anchor_evals)
                for st in smm.STAGES
            }
            offsets["naive"] = median(
                r["peak_allocated_MiB"] - (contexts["0.5b"][1].weights + contexts["0.5b"][1].kv * (13 + 784)) / smm.MIB
                for r in anchor_rows
            )

            def score_suite(rows, suite_name: str):
                from collections import Counter

                out_cells = []
                raw_errs, cal_errs = [], []
                raw_hits, cal_hits = 0, 0
                cached_times, memo_times, uncached_times = [], [], []
                obs_stages_list = []
                cal_frozen = lock["merged"]["calibration_offsets_mib"]
                b245_errs, b245_hits, rule_hits = [], 0, 0
                an_raw_errs, an_cal_errs, an_raw_hits, an_cal_hits, an_times = [], [], 0, 0, []
                for row in rows:
                    key = row["cell"]
                    cell = smm.Cell(int(key.split("-")[0]), row["model"], row["frames"],
                                    row.get("kv_budget", row.get("budget")), row["arm"])
                    sp = prep[cell.model][str(cell.sample)]
                    ev = eval_cell(cell, sp["schedule"], sp["prefix"])
                    meas = row.get("allocated_mib", row.get("allocated"))
                    obs_st = row.get("observed_stage")
                    if obs_st is None:
                        obs_stages = row["observed_stages_mib"]
                        obs_st = max(obs_stages, key=obs_stages.get)
                    obs_stages_list.append(obs_st)
                    cal_stages = {st: ev["stages_mib"][st] + offsets[st] for st in smm.STAGES}
                    cal_win = max(cal_stages, key=cal_stages.get)
                    cal_peak = cal_stages[cal_win]

                    r_err = abs(ev["raw_peak_mib"] - meas)
                    c_err = abs(cal_peak - meas)
                    raw_errs.append(r_err)
                    cal_errs.append(c_err)
                    raw_hits += int(ev["raw_stage"] == obs_st)
                    cal_hits += int(cal_win == obs_st)
                    cached_times.append(ev["cached_ms"])
                    memo_times.append(ev["standalone_memo_ms"])
                    uncached_times.append(ev["uncached_ms"])

                    # Analytical timings & comparator metrics (like-for-like)
                    t_an = time.perf_counter()
                    for _ in range(5):
                        an_raw = smm.prediction(cell, sp["schedule"], sp["prefix"], smm.ZERO)
                        an_cal = smm.prediction(cell, sp["schedule"], sp["prefix"], cal_frozen)
                    an_ms = ((time.perf_counter() - t_an) * 1000.0) / 10.0
                    an_times.append(an_ms)
                    an_raw_errs.append(abs(an_raw["predicted_peak_MiB"] - meas))
                    an_cal_errs.append(abs(an_cal["predicted_peak_MiB"] - meas))
                    an_raw_hits += int(an_raw["predicted_winning_stage"] == obs_st)
                    an_cal_hits += int(an_cal["predicted_winning_stage"] == obs_st)

                    sp245 = prep[cell.model]["245"]
                    p245 = smm.prediction(smm.Cell(245, cell.model, cell.frames, cell.budget, cell.arm),
                                          sp245["schedule"], sp245["prefix"], cal_frozen)
                    b245_errs.append(abs(p245["predicted_peak_MiB"] - meas))
                    b245_hits += int(p245["predicted_winning_stage"] == obs_st)
                    rule = ("chunk_prefill" if cell.arm == "native" else "qa_decode" if cell.budget >= 16000
                            else "vision_tower" if cell.model == "0.5b" else "chunk_prefill")
                    rule_hits += int(rule == obs_st)

                    out_cells.append(dict(
                        cell=key,
                        measured_allocated_mib=round(meas, 2),
                        measured_stage=obs_st,
                        raw_peak_mib=round(ev["raw_peak_mib"], 2),
                        raw_stage=ev["raw_stage"],
                        raw_abs_err_mib=round(r_err, 2),
                        cal_peak_mib=round(cal_peak, 2),
                        cal_stage=cal_win,
                        cal_abs_err_mib=round(c_err, 2),
                        cached_ms=ev["cached_ms"],
                        standalone_memo_ms=ev["standalone_memo_ms"],
                        uncached_ms=ev["uncached_ms"],
                    ))
                n = len(out_cells)
                maj_st, maj_hits = Counter(obs_stages_list).most_common(1)[0]
                an_med_ms = median(an_times)
                diag_grp = lock["diagnostics"]["sweep" if suite_name == "sweep" else "extra"]
                baselines = dict(
                    majority_class=dict(stage=maj_st, stage_acc=f"{maj_hits}/{n}"),
                    heuristic_stage_rule=dict(stage_acc=f"{rule_hits}/{n}"),
                    clip_245_lookup=dict(
                        stage_acc=f"{b245_hits}/{n}",
                        median_abs_err_mib=round(median(b245_errs), 2),
                        max_abs_err_mib=round(max(b245_errs), 2),
                    ),
                    best_scalar_adjusted=dict(
                        median_abs_err_mib=round(diag_grp["errors"]["adjusted"][0], 2),
                        max_abs_err_mib=round(diag_grp["errors"]["adjusted"][1], 2),
                    ),
                    faketensor_schedule_aware_raw=dict(
                        stage_acc=f"{raw_hits}/{n}",
                        median_abs_err_mib=round(median(raw_errs), 2),
                        max_abs_err_mib=round(max(raw_errs), 2),
                    ),
                    faketensor_schedule_aware_self_cal=dict(
                        stage_acc=f"{cal_hits}/{n}",
                        median_abs_err_mib=round(median(cal_errs), 2),
                        max_abs_err_mib=round(max(cal_errs), 2),
                    ),
                    analytical_raw=dict(
                        stage_acc=f"{an_raw_hits}/{n}",
                        median_abs_err_mib=round(median(an_raw_errs), 2),
                        max_abs_err_mib=round(max(an_raw_errs), 2),
                    ),
                    analytical_frozen_cal=dict(
                        stage_acc=f"{an_cal_hits}/{n}",
                        median_abs_err_mib=round(median(an_cal_errs), 2),
                        max_abs_err_mib=round(max(an_cal_errs), 2),
                    ),
                )
                med_memo = median(memo_times)
                med_uncached = median(uncached_times)
                return dict(
                    summary=dict(
                        count=n,
                        raw_stage_acc=f"{raw_hits}/{n}",
                        raw_median_abs_err_mib=round(median(raw_errs), 2),
                        raw_max_abs_err_mib=round(max(raw_errs), 2),
                        cal_stage_acc=f"{cal_hits}/{n}",
                        cal_median_abs_err_mib=round(median(cal_errs), 2),
                        cal_max_abs_err_mib=round(max(cal_errs), 2),
                        median_cached_ms=round(median(cached_times), 3),
                        median_standalone_memo_ms=round(med_memo, 1),
                        median_uncached_ms=round(med_uncached, 1),
                        analytical_median_ms=round(an_med_ms, 3),
                        speedup_vs_standalone_memo=round(med_memo / an_med_ms, 0),
                        speedup_vs_uncached=round(med_uncached / an_med_ms, 0),
                    ),
                    baselines=baselines,
                    cells=out_cells,
                )

            sweep_res = score_suite(sweep_rows, "sweep")
            extra_res = score_suite(extra_rows, "extra")
    finally:
        torch.set_default_dtype(old_dtype)

    return dict(
        method="FakeTensorMode schedule-aware replay (submodules + DynamicCache KV + step-by-step schedule)",
        calibration_protocol="Self-calibrated 7 per-stage median residuals fit from FakeTensorMode replay on the 5 clip-453 anchor arms",
        versions=dict(torch=torch.__version__, transformers=__import__("transformers").__version__),
        unique_fake_events=len(cache_memo),
        offsets_mib={k: round(v, 4) for k, v in offsets.items()},
        sweep=sweep_res,
        extra=extra_res,
    )


def trace_single_forward(model_key: str, frames: int, arm: str) -> dict:
    import torch
    from torch._subclasses.fake_tensor import FakeTensorMode
    from transformers import (
        PreTrainedModel,
        Qwen2Config,
        Qwen2ForCausalLM,
        SiglipVisionConfig,
        SiglipVisionModel,
    )

    LiveFakeTracker = _live_tracker_cls()
    b = smm.MODELS[model_key]
    logits, capture, _ = smm.ARMS[arm]
    q_len = 196 * frames
    v_kw = dict(
        hidden_size=1152,
        intermediate_size=4304,
        num_hidden_layers=26,
        num_attention_heads=16,
        num_channels=3,
        image_size=384,
        patch_size=14,
        attn_implementation="sdpa",
    )
    if "vision_use_head" in SiglipVisionConfig().to_dict():
        v_kw["vision_use_head"] = False
    v_cfg = SiglipVisionConfig(**v_kw)
    l_cfg = Qwen2Config(
        vocab_size=b.vocab,
        hidden_size=b.hidden,
        intermediate_size=b.mlp,
        num_hidden_layers=b.layers,
        num_attention_heads=b.heads,
        num_key_value_heads=b.kv_heads,
        max_position_embeddings=32768,
        tie_word_embeddings=(model_key == "0.5b"),
        attn_implementation="sdpa",
        use_cache=True,
    )
    old_dtype = torch.get_default_dtype()
    torch.set_default_dtype(torch.float16)
    try:
        with FakeTensorMode(), patch.object(
            PreTrainedModel, "initialize_weights", lambda self: None
        ):
            vision = SiglipVisionModel(v_cfg)
            if hasattr(vision, "head"):
                vision.use_head = False
                vision.head = torch.nn.Identity()
            if hasattr(vision, "vision_model") and hasattr(vision.vision_model, "head"):
                vision.vision_model.use_head = False
                vision.vision_model.head = torch.nn.Identity()
            proj = torch.nn.Sequential(
                torch.nn.Linear(1152, b.hidden),
                torch.nn.GELU(),
                torch.nn.Linear(b.hidden, b.hidden),
            )
            llm = Qwen2ForCausalLM(l_cfg)
            llm.tie_weights()
            vision.eval()
            proj.eval()
            llm.eval()
            uniq: dict[int, int] = {}
            for mod in (vision, proj, llm):
                for tensor in list(mod.parameters()) + list(mod.buffers()):
                    st = tensor.untyped_storage()
                    uniq[st._cdata] = st.nbytes()
            param_bytes = sum(uniq.values())
            fixed_cdatas = set(uniq.keys())
            pixels = torch.empty((frames, 3, 384, 384), dtype=torch.float16)
            fixed_cdatas.add(pixels.untyped_storage()._cdata)
            with torch.no_grad(), LiveFakeTracker(param_bytes, fixed_cdatas) as tracker:
                v_out = vision(
                    pixel_values=pixels,
                    output_hidden_states=not capture,
                    return_dict=True,
                )
                vision_peak = tracker.peak_bytes
                feats = v_out.last_hidden_state if capture else v_out.hidden_states[-1]
                del v_out
                p_out = proj(feats)
                del feats
                pooled = torch.nn.functional.avg_pool2d(
                    p_out.view(frames, 27, 27, b.hidden).permute(0, 3, 1, 2),
                    kernel_size=2,
                    stride=2,
                    ceil_mode=True,
                )
                embeds = pooled.permute(0, 2, 3, 1).reshape(1, q_len, b.hidden)
                del p_out, pooled
                kw = {"logits_to_keep": 1} if logits else {}
                l_out = llm(inputs_embeds=embeds, use_cache=True, return_dict=True, **kw)
                peak_bytes = tracker.peak_bytes
                del l_out, embeds
    finally:
        torch.set_default_dtype(old_dtype)

    return dict(
        model=model_key,
        frames=frames,
        arm=arm,
        seq_len=q_len,
        param_bytes=param_bytes,
        param_mib=round(param_bytes / smm.MIB, 2),
        locked_weight_bytes=b.weights,
        vision_peak_mib=round(vision_peak / smm.MIB, 2),
        predicted_peak_mib=round(peak_bytes / smm.MIB, 2),
    )


def summarize(rows: list[dict], traces: dict[tuple[str, int, str], dict]) -> tuple[list[dict], dict]:
    evaluated = []
    for row in rows:
        key = (row["model"], row["frames"], row["arm"])
        pred = traces[key]["predicted_peak_mib"]
        measured = row.get("allocated_mib", row.get("allocated"))
        abs_err = round(abs(pred - measured), 2)
        evaluated.append(
            dict(
                cell=row["cell"],
                model=row["model"],
                frames=row["frames"],
                budget=row.get("kv_budget", row.get("budget")),
                arm=row["arm"],
                measured_allocated_mib=round(measured, 2),
                predicted_peak_mib=pred,
                abs_err_mib=abs_err,
                rel_err_pct=round(100.0 * abs_err / measured, 2),
            )
        )
    errs = [item["abs_err_mib"] for item in evaluated]
    rels = [item["rel_err_pct"] for item in evaluated]
    return evaluated, dict(
        count=len(evaluated),
        median_abs_err_mib=round(median(errs), 2),
        max_abs_err_mib=round(max(errs), 2),
        max_rel_err_pct=round(max(rels), 2),
    )


def compute_baseline(lock_path: Path = LOCK) -> dict:
    import torch
    import transformers

    lock = json.loads(lock_path.read_bytes())
    t0 = time.perf_counter()
    configs = []
    traces = {}
    for mk, f, arm in CONFIGS:
        rec = trace_single_forward(mk, f, arm)
        configs.append(rec)
        traces[(mk, f, arm)] = rec
    elapsed = round(time.perf_counter() - t0, 3)

    sweep_cells, sweep_summary = summarize(lock["merged"]["sweep"], traces)
    extra_cells, extra_summary = summarize(lock["session_a"]["rows"], traces)
    return dict(
        method="torch.device/FakeTensorMode isolated single-forward (batch=1, seq=196*F, fp16, sdpa)",
        versions=dict(torch=torch.__version__, transformers=transformers.__version__),
        elapsed_s=elapsed,
        configs=configs,
        sweep=dict(summary=sweep_summary, cells=sweep_cells),
        extra=dict(summary=extra_summary, cells=extra_cells),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--write", action="store_true", help=f"Write {OUTPUT.relative_to(ROOT)}")
    group.add_argument("--check", action="store_true", help=f"Verify {OUTPUT.relative_to(ROOT)} matches fresh FakeTensor tracing")
    group.add_argument("--schedule-aware", action="store_true", help=f"Run schedule-aware FakeTensor baseline -> {SCHEDULE_OUTPUT.relative_to(ROOT)}")
    args = parser.parse_args()

    if args.schedule_aware:
        payload = trace_schedule_aware()
        SCHEDULE_OUTPUT.parent.mkdir(parents=True, exist_ok=True)
        SCHEDULE_OUTPUT.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        print(
            f"WROTE {SCHEDULE_OUTPUT.relative_to(ROOT)} | events={payload['unique_fake_events']} | "
            f"sweep raw={payload['sweep']['summary']['raw_stage_acc']} {payload['sweep']['summary']['raw_median_abs_err_mib']:.2f}/{payload['sweep']['summary']['raw_max_abs_err_mib']:.2f} "
            f"cal={payload['sweep']['summary']['cal_stage_acc']} {payload['sweep']['summary']['cal_median_abs_err_mib']:.2f}/{payload['sweep']['summary']['cal_max_abs_err_mib']:.2f} | "
            f"extra raw={payload['extra']['summary']['raw_stage_acc']} {payload['extra']['summary']['raw_median_abs_err_mib']:.2f}/{payload['extra']['summary']['raw_max_abs_err_mib']:.2f} "
            f"cal={payload['extra']['summary']['cal_stage_acc']} {payload['extra']['summary']['cal_median_abs_err_mib']:.2f}/{payload['extra']['summary']['cal_max_abs_err_mib']:.2f}"
        )
        return

    payload = compute_baseline()
    if args.write:
        OUTPUT.parent.mkdir(parents=True, exist_ok=True)
        OUTPUT.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        print(
            f"WROTE {OUTPUT.relative_to(ROOT)} | "
            f"sweep med/max={payload['sweep']['summary']['median_abs_err_mib']:.2f}/{payload['sweep']['summary']['max_abs_err_mib']:.2f} MiB | "
            f"extra med/max={payload['extra']['summary']['median_abs_err_mib']:.2f}/{payload['extra']['summary']['max_abs_err_mib']:.2f} MiB"
        )
    elif args.check:
        stored = json.loads(OUTPUT.read_bytes())
        for key in ("method", "configs", "sweep", "extra"):
            if stored.get(key) != payload[key]:
                raise ValueError(f"FakeTensor baseline mismatch in {key}")
        print(
            f"FAKETENSOR CHECK PASS | "
            f"sweep={stored['sweep']['summary']['median_abs_err_mib']:.2f}/{stored['sweep']['summary']['max_abs_err_mib']:.2f} MiB | "
            f"extra={stored['extra']['summary']['median_abs_err_mib']:.2f}/{stored['extra']['summary']['max_abs_err_mib']:.2f} MiB"
        )
    else:
        print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
