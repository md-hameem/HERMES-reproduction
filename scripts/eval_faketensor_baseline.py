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
LOCK = ROOT / "paper/numbers_lock.json"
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
    args = parser.parse_args()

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
