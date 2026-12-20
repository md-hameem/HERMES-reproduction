"""G4. Prospective component interventions, frozen before development inspection."""

import hashlib
import inspect
import re
from math import ceil
from pathlib import Path

import path_c_memory_models as pm
import streaming_memory_model as sm

VARIANTS = (
    "legacy_445",
    "cast_only",
    "cache_only",
    "rotary_only",
    "vision_only",
    "full_4571",
)


def predict(j, offsets):
    iv = j["model"] in pm.INTERNVL_MODELS
    m = (pm.INTERNVL_MODELS if iv else sm.MODELS)[j["model"]]
    cell = sm.Cell(*(j[k] for k in ("sample", "model", "frames", "budget", "arm")))
    frozen = (pm.internvl_stage_bytes if iv else pm.stage_bytes_dynamic)(
        cell, j["schedule"], j["prefix"]
    )
    results = {}

    def evaluate_variant(variant):
        def use(key):
            return variant in (key + "_only", "full_4571")

        dyn, cache, cast = map(use, ("rotary", "cache", "cast"))
        logits, capture, share = sm.ARMS[cell.arm]
        copies = 1 if share else m.layers
        c = logical = j["prefix"]
        cursor = 0
        capacity = 32768
        peaks = dict.fromkeys(sm.STAGES, 0)

        def base():
            return (
                m.weights
                + (0 if iv else 8 * 729)
                + (
                    2 * m.dim
                    if dyn
                    else 2 * m.layers * m.dim + 4 * m.dim * copies * capacity
                )
            )

        def rec(stage, n):
            peaks[stage] = max(peaks[stage], n)

        def pos(n):
            return 8 * m.layers * n

        def fwd(stage, u, q, start, over, n):
            nonlocal capacity
            old = capacity
            capacity = max(capacity, start + q)
            k = u + q
            mask0 = 2 * q * (k + 1) if q > 1 and u else 0
            mask = 16 * q * ceil((k + 1) / 8) if mask0 else 0
            attention = 4 * (q + k) * m.hidden + mask
            work = max(
                attention,
                4 * q * m.hidden + 6 * q * m.mlp + mask,
                (2 if cast else 6) * m.vocab * n,
                mask + (mask0 if mask != mask0 else 0),
            )
            if dyn:
                work = max(18 * q * m.dim, 4 * q * m.dim + work)
            elif capacity > old:
                work = max(work, attention + m.dim * (16 * capacity + 4 * old))
            rec(stage, base() + over + work)

        for t, Q in j["schedule"]:
            while cursor < ceil(t / 2):
                f = min(cell.frames, ceil(t / 2) - cursor)
                cursor += f
                q = f * (256 if iv else 196)
                x = 6 * f * (448 if iv else 384) ** 2
                y = 2 * q * m.hidden
                entry = base() + pos(c) + m.kv * c + x
                if iv:
                    a = 2 * f * 1025 * 1024
                    grid = 2 * f * 1024**2
                    rec(
                        "vision_tower",
                        entry
                        + 10 * a
                        + (3 * a + round(18.90 * sm.MIB) if use("vision") else 0),
                    )
                    rec("projector_pool", entry + a + grid + max(grid, 2 * y))
                else:
                    a = 2 * f * 729 * 1152
                    z = 2 * f * 729 * m.hidden
                    rec(
                        "vision_tower",
                        entry + (2 if capture else 27) * a + 4 * f * 729 * 4304,
                    )
                    rec(
                        "projector_pool",
                        entry + (1 if capture else 28) * a + max(2 * z, z + y),
                    )
                k = c + q
                fwd(
                    "chunk_prefill",
                    c,
                    q,
                    logical,
                    pos(c) + x + y + m.kv * (k + (0 if cache else c)),
                    1 if logits else q,
                )
                logical += q
                c = min(k, j["prefix"] + cell.budget)
                comp = base() + m.kv * k + pos(k)
                if k > c:
                    comp += pos(k) + 2 * pos(c) + (0 if cache else m.kv * c)
                    if logical - 1 > 31744:
                        logical = c
                        comp += 2 * c * (m.hidden + 12 * m.dim + 3 * m.kv_heads * m.dim)
                rec("compression", comp)
            fwd(
                "qa_prefill",
                c,
                Q,
                logical,
                pos(c + Q)
                + 8 * Q
                + 2 * Q * m.hidden
                + m.kv * ((1 if cache else 2) * c + Q),
                Q,
            )
            for i in range(16):
                u = c + Q + i
                fwd(
                    "qa_decode",
                    u,
                    1,
                    logical + Q + i,
                    pos(u + 1)
                    + 8
                    + 2 * m.hidden
                    + m.kv * (c + 2 * u + 1 - (2 * c if cache else 0))
                    + (2 if cast else 4) * m.vocab * (1 if i else Q),
                    1,
                )
        if variant == "rotary_only":
            assert peaks == frozen, (peaks, frozen)
        if not iv and variant == "legacy_445":
            assert peaks == sm.stage_bytes(cell, j["schedule"], j["prefix"])
        results[variant] = {}
        for key, delta in [("raw", sm.ZERO), ("cal", sm.ZERO if iv else offsets)]:
            s = {k: v / sm.MIB + delta[k] for k, v in peaks.items()}
            results[variant][key] = {
                "peak": max(s.values()),
                "winner": max(s, key=s.get),
                "stages": s,
            }

    for variant in VARIANTS:
        evaluate_variant(variant)
    return results


def provenance(folder):
    folder = Path(folder)
    config = folder / "config.json"
    candidates = set()
    for path in (config, config.resolve(), folder.resolve()):
        candidates.update(re.findall(r"snapshots[/\\]([0-9a-f]{40})", str(path)))
    meta = folder / ".cache/huggingface/download/config.json.metadata"
    if meta.exists():
        candidates.add(meta.read_text().splitlines()[0])
    for path in folder.glob("*.safetensors"):
        w = folder / ".cache/huggingface/download" / (path.name + ".metadata")
        if w.exists():
            candidates.add(w.read_text().splitlines()[0])
        candidates.update(
            re.findall(r"snapshots[/\\]([0-9a-f]{40})", str(path.resolve()))
        )
    if len(candidates) != 1 or not re.fullmatch("[a-f0-9]{40}", next(iter(candidates))):
        raise ValueError(
            "Need a single resolved offline HF snapshot or local_dir metadata"
        )
    return {
        "revision": candidates.pop(),
        "config_sha256": hashlib.sha256(config.read_bytes()).hexdigest(),
    }


def dev(job):
    import numpy as np
    import torch
    from path_c_modern_runtime import resolve_vlm_parts
    from torch.utils._python_dispatch import TorchDispatchMode
    from torch.utils._pytree import tree_leaves
    from transformers import AutoProcessor, InternVLForConditionalGeneration

    model = (
        InternVLForConditionalGeneration.from_pretrained(
            job["checkpoint"],
            torch_dtype=torch.bfloat16,
            attn_implementation="sdpa",
            local_files_only=True,
        )
        .eval()
        .cuda()
    )
    tower = resolve_vlm_parts(model)[1]
    processor = AutoProcessor.from_pretrained(job["checkpoint"], local_files_only=True)
    frames = np.load(job["frames_path"], mmap_mode="r")[: job["frames"]]
    pixels = (
        processor.image_processor(
            images=list(frames), crop_to_patches=False, return_tensors="pt"
        )
        .pixel_values.cuda()
        .bfloat16()
    )
    events = []
    stack = []
    peak_record = {"bytes": 0}
    # Attribute live blocks at the highest observed operator boundary, retaining
    # addresses only. An allocator address can be reused after release.
    origins = {}

    def log(tag, values):
        nonlocal origins
        unique = {}
        for x in tree_leaves(values):
            if isinstance(x, torch.Tensor) and x.is_cuda:
                st = x.untyped_storage()
                unique[st.data_ptr()] = [st.nbytes(), list(x.shape), str(x.dtype)]
        if tag != "exit":
            for ptr, (size, _, _) in unique.items():
                if ptr not in origins or origins[ptr][0] != size:
                    origins[ptr] = (size, len(events))
        live = torch.cuda.memory_allocated()
        if live > peak_record["bytes"]:
            active = {}
            for segment in torch.cuda.memory._snapshot()["segments"]:
                for block in segment["blocks"]:
                    if block["state"] == "active_allocated":
                        addr = block["address"]
                        active[addr] = [
                            block["size"],
                            block.get("requested_size"),
                            origins.get(addr),
                        ]
            peak_record.update(bytes=live, event=len(events), active=active)
            origins = {p: v for p, v in origins.items() if p in active}
        events.append(
            [tag, stack[-1] if stack else "", torch.cuda.memory_allocated(), unique]
        )

    class Trace(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            out = func(*args, **(kwargs or {}))
            log(str(func), out)
            return out

    for name, mod in tower.named_modules():
        mod.register_forward_pre_hook(lambda m, x, n=name: stack.append(n))

        def leave(m, x, y):
            log("exit", y)
            stack.pop()

        mod.register_forward_hook(leave)
    retain = job["arm"] == "native"
    kwargs = {"pixel_values": pixels, "return_dict": True}
    if "output_hidden_states" in inspect.signature(tower.forward).parameters:
        kwargs["output_hidden_states"] = retain
    log("resident", list(model.parameters()) + list(model.buffers()) + [pixels])
    torch.cuda.reset_peak_memory_stats()
    with torch.inference_mode(), Trace():
        result = tower(**kwargs)
    log("output", result)
    return {
        "status": "ok",
        "requested_hidden_states": retain,
        "hidden_states": getattr(result, "hidden_states", None) is not None,
        "events": events,
        "peak_live_blocks": peak_record,
        "peak": torch.cuda.max_memory_allocated(),
        "expected_a": 2 * len(frames) * 1025 * 1024,
        "expected_intercept_mib": 18.90,
    }


def run(job):
    import path_c_c1_worker as ov
    import path_c_c4_worker as iv
    import path_c_common as pc

    prov = provenance(job["checkpoint"])
    if (
        job["model"] in sm.MODELS
        and prov["revision"] != pc.LLAVA_REVISIONS[job["model"]]
    ):
        raise ValueError("OneVision revision changed")
    if job["mode"] == "dev_trace":
        return dict(dev(job), **prov)
    worker = ov if job["model"] in sm.MODELS else iv
    repo = (pc.LLAVA_REPOS | pc.INTERNVL_REPOS)[job["model"]]
    out = worker.run_real(dict(job, repo=repo, mode="attribution"))
    if out["status"] == "ok":
        winner = max(
            out["stages"], key=lambda s: out["stages"][s]["peak_allocated_MiB"]
        )
        out["scores"] = {
            name: {
                k: {
                    "hit": v["winner"] == winner,
                    "absolute_error_mib": abs(v["peak"] - out["peak_allocated_MiB"]),
                }
                for k, v in pair.items()
            }
            for name, pair in job["components"].items()
        }
    return dict(out, **prov)


if __name__ == "__main__":
    from part3_g1_timing_causality import main

    main("g4")
