"""CPU-only matched benchmark. The fake branch runs modules, never calls a byte predictor."""

import hashlib
import json
import math
import subprocess
import sys
import traceback
import zipfile
from functools import lru_cache
from pathlib import Path
from statistics import median
from time import perf_counter


def trace(j):
    import torch
    from eval_faketensor_baseline import _live_tracker_cls
    from part3_g1_timing_causality import DATA
    from torch._subclasses.fake_tensor import FakeTensorMode
    from transformers import AutoConfig, Qwen2ForCausalLM, SiglipVisionModel
    from transformers.modeling_utils import no_init_weights

    cfg = AutoConfig.from_pretrained(
        str(DATA / "memory-study/models" / j["model"]), local_files_only=True
    )
    v, t = cfg.vision_config, cfg.text_config
    t._attn_implementation = v._attn_implementation = "sdpa"
    limited = j["arm"] != "native"
    capture = j["arm"] in ("all", "capture")
    share = j["arm"] in ("all", "share_rope")
    peaks = {}
    with torch.inference_mode(), FakeTensorMode(), no_init_weights():
        # Construct FP16 fake parameters directly: Module._apply can fail
        # when FakeTensorMode holds weak references to parameter tensors.
        prev_dtype = torch.get_default_dtype()
        try:
            torch.set_default_dtype(torch.float16)
            lm = Qwen2ForCausalLM(t)
            lm.tie_weights()
            vision = SiglipVisionModel(v)
            project = torch.nn.Sequential(
                torch.nn.Linear(v.hidden_size, t.hidden_size),
                torch.nn.GELU(),
                torch.nn.Linear(t.hidden_size, t.hidden_size),
            )
        finally:
            torch.set_default_dtype(prev_dtype)
        lm.eval()
        vision.eval()
        project.eval()
        if share:
            for layer in lm.model.layers:
                layer.self_attn.rotary_emb = lm.model.layers[0].self_attn.rotary_emb
        for rotary in {layer.self_attn.rotary_emb for layer in lm.model.layers}:
            orig = rotary.forward

            def logical_rope(x, seq_len=None, original=orig, module=rotary):
                return original(
                    x, seq_len=max(seq_len or 0, getattr(module, "required_rows", 0))
                )

            rotary.forward = logical_rope
        fixed = {
            x.untyped_storage()._cdata: x.untyped_storage().nbytes()
            for mod in (lm, vision, project)
            for x in [*mod.parameters(), *mod.buffers()]
        }
        tracker = _live_tracker_cls()(sum(fixed.values()), set(fixed))

        def start():
            tracker._sweep()
            tracker.peak_bytes = tracker.live_bytes

        def stop(name):
            peaks[name] = max(peaks.get(name, 0), tracker.peak_bytes / 2**20)

        def forward(kv, x, pos, start_at, n=0):
            # Position ids remain logical after eviction until compaction.
            for layer in lm.model.layers:
                layer.self_attn.rotary_emb.required_rows = start_at + x.shape[1]
            return lm(
                inputs_embeds=x,
                past_key_values=kv,
                position_ids=pos[None, :],
                use_cache=True,
                num_logits_to_keep=n,
                return_dict=True,
            )

        def chunk(kv, f, logical):
            start()
            pixels = torch.empty(f, 3, v.image_size, v.image_size, dtype=torch.float16)
            features = []

            def hook(mod, inputs, out):
                features.append(out[0])

            handle = vision.vision_model.encoder.layers[
                cfg.vision_feature_layer
            ].register_forward_hook(hook)
            output = vision(pixels, output_hidden_states=not capture)
            handle.remove()
            selected = (
                features.pop()
                if capture
                else output.hidden_states[cfg.vision_feature_layer]
            )
            if capture:
                del output
            stop("vision_tower")
            start()
            flat = project(selected)
            side = math.isqrt(flat.shape[1])
            grid = flat.transpose(1, 2).reshape(f, t.hidden_size, side, side)
            x = (
                torch.nn.functional.avg_pool2d(grid, 2, ceil_mode=True)
                .flatten(2)
                .transpose(1, 2)
                .reshape(1, -1, t.hidden_size)
            )
            del selected, flat, grid
            if not capture:
                del output
            stop("projector_pool")
            start()
            pos = torch.arange(logical, logical + x.shape[1])
            result = forward(kv, x, pos, logical, int(limited))
            stop("chunk_prefill")
            return result.past_key_values, logical + x.shape[1]

        def compact(kv, logical):
            start()
            length = kv[0][0].shape[-2]
            keep = j["prefix"] + j["budget"]
            if length > keep:
                idx = torch.cat(
                    (
                        torch.arange(j["prefix"]),
                        torch.arange(length - j["budget"], length),
                    )
                )
                kv2 = tuple(
                    (k.index_select(2, idx), v0.index_select(2, idx)) for k, v0 in kv
                )
                if logical - 1 > 31744:
                    old = torch.arange(logical - length, logical)[idx]
                    new = torch.arange(keep)
                    for layer, (key, val) in zip(lm.model.layers, kv2):
                        cos, sin = layer.self_attn.rotary_emb(key, seq_len=logical)
                        cd = cos[new] * cos[old] + sin[new] * sin[old]
                        sd = sin[new] * cos[old] - cos[new] * sin[old]
                        a, b = key.chunk(2, dim=-1)
                        key.copy_(key * cd + torch.cat((-b, a), dim=-1) * sd)
                    logical = keep
                kv = kv2
            stop("compression")
            return kv, logical

        def qa(base, q, logical):
            start()
            ids = torch.empty((1, q), dtype=torch.long)
            prompt = forward(
                base,
                lm.get_input_embeddings()(ids),
                torch.arange(logical, logical + q),
                logical,
            )
            stop("qa_prefill")
            past, logits = prompt.past_key_values, prompt.logits
            del prompt
            for i in range(16):
                start()
                token = logits[:, -1:].argmax(-1)
                step = forward(
                    past,
                    lm.get_input_embeddings()(token),
                    torch.arange(logical + q + i, logical + q + i + 1),
                    logical + q + i,
                )
                past, logits = step.past_key_values, step.logits
                del step
                stop("qa_decode")

        with tracker:
            logical = j["prefix"]
            kv = tuple(
                tuple(
                    torch.empty(
                        1,
                        t.num_key_value_heads,
                        logical,
                        t.hidden_size // t.num_attention_heads,
                        dtype=torch.float16,
                    )
                    for _ in range(2)
                )
                for _ in lm.model.layers
            )
            cursor = 0
            for end, q in j["schedule"]:
                while cursor < math.ceil(end / 2):
                    f = min(j["frames"], math.ceil(end / 2) - cursor)
                    kv, logical = chunk(kv, f, logical)
                    kv, logical = compact(kv, logical)
                    cursor += f
                qa(kv, q, logical)
    return peaks


def evaluate(method, j):
    if method == "fake":
        return trace(j)
    import streaming_memory_model as sm

    cell = sm.Cell(*(j[k] for k in ("sample", "model", "frames", "budget", "arm")))
    return {
        k: v / 2**20
        for k, v in sm.stage_bytes(cell, j["schedule"], j["prefix"]).items()
    }


def benchmark(rows, folder):
    import path_c_common as pc
    import torch
    from part3_g1_timing_causality import encode

    results = {
        "cpu": next(
            l
            for l in Path("/proc/cpuinfo").read_text().splitlines()
            if "model name" in l
        ),
        "threads": torch.get_num_threads(),
        "dtype": "float16",
        "attention": "sdpa",
        "unsupported": [],
    }
    observed = {}
    with zipfile.ZipFile(pc.RUN_ZIP) as z:
        for r in rows[:5]:
            stages = json.loads(
                z.read(f"run/cells/{r['cell']}/attribution/worker.json")
            )["stages"]
            observed[r["cell"]] = {
                k: x["peak_allocated_MiB"] for k, x in stages.items()
            }
    reference = pc.read(pc.ROOT / "results/faketensor_schedule_aware.json")
    truth = {
        r["cell"]: (r["measured_allocated_mib"], r["measured_stage"])
        for key in ("sweep", "extra")
        for r in reference[key]["cells"]
    }
    c2 = pc.read(pc.ROOT / "paper/paper_tcsvt/path_c_numbers_lock.json")[
        "c2_unseen_generalization"
    ]
    truth.update(
        {r["cell"]: (r["measured_peak_mib"], r["measured_stage"]) for r in c2["rows"]}
    )
    assert len(rows[5:]) == 102 and all(r["cell"] in truth for r in rows[5:])
    for method in ("analytical", "fake"):
        try:
            anchors = [evaluate(method, r) for r in rows[:5]]
            offsets = {
                s: median(
                    observed[r["cell"]][s] - x[s] for r, x in zip(rows[:5], anchors)
                )
                for s in anchors[0]
            }
            data = encode(offsets)
            (folder / (method + "-offsets.json")).write_bytes(data)
            report = results[method] = {
                "offsets": offsets,
                "offset_sha256": hashlib.sha256(data).hexdigest(),
                "cells": [],
            }
            # Fresh interpreter, including imports, with identical first evaluation cell.
            start = perf_counter()
            subprocess.run(
                [sys.executable, __file__, "--cold", method],
                input=encode(rows[5]),
                check=True,
            )
            report["cold_process_s"] = perf_counter() - start

            @lru_cache(None)
            def cached(index, method=method):
                return evaluate(method, rows[index])

            batch = []
            batch_times = []
            batch_start = perf_counter()
            for i in range(5, len(rows)):
                cell_start = perf_counter()
                batch.append(cached(i))
                batch_times.append(perf_counter() - cell_start)
            report["batch_wall_s"] = perf_counter() - batch_start
            report["warm_repeats"] = 3 if method == "analytical" else 1
            for offset_idx, raw in enumerate(batch):
                i = offset_idx + 5
                j = rows[i]
                if method == "analytical":
                    times = []
                    for _ in range(3):
                        start = perf_counter()
                        evaluate(method, j)
                        times.append(perf_counter() - start)
                else:
                    times = [batch_times[offset_idx]]
                start = perf_counter()
                for _ in range(1000):
                    cached(i)
                hot = (perf_counter() - start) / 1000
                peak, stage = truth[j["cell"]]
                cal = {k: v + offsets[k] for k, v in raw.items()}
                report["cells"].append(
                    {
                        "cell": j["cell"],
                        "raw": raw,
                        "cal": cal,
                        "measured": peak,
                        "stage": stage,
                        "hit": max(cal, key=cal.get) == stage,
                        "abs_error_mib": abs(max(cal.values()) - peak),
                        "warm_s": [min(times), median(times), max(times)],
                        "hot_lookup_s": hot,
                    }
                )
        except Exception:  # noqa: BLE001 - retain unsupported operator tracebacks in the CPU receipt
            results["unsupported"].append(
                {"method": method, "trace": traceback.format_exc()}
            )
    results["status"] = "unsupported" if results["unsupported"] else "ok"
    return results


if __name__ == "__main__":
    if sys.argv[1:2] == ["--cold"]:
        evaluate(sys.argv[2], json.load(sys.stdin))
    else:
        from part3_g1_timing_causality import main

        main("cpu")
