"""Preregister and run the five final GPU closure modules using staged assets."""

from __future__ import annotations

import argparse
import hashlib
import inspect
import itertools
import json
import math
import os
import re
import statistics
import subprocess
import sys
import tempfile
import time
import zipfile
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

import part3_g4_modern_prospective as g4
import path_c_common as pc
import path_c_memory_models as pm
import streaming_memory_model as sm

ROOT = pc.ROOT
DATA = Path(os.environ.get("PART3_ROOT", "/root/autodl-tmp"))
OUT = ROOT / "evidence/archives/part3_g6_final_gpu_2026_12"
ARCHIVE = "path_d_g6_final_gpu.zip"
ANNOTATIONS = ROOT / "data/streamingbench/streamingbench_realtime.json"
MATRIX = ROOT / "docs/part3_preregistration.json"
MODULES = ("m1", "m2", "m3", "m4", "m5")
COUNTS = dict(zip(MODULES, (1, 34, 12, 8, 4), strict=True))
CLIPS = (84, 370, 177, 306, 245)
MODELS = sm.MODELS | pm.INTERNVL_MODELS
MIB = sm.MIB


def encode(value):
    return (json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()


def sha(data):
    return hashlib.sha256(data).hexdigest()


def source_hash(path):
    return sha(path.read_bytes().replace(b"\r\n", b"\n"))


def atomic_write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    stream = tempfile.NamedTemporaryFile(dir=path.parent, delete=False)
    tmp = Path(stream.name)
    try:
        with stream:
            stream.write(data)
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


def p1_predictor():
    # Same single-expression amendment verified by build_gpu_closure_lock.py.
    source = inspect.getsource(g4.predict)
    old = "attention = 4 * (q + k) * m.hidden + mask"
    new = "attention = (4 * k + 8 * q) * m.hidden + mask + mask0 + (mask // 2 if mask0 else 0)"
    pc.require(source.count(old) == 1, "Frozen G4 predictor changed")
    scope = dict(vars(g4), VARIANTS=("full_4571",))
    exec(compile(source.replace(old, new), "<preregistered Eq. S10>", "exec"), scope)
    return scope["predict"]


def attention_terms(q, k, d):
    mask = 2 * q * (k + 1) if q > 1 and k > q else 0
    aligned = 16 * q * math.ceil((k + 1) / 8) if mask else 0
    return {
        "expanded_kv_bytes": 4 * k * d,
        "hidden_bytes": 8 * q * d,
        "mu0_bytes": mask,
        "mu1_bytes": aligned,
        "mu_bool_bytes": aligned // 2,
    }


def replay_shapes(job):
    """Physical q/k at every prefill, before scheduled FIFO eviction."""
    cursor = 0
    cached = job["prefix"]
    d = MODELS[job["model"]].hidden
    for t, query in job["schedule"]:
        stop = math.ceil(t / 2)
        while cursor < stop:
            end = min(stop, cursor + job["frames"])
            q = (end - cursor) * job["visual_tokens_per_frame"]
            k = cached + q
            yield dict(stage="chunk_prefill", frame_end=end, q=q, k=k, **attention_terms(q, k, d))
            cached = min(k, job["prefix"] + job["budget"])
            cursor = end
        k = cached + query
        yield dict(stage="qa_prefill", frame_end=cursor, q=query, k=k, **attention_terms(query, k, d))


def archived_lengths(parent):
    known = pc.read(ROOT / "paper/paper_tcsvt/audit_closure_lock.json")["c3"]["annotations"]
    lengths = known["tokenized_question_lengths_by_clip"]
    pc.require(sum(map(len, lengths.values())) == 175, "Expected exactly 175 archived prompt lengths")
    pc.require(known["annotation_sha256"] == source_hash(ANNOTATIONS), "StreamingBench annotation hash differs")
    times = {sample_id(row): [question["end_time"] for question in row["conversations"]]
             for row in pc.read(ANNOTATIONS)}
    parent_jobs = [dict(job, sample=sample) for clips in parent.values() for sample, job in clips.items()]
    verified = set()
    for job in itertools.chain(parent_jobs, pc.jobs("c2"), pc.jobs("c3")):
        sample = str(job["sample"])
        if sample in lengths and [t for t, _ in job["schedule"]] == times[sample]:
            pc.require([q for _, q in job["schedule"]] == lengths[sample],
                       f"Frozen source schedules disagree on archived lengths for clip {sample}")
            verified.add(sample)
    pc.require(verified == lengths.keys(), "Archived prompt lengths missing matching source schedules")
    return lengths


def sample_id(annotation):
    return str(int(re.search(r"sample_(\d+)_", annotation["video_path"])[1]))


def build_plan():
    parent = pc.read(pc.PARENT_PREPARED_JSON)["models"]
    prior = pc.read(MATRIX)
    offsets = pc.calibration_offsets()
    pc.require(offsets == prior["offsets"], "G4 and Clip 453 offsets differ")
    p1 = p1_predictor()
    jobs = {module: [] for module in MODULES}

    def replay_job(module, sample, model, frames, budget, *, spec=None, arm="all", **extra):
        iv = model in pm.INTERNVL_MODELS
        if spec is None:
            schedule = [[32, 11], [192, 161], [int(prior["last_annotation_seconds"][str(sample)]), 30]]
            prompts = [" ".join(["yes"] * q) for _, q in schedule]
            spec = dict(prefix=14 if iv else 13, schedule=schedule, prompts=prompts, questions=prompts)
        cell = sm.Cell(sample, model, frames, budget, arm).key
        job = dict(id=f"{module}-{cell}", cell=cell, module=module, sample=sample, model=model,
                   frames=frames, budget=budget, arm=arm, venv="gate0_venv" if module == "m5" else "venv_modern",
                   mode="lean" if module in ("m4", "m5") else "attribution",
                   image_resolution=448 if iv else 384, visual_tokens_per_frame=256 if iv else 196,
                   **{key: spec[key] for key in ("prefix", "schedule", "prompts", "questions")}, **extra)
        if module != "m5":
            job["predictions"] = {"full_4571": g4.predict(job, offsets)["full_4571"],
                                  "p1_s10": p1(job, offsets)["full_4571"]}
            job["prefill_terms"] = list(replay_shapes(job))
        if module in ("m2", "m3"):
            job["reference_mode"] = "lean"
        jobs[module].append(job)
        return job

    jobs["m1"].append(dict(id="m1-streamingbench-2495", module="m1", venv="gate0_venv",
                           repo=pc.LLAVA_REPOS["0.5b"], revision=pc.LLAVA_REVISIONS["0.5b"],
                           annotation_sha256=source_hash(ANNOTATIONS), archived_lengths=archived_lengths(parent)))
    g5 = pc.read(ROOT / "paper/paper_tcsvt/gpu_closure_lock.json")
    prior_modern_clips = {
        *(r["sample"] for stage in ("c1", "c4") for r in pc.jobs(stage)),
        *(r["sample"] for r in prior["jobs"]["g4"]),
        *(int(r["cell"].split("-")[0]) for r in g5["p1"]["snapshots"]),
    }
    pc.require(not prior_modern_clips.intersection(CLIPS[:4]), "Prospective sample overlaps prior modern replay")
    for sample, model, budget in itertools.product(CLIPS[:4], MODELS, (16000, 50000)):
        replay_job("m2", sample, model, 16, budget, kind="replay")
    for model, q, k in (("0.5b", 3136, 19149), ("1b", 4096, 20110)):
        m = MODELS[model]
        terms = attention_terms(q, k, m.hidden)
        full = terms["expanded_kv_bytes"] + terms["hidden_bytes"] + terms["mu1_bytes"]
        workspace = dict(full_4571=full, p1_s10=sum(terms.values()))
        base = m.weights + 2 * m.dim + m.kv * k + 2 * q * m.hidden
        predictions = {}
        for key, attention in workspace.items():
            prefill = max(18 * q * m.dim, 4 * q * m.dim + max(
                attention, 4 * q * m.hidden + 6 * q * m.mlp + terms["mu1_bytes"],
                2 * m.vocab, terms["mu0_bytes"] + terms["mu1_bytes"],
            ))
            raw = (base + prefill) / MIB
            cal = raw + (offsets["chunk_prefill"] if model in sm.MODELS else 0)
            predictions[key] = {mode: dict(peak=value, winner="chunk_prefill", stages={"chunk_prefill": value})
                                for mode, value in (("raw", raw), ("cal", cal))}
        jobs["m2"].append(dict(id=f"m2-shape-{model}", module="m2", kind="shape_trace", model=model,
                               venv="venv_modern", q=q, k=k, arm="all", dtype="bfloat16", sdpa=True,
                               prediction_scope="Synthetic text prefill only, no visual pixels or FIFO bookkeeping",
                               prefill_terms=terms, predictions=predictions))
    for model, frames, budget in itertools.product(("0.5b", "1b"), (4, 8, 16), (4000, 16000)):
        replay_job("m3", 84, model, frames, budget)

    iv_245 = next(j for j in pc.jobs("c4") if j["sample"] == 245 and j["model"] == "8b")
    for model, (budget, cap), allocator in itertools.product(
        ("7b", "8b"), ((784, 16), (50000, 24)), ("default", "expandable_segments:True")
    ):
        spec = parent[model]["245"] if model in sm.MODELS else iv_245
        job = replay_job("m4", 245, model, 16, budget, spec=spec, cap_gib=cap, allocator=allocator)
        job["id"] += f"-cap{cap}-{allocator.split(':')[0]}"
        job["capacity_rule"] = "FLAG_EXCEEDS iff P1 calibrated peak > capacity; C_usable = C_pool minus observed initial unavailable memory"
        job["pool_screen"] = screen(job["predictions"]["p1_s10"]["cal"]["peak"], cap * 1024)
    for model, arm in itertools.product(("0.5b", "7b"), ("native", "all")):
        replay_job("m5", 245, model, 16, 16000, spec=parent[model]["245"], arm=arm)

    pc.require({key: len(rows) for key, rows in jobs.items()} == COUNTS, "Unexpected module counts")
    ids = [job["id"] for rows in jobs.values() for job in rows]
    pc.require(len(ids) == len(set(ids)) == 59, "Unexpected job IDs")
    scripts = [Path(__file__), *(ROOT / "scripts" / name for name in (
        "part3_g1_timing_causality.py", "part3_g4_modern_prospective.py", "path_c_common.py",
        "path_c_c1_worker.py", "path_c_c4_worker.py", "path_c_memory_models.py",
        "path_c_modern_runtime.py", "run_streaming_gate1.py", "streaming_memory_model.py",
        "streaming_memory_worker.py",
    ))]
    return dict(schema="part3_g6_final_gpu_v1", jobs=jobs, counts=COUNTS, clips=CLIPS,
                gpu_predictions="Eq. S6 and frozen Eq. S10 with aligned k+1 masks; zero refitting",
                calibration_offsets_mib={"onevision": offsets, "internvl3": sm.ZERO},
                script_sha256={path.name: source_hash(path) for path in scripts})


def checkpoint(model):
    folder = pc.model_dir(DATA, "c1" if model in sm.MODELS else "c4", model)
    prov = g4.provenance(folder)
    if model in sm.MODELS:
        pc.require(prov["revision"] == pc.LLAVA_REVISIONS[model], "OneVision revision differs")
    return folder, prov


def inventory(job):
    from transformers import AutoTokenizer
    from transformers.utils.hub import cached_file

    # Prefer the same prepared checkpoint used by the replay. Otherwise require
    # an offline cache hit at the exact pinned revision, including both files.
    local = pc.model_dir(DATA, "c1", "0.5b")
    names = ("tokenizer.json", "tokenizer_config.json")
    if all((local / name).is_file() for name in names):
        local, _ = checkpoint("0.5b")
        paths = {name: local / name for name in names}
    else:
        paths = {name: Path(cached_file(job["repo"], name, revision=job["revision"], local_files_only=True))
                 for name in names}
        local = paths["tokenizer.json"].parent
        pc.require(local.name == job["revision"] and all(p.parent == local for p in paths.values()),
                   "Tokenizer files did not resolve to the pinned snapshot")
    tok = AutoTokenizer.from_pretrained(str(local), local_files_only=True, use_fast=True,
                                       tokenizer_file=str(paths["tokenizer.json"]))
    rows = pc.read(ANNOTATIONS)
    by_clip = {}
    for row in rows:
        sample = sample_id(row)
        pc.require(sample not in by_clip, f"Duplicate StreamingBench clip {sample}")
        by_clip[sample] = [len(tok.backend_tokenizer.encode(sm.prompt_text(q)).ids) for q in row["conversations"]]
    known = job["archived_lengths"]
    mismatched = [sample for sample, lengths in known.items() if by_clip.get(sample) != lengths]
    pc.require(not mismatched, f"Archived prompt length mismatch for clips {mismatched}")
    lengths = [n for values in by_clip.values() for n in values]
    pc.require(len(lengths) == 2495, "Expected 2495 prompts")
    p95 = statistics.quantiles(lengths, n=100, method="inclusive")[94]
    artifact = dict(revision=job["revision"], tokenizer_sha256=pc.sha_file(paths["tokenizer.json"]),
                    tokenizer_config_sha256=pc.sha_file(paths["tokenizer_config.json"]),
                    annotation_sha256=job["annotation_sha256"], n=len(lengths), verified_matches=175,
                    min=min(lengths), median=statistics.median(lengths), p95=p95, max=max(lengths),
                    lengths_by_clip=by_clip)
    data = encode(artifact)
    name = "streamingbench_2495_prompt_lengths.json"
    atomic_write(OUT / "m1" / name, data)
    return dict(status="ok", artifact=name, sha256=sha(data), **{k: v for k, v in artifact.items()
                                                               if k != "lengths_by_clip"})


def screen(peak, capacity):
    return {"capacity_mib": capacity, "predicted_peak_mib": peak,
            "verdict": "FLAG_EXCEEDS" if peak > capacity else "NO_FLAG_UNVERIFIED"}


def configure_cap(torch, job):
    expected = None if job["allocator"] == "default" else job["allocator"]
    pc.require(os.environ.get("PYTORCH_CUDA_ALLOC_CONF") == expected and "PYTORCH_ALLOC_CONF" not in os.environ,
               "Allocator environment differs from frozen M4 job")
    torch.cuda.init()
    free, total = torch.cuda.mem_get_info(0)
    device_total = torch.cuda.get_device_properties(0).total_memory
    cap = job["cap_gib"] * 1024
    pc.require(cap * MIB <= device_total, "Emulated cap exceeds total GPU memory")
    fraction = cap * MIB / device_total
    torch.cuda.set_per_process_memory_fraction(fraction, 0)
    overhead = (total - free) / MIB
    peak = job["predictions"]["p1_s10"]["cal"]["peak"]
    return {"allocator": job["allocator"], "fraction_applied": fraction,
            "device_total_mib": device_total / MIB, "init_free_mib": free / MIB,
            "initial_unavailable_mib": overhead, "predicted_peak_MiB": peak, "c_pool": screen(peak, cap),
            "c_usable": screen(peak, round(cap - overhead, 2))}


def video_run(job, frames_path, frames_sha):
    import torch
    from transformers import AutoTokenizer

    module = job["module"]
    folder, prov = checkpoint(job["model"])
    tok = AutoTokenizer.from_pretrained(str(folder), local_files_only=True)
    lengths = [len(tok(prompt, add_special_tokens=False).input_ids) for prompt in job["prompts"]]
    pc.require(lengths == [q for _, q in job["schedule"]], f"Prompt lengths differ: {job['id']}: {lengths}")
    spec = dict(job, checkpoint=str(folder), frames_path=frames_path, eos=[tok.eos_token_id],
                repo=(pc.LLAVA_REPOS | pc.INTERNVL_REPOS)[job["model"]])
    if module == "m5":
        from streaming_memory_worker import replay

        pc.check_runtime_env("c2", strict=True)
        with torch.inference_mode():
            return dict(replay(torch, spec), **prov, frames_sha256=frames_sha)
    if job["model"] in sm.MODELS:
        from path_c_c1_worker import run_real
    else:
        from path_c_c4_worker import run_real

    cap = configure_cap(torch, job) if module == "m4" else {}
    lean = None
    try:
        if module == "m4":
            observed = run_real(spec)
        else:
            # Measure both modes on the same loaded model. The immutable
            # runner performs its usual warmup and reset for each replay.
            import path_c_modern_runtime as runtime

            original = runtime.run_modern_replay

            def measure(torch, driver, frames, spec, gate):
                nonlocal lean
                lean = original(torch, driver, frames, dict(spec, mode=job["reference_mode"]), gate)
                driver.clear_cache()
                torch.cuda.empty_cache()
                return original(torch, driver, frames, spec, gate)

            with patch.object(runtime, "run_modern_replay", measure):
                observed = run_real(spec)
    except torch.OutOfMemoryError as exc:
        observed = dict(status="oom", error=str(exc), peak_allocated_MiB=torch.cuda.max_memory_allocated() / MIB,
                        peak_reserved_MiB=torch.cuda.max_memory_reserved() / MIB, gpu_provenance=pc.gpu_provenance())
    allocated = observed["peak_allocated_MiB"]
    observed.update(cap, **prov, frames_sha256=frames_sha,
                    reserved_to_allocated=observed["peak_reserved_MiB"] / allocated if allocated else None)
    if lean is not None:
        observed["lean_peak_allocated_MiB"] = lean["peak_allocated_MiB"]
        observed["lean_peak_reserved_MiB"] = lean["peak_reserved_MiB"]
        observed["attributed_peak_allocated_MiB"] = allocated
        if observed["status"] == "ok":
            stages = observed["stages"]
            winner = max(stages, key=lambda name: (stages[name]["peak_allocated_MiB"], -sm.STAGES.index(name)))
            observed["winning_stage"] = winner
            observed["scores"] = {
                variant: {mode: dict(hit=p["winner"] == winner,
                                     absolute_error_mib=abs(p["peak"] - lean["peak_allocated_MiB"]))
                          for mode, p in modes.items()}
                for variant, modes in job["predictions"].items()
            }
    return observed


def shape_trace(job):
    import weakref

    import torch
    from torch.utils._pytree import tree_leaves
    from torch.utils._python_dispatch import TorchDispatchMode
    from transformers import (
        DynamicCache,
        InternVLForConditionalGeneration,
        LlavaOnevisionForConditionalGeneration,
    )

    from path_c_modern_runtime import patch_qwen2_causal_mask, resolve_vlm_parts, use_fused_sdpa

    model = job["model"]
    pc.check_runtime_env("c1" if model in sm.MODELS else "c4", strict=True)
    folder, prov = checkpoint(model)
    cls = LlavaOnevisionForConditionalGeneration if model in sm.MODELS else InternVLForConditionalGeneration
    vlm = cls.from_pretrained(str(folder), torch_dtype=torch.bfloat16, low_cpu_mem_usage=True,
                              attn_implementation="sdpa", local_files_only=True).to("cuda:0").eval()
    _, _, _, text, head = resolve_vlm_parts(vlm)
    patch_qwen2_causal_mask(text)
    pc.require(text.config._attn_implementation == "sdpa", "Trace requires SDPA")
    q, k = job["q"], job["k"]
    u = k - q
    geometry = MODELS[model]
    d = geometry.hidden
    dtype = torch.bfloat16

    class TensorTrace(TorchDispatchMode):
        def __init__(self):
            self.stack = []
            self.tensors = {}
            self.step = 0
            self.peak = None
            self.attention = None
            self.peak_op = None
            self.max_allocator_bytes = 0

        def push(self, name):
            def hook(*_args):
                self.stack.append(name)
            return hook

        def pop(self, *_args):
            self.stack.pop()

        def remember(self, value, op):
            for tensor in tree_leaves(value):
                if not isinstance(tensor, torch.Tensor) or not tensor.is_cuda:
                    continue
                key = id(tensor)
                if key in self.tensors and self.tensors[key][0]() is tensor:
                    continue
                storage = tensor.untyped_storage()
                row = dict(shape=list(tensor.shape), stride=list(tensor.stride()), dtype=str(tensor.dtype),
                           nbytes=tensor.numel() * tensor.element_size(), data_ptr=tensor.data_ptr(),
                           storage_ptr=storage.data_ptr(), storage_nbytes=storage.nbytes(),
                           aten_op=op, module_path=self.stack[-1] if self.stack else "<prefill>", step=self.step)
                self.tensors[key] = (weakref.ref(tensor), row)

        def sample(self, op, boundary, *, attention=False):
            allocated = torch.cuda.memory_allocated()
            previous = self.attention if attention else self.peak
            if previous is not None and allocated <= previous["allocated_bytes"]:
                return
            self.tensors = {key: entry for key, entry in self.tensors.items() if entry[0]() is not None}
            rows = [entry[1] for entry in self.tensors.values()]
            record = dict(step=self.step, boundary=boundary, aten_op=op,
                          module_path=self.stack[-1] if self.stack else "<prefill>",
                          allocated_bytes=allocated,
                          tensors=sorted(rows, key=lambda row: (row["storage_ptr"], row["data_ptr"], row["step"])))
            if attention:
                self.attention = record
            else:
                self.peak = record

        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            kwargs = kwargs or {}
            op = str(func)
            self.step += 1
            self.remember((args, kwargs), "<first observed as input>")
            self.sample(op, "before")
            if "scaled_dot_product" in op:
                self.sample(op, "before", attention=True)
            result = func(*args, **kwargs)
            self.remember(result, op)
            allocator_peak = torch.cuda.max_memory_allocated()
            if allocator_peak > self.max_allocator_bytes:
                self.max_allocator_bytes = allocator_peak
                self.peak_op = dict(step=self.step, aten_op=op,
                                    module_path=self.stack[-1] if self.stack else "<prefill>")
            self.sample(op, "after")
            return result

    trace = TensorTrace()
    cache = DynamicCache()
    with torch.inference_mode():
        for index in range(geometry.layers):
            shape = (1, geometry.kv_heads, u, geometry.dim)
            cache.update(torch.zeros(shape, dtype=dtype, device="cuda"),
                         torch.zeros(shape, dtype=dtype, device="cuda"), index)
        embeds = torch.zeros((1, q, d), dtype=dtype, device="cuda")
        positions = torch.arange(u, k, device="cuda")
        trace.remember((embeds, positions), "<prefill setup>")
        for index in range(geometry.layers):
            trace.remember(cache[index], "<resident DynamicCache>")
        with ExitStack() as stack:
            for name, layer in text.named_modules():
                pre = layer.register_forward_pre_hook(trace.push("text" + (f".{name}" if name else "")))
                post = layer.register_forward_hook(trace.pop, always_call=True)
                stack.callback(pre.remove)
                stack.callback(post.remove)
            stack.callback(head.register_forward_pre_hook(trace.push("lm_head")).remove)
            stack.callback(head.register_forward_hook(trace.pop, always_call=True).remove)
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            with use_fused_sdpa(torch), trace:
                output = text(inputs_embeds=embeds, past_key_values=cache, position_ids=positions[None, :],
                              cache_position=positions, use_cache=True, return_dict=True)
                logits = head(output.last_hidden_state[:, -1:, :])
            torch.cuda.synchronize()
            pc.require(cache.get_seq_length() == k and list(logits.shape[:2]) == [1, 1],
                       "Synthetic forward/cache shape differs")

    peak_bytes = torch.cuda.max_memory_allocated()
    exact = trace.peak["allocated_bytes"] == peak_bytes
    counts = trace_tensor_counts(trace.peak, q=q, k=k, geometry=geometry, ov=model in sm.MODELS)
    return dict(status="ok", **prov, q=q, k=k, dtype=str(dtype), gpu_provenance=pc.gpu_provenance(),
                peak_allocated_bytes=peak_bytes, exact_allocator_peak_observed=exact,
                allocator_peak_op=trace.peak_op, peak_boundary=trace.peak, peak_classes=counts,
                attention_boundary=trace.attention,
                attention_classes=trace_tensor_counts(trace.attention, q=q, k=k, geometry=geometry,
                                                      ov=model in sm.MODELS),
                expected_coexistence_verified=exact and counts["all_expected"],
                trace_note="Only live Python-visible tensors at an ATen boundary have shape metadata. "
                           "Allocator-only temporaries cannot be identified by size alone.")


def trace_tensor_counts(boundary, *, q, k, geometry, ov):
    """Count distinct storages, preserving views and their exact byte sizes."""
    d = geometry.hidden
    groups = {key: {} for key in ("raw_mask", "aligned_mask", "aligned_bool", "expanded_kv", "hidden")}
    for row in boundary["tensors"] if boundary else []:
        shape = row["shape"]
        size = row["storage_nbytes"]
        dtype = row["dtype"]
        storage = row["storage_ptr"]
        aligned_widths = {8 * math.ceil(k / 8), 8 * math.ceil((k + 1) / 8)}
        trailing_mask_shape = len(shape) >= 2 and shape[-2] == q and shape[-1] in {k, k + 1, *aligned_widths}
        if trailing_mask_shape and dtype in ("torch.bfloat16", "torch.float16"):
            if size in (2 * q * k, 2 * q * (k + 1)):
                groups["raw_mask"][storage] = row
            if size in {2 * q * width for width in aligned_widths}:
                groups["aligned_mask"][storage] = row
        if trailing_mask_shape and dtype == "torch.bool" and size in {q * width for width in aligned_widths}:
            groups["aligned_bool"][storage] = row
        is_16bit = dtype in ("torch.bfloat16", "torch.float16")
        if is_16bit and size == 2 * k * d and sorted(shape[-3:]) == sorted((geometry.heads, k, geometry.dim)):
            groups["expanded_kv"][storage] = row
        if is_16bit and size == 2 * q * d and math.prod(shape) == q * d and (
            shape[-2:] == [q, d] or sorted(shape[-3:]) == sorted((geometry.heads, q, geometry.dim))
        ):
            groups["hidden"][storage] = row
    distinct_masks = any(a != b for a, b in itertools.product(groups["raw_mask"], groups["aligned_mask"]))
    expected = dict(raw_mask=1, aligned_mask=1, aligned_bool=1, expanded_kv=2, hidden=4 if ov else 5)
    return dict(candidates={key: list(rows.values()) for key, rows in groups.items()}, expected=expected,
                distinct_float_masks=distinct_masks,
                all_expected=distinct_masks and all(len(groups[key]) == n for key, n in expected.items()
                                                     if key not in ("raw_mask", "aligned_mask")))


def receipt_path(job):
    return OUT / job["module"] / (job["id"] + ".json")


def read_receipt(job, protocol_sha):
    path = receipt_path(job)
    data = path.read_bytes()
    pc.require(path.with_suffix(".sha256").read_text().strip() == sha(data), f"Receipt SHA-256 differs: {path}")
    row = json.loads(data)
    pc.require((row["id"], row["module"], row["protocol"], row["job_sha256"]) ==
               (job["id"], job["module"], protocol_sha, sha(encode(job))), f"Receipt mismatch: {path}")
    pc.require(row["result"]["status"] in ("ok", "oom"), f"Unexpected status: {path}")
    if job["module"] in ("m1", "m5") or job.get("kind") == "shape_trace":
        pc.require(row["result"]["status"] == "ok", f"Missing required output: {path}")
    if job["module"] == "m1":
        result = row["result"]
        artifact = OUT / "m1" / "streamingbench_2495_prompt_lengths.json"
        pc.require(result["artifact"] == artifact.name and pc.sha_file(artifact) == result["sha256"],
                   "Tokenizer inventory hash differs")
    return data, row["result"]


def worker(job, protocol_sha, frames_path, frames_sha):
    from part3_g1_timing_causality import environment

    versions = environment("g1" if job["venv"] == "gate0_venv" else "g4")
    start = time.perf_counter()
    if job["module"] == "m1":
        result = inventory(job)
    elif job.get("kind") == "shape_trace":
        result = shape_trace(job)
    else:
        pc.require(frames_path and frames_sha and Path(frames_path).is_file(), "Missing staged frames")
        result = video_run(job, frames_path, frames_sha)
    payload = dict(id=job["id"], module=job["module"], protocol=protocol_sha, job_sha256=sha(encode(job)),
                   versions=versions, elapsed_s=time.perf_counter() - start, result=result)
    path = receipt_path(job)
    data = encode(payload)
    atomic_write(path.with_suffix(".sha256"), (sha(data) + "\n").encode())
    atomic_write(path, data)


def parity(plan, protocol_sha):
    results = {}
    for model in sm.MODELS:
        native, all_arm = [read_receipt(j, protocol_sha)[1] for j in plan["jobs"]["m5"] if j["model"] == model]
        pc.require(native["frames_sha256"] == all_arm["frames_sha256"], "M5 frame identity differs")
        pairs = list(zip(native["answers"], all_arm["answers"], strict=True))
        pc.require(len(pairs) > 0, "Missing M5 answers")
        rows = []
        for left, right in pairs:
            pc.require(left["question"] == right["question"], "M5 question identity differs")
            rows.append(dict(question=left["question"], token_parity=left["tokens"] == right["tokens"],
                             choice_parity=left["choice"] == right["choice"]))
        results[model] = dict(questions=rows, exact_parity=all(r["token_parity"] and r["choice_parity"] for r in rows))
    return dict(protocol=protocol_sha, models=results, exact_parity=all(r["exact_parity"] for r in results.values()))


def stage_media(sample, cutoff, target):
    from run_streaming_gate1 import stage_clip

    pc.require(sample in CLIPS, f"Unexpected clip {sample}")
    media = DATA / "memory-study/media" / f"sample_{sample}_real.mp4"
    pc.require(media.is_file(), f"Missing staged MP4: {media}")
    stage_clip(media, target, max(32, cutoff))
    frames = target / "frames.npy"
    return str(frames), pc.sha_file(frames)


def execute_modules(plan, protocol_sha, selected):
    pending = [(module, idx, job) for module in selected for idx, job in enumerate(plan["jobs"][module])]
    for _, _, job in pending:
        if receipt_path(job).is_file():
            read_receipt(job, protocol_sha)
    pending = [row for row in pending if not receipt_path(row[2]).is_file()]
    executables = {job["venv"]: DATA / job["venv"] / "bin/python" for _, _, job in pending}
    for path in executables.values():
        pc.require(path.is_file(), f"Missing AutoDL interpreter: {path}")
    remaining = {}
    for _, _, job in pending:
        if "sample" in job:
            remaining[job["sample"]] = remaining.get(job["sample"], 0) + 1
    staged = {}
    with ExitStack() as scratch:
        for module, idx, job in pending:
            interpreter = executables[job["venv"]]
            cmd = [str(interpreter), "-u", "-B", str(Path(__file__).resolve()),
                   "--execute", "--module", module, "--worker", str(idx)]
            sample = job.get("sample")
            if sample is not None:
                if sample not in staged:
                    temp = scratch.enter_context(tempfile.TemporaryDirectory(dir=DATA))
                    cutoff = max(r["schedule"][-1][0] for rows in plan["jobs"].values()
                                 for r in rows if r.get("sample") == sample)
                    staged[sample] = stage_media(sample, cutoff, Path(temp))
                frames_path, frames_sha = staged[sample]
                cmd.extend(["--frames-path", frames_path, "--frames-sha", frames_sha])
            env = dict(os.environ, HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_DATASETS_OFFLINE="1")
            for name in ("PYTORCH_ALLOC_CONF", "PYTORCH_CUDA_ALLOC_CONF"):
                env.pop(name, None)
            if job.get("allocator") == "expandable_segments:True":
                env["PYTORCH_CUDA_ALLOC_CONF"] = job["allocator"]
            print(f"[{module}] {idx + 1}/{len(plan['jobs'][module])} {job['id']}", flush=True)
            subprocess.run(cmd, cwd=ROOT, env=env, check=True)
            read_receipt(job, protocol_sha)
            if sample is not None:
                remaining[sample] -= 1
                if not remaining[sample]:
                    Path(staged[sample][0]).unlink()
    if "m5" in selected:
        result = parity(plan, protocol_sha)
        atomic_write(OUT / "m5" / "parity.json", encode(result))
        print("M5 parity:", result, flush=True)


def bundle(plan, protocol_bytes):
    protocol_sha = sha(protocol_bytes)
    files = {"protocol.json": protocol_bytes, "protocol.sha256": (protocol_sha + "\n").encode()}
    for module, jobs in plan["jobs"].items():
        for job in jobs:
            data, result = read_receipt(job, protocol_sha)
            files[f"{module}/{job['id']}.json"] = data
            if module == "m1":
                name = "streamingbench_2495_prompt_lengths.json"
                pc.require(result["artifact"] == name, "Unexpected M1 artifact")
                payload = (OUT / module / name).read_bytes()
                pc.require(sha(payload) == result["sha256"], "Tokenizer inventory hash differs")
                files[f"{module}/{name}"] = payload
    files["m5/parity.json"] = encode(parity(plan, protocol_sha))
    checks = {name: sha(data) for name, data in files.items()}
    with tempfile.NamedTemporaryFile(dir=OUT, delete=False) as stream:
        tmp = Path(stream.name)
        stream.close()
        try:
            with zipfile.ZipFile(tmp, "w") as archive:
                for name, data in sorted(dict(files, **{"sha256.json": encode(checks)}).items()):
                    archive.writestr(zipfile.ZipInfo(name), data, compress_type=zipfile.ZIP_DEFLATED)
            with zipfile.ZipFile(tmp) as archive:
                pc.require(archive.testzip() is None, "Archive CRC failed")
                pc.require(len(archive.namelist()) == len(files) + 1, "Archive member count differs")
                pc.require(json.loads(archive.read("sha256.json")) == checks, "Internal manifest differs")
                pc.require(all(sha(archive.read(name)) == digest for name, digest in checks.items()),
                           "Internal archive SHA-256 verification failed")
            outer = {ARCHIVE: pc.sha_file(tmp)}
            tmp.replace(OUT / ARCHIVE)
        finally:
            tmp.unlink(missing_ok=True)
    atomic_write(OUT / "sha256.json", encode(outer))
    pc.require(pc.sha_file(OUT / ARCHIVE) == outer[ARCHIVE], "Published archive SHA-256 differs")
    return outer


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--dry-run", action="store_true")
    action.add_argument("--execute", action="store_true")
    action.add_argument("--bundle", action="store_true")
    parser.add_argument("--module", choices=(*MODULES, "all"), default="all")
    parser.add_argument("--worker", type=int, help=argparse.SUPPRESS)
    parser.add_argument("--frames-path", help=argparse.SUPPRESS)
    parser.add_argument("--frames-sha", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker is not None and (not args.execute or args.module == "all"):
        parser.error("--worker requires --execute and one specific module")
    if args.module != "all" and not args.execute:
        parser.error("--module applies only to --execute")

    plan = build_plan()
    protocol_bytes = encode(plan)
    protocol_sha = sha(protocol_bytes)
    print(f"schema={plan['schema']} protocol_sha={protocol_sha} total_jobs={sum(COUNTS.values())}", flush=True)
    if args.dry_run:
        for module, jobs in plan["jobs"].items():
            n = sum(bool(job.get("predictions")) for job in jobs)
            print(f"  {module}: {len(jobs):2d} jobs | venv={jobs[0]['venv']:11s} | frozen Full/+P1={n}")
        print(f"  staged MP4 IDs: {', '.join(map(str, CLIPS))}")
        print(f"  output: {OUT.relative_to(ROOT).as_posix()}/{ARCHIVE}")
        return

    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_DATASETS_OFFLINE="1")
    protocol_path = OUT / "protocol.json"
    sidecar = OUT / "protocol.sha256"
    if args.bundle or args.worker is not None:
        pc.require(protocol_path.is_file() and sidecar.is_file(), "Missing preregistered protocol lock")
    if protocol_path.is_file():
        pc.require(protocol_path.read_bytes() == protocol_bytes, "Frozen protocol differs from current plan")
    else:
        atomic_write(protocol_path, protocol_bytes)
    if sidecar.is_file():
        pc.require(sidecar.read_text().strip() == protocol_sha, "Protocol SHA-256 lock differs")
    else:
        atomic_write(sidecar, (protocol_sha + "\n").encode())

    if args.bundle:
        print("BUNDLED OK:", bundle(plan, protocol_bytes))
    elif args.worker is not None:
        jobs = plan["jobs"][args.module]
        pc.require(0 <= args.worker < len(jobs), "Worker index outside preregistered module")
        worker(jobs[args.worker], protocol_sha, args.frames_path, args.frames_sha)
    else:
        execute_modules(plan, protocol_sha, MODULES if args.module == "all" else (args.module,))


if __name__ == "__main__":
    main()
