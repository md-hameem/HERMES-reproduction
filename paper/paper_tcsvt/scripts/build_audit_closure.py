"""Read-only CPU closure of the frozen TCSVT evidence, with deterministic verification."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import statistics
import sys
import zipfile
from pathlib import Path
import time
import re
import platform
import os
from collections import Counter
from zipfile import ZipFile
from statistics import mean, median
from math import ceil, sqrt
import inspect
from types import SimpleNamespace
from collections import defaultdict
import random
import pathlib

ROOT = Path(__file__).resolve().parents[3]
LOCK_PATH = ROOT / "paper/paper_tcsvt/audit_closure_lock.json"
REPORT_PATH = ROOT / "docs/reports/2026-12-22_four_audit_cpu_closure.md"


def closure_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def closure_member(archive, name):
    return json.loads(archive.read(name))


def closure_digest(data):
    return hashlib.sha256(data).hexdigest()


def closure_attempt(archive, directory):
    receipt = closure_member(archive, directory + "/receipt.json")
    index = len(receipt["attempts"])
    data = archive.read(directory + f"/attempt{index}.json")
    assert closure_digest(data) == receipt["attempts"][-1]["sha256"]
    return json.loads(data)


def analyze_ledgers(root):
    """Recover the original receipt fields and trace each display rounding discrepancy."""
    archive_dir = root / "evidence/archives"
    path_c_dir = archive_dir / "path-c-v3-2026-12-18"
    part3_dir = archive_dir / "part3_2026_12"
    paper = root / "paper/paper_tcsvt"
    path_c = closure_json(paper / "path_c_numbers_lock.json")
    part3 = closure_json(paper / "part3_numbers_lock.json")
    frozen = path_c["baseline_32g"]
    offsets = frozen["merged"]["calibration_offsets_mib"]
    stage_offsets = {k: v for k, v in offsets.items() if k != "naive"}
    sweep = []
    anchor_source = archive_dir / "streaming-memory-32g-2026-12-11/run.zip"
    completion_source = archive_dir / "streaming-memory-completion-32g-2026-12-11/completion_run.zip"
    originals = {}
    with zipfile.ZipFile(anchor_source) as initial, zipfile.ZipFile(completion_source) as completion:
        anchor = closure_member(initial, "run/anchor.json")
        archived_offsets = closure_member(initial, "run/calibration.json")["offsets_MiB"]
        assert archived_offsets == offsets
        anchor_rows = []
        for cell in anchor["cells"]:
            name = f"run/cells/{cell}/result.json"
            result = closure_member(initial, name)
            prediction = result["prediction"]["stages_MiB"]
            measured = result["observed_stages_MiB"]
            anchor_rows.append({"cell": cell, "arm": cell.split("-", 4)[-1],
                                "source": name, "raw_stages_mib": prediction,
                                "measured_stages_mib": measured,
                                "residuals_mib": {s: measured[s]-prediction[s] for s in prediction},
                                "measured_peak_mib": result["peak_allocated_MiB"]})
        for stage, delta in stage_offsets.items():
            assert math.isclose(statistics.median(r["residuals_mib"][stage] for r in anchor_rows), delta, abs_tol=1e-8)
        for row in frozen["merged"]["sweep"]:
            cell = row["cell"]
            name = f"run/cells/{cell}/result.json"
            source = completion if name in completion.namelist() else initial
            result = closure_member(source, name)
            prediction = result["prediction"]["stages_MiB"]
            raw = {s: val-stage_offsets[s] for s, val in prediction.items()}
            winner = max(raw, key=raw.get)
            cal_winner = max(prediction, key=prediction.get)
            originals[cell] = result["peak_allocated_MiB"]
            sweep.append({"cell": cell, "archive": Path(source.filename).name, "member": name,
                          "raw_stages_mib": raw, "raw_peak_mib": raw[winner], "raw_stage": winner,
                          "cal_stage": cal_winner, "cal_peak_mib": prediction[cal_winner],
                          "applied_offset_mib": stage_offsets[cal_winner],
                          "raw_winner_offset_mib": stage_offsets[winner],
                          "measured_mib": result["peak_allocated_MiB"]})
        assert len(sweep) == 16
        guard_member = frozen["merged"]["guard_log_member"]
        guard_raw = initial.read(guard_member)
        guard_text = guard_raw.decode("utf-8", errors="replace")
        guard_job = closure_member(initial, guard_member.replace("worker.log", "job.json"))
        guard = {"archive": anchor_source.relative_to(root).as_posix(), "member": guard_member,
                 "sha256": closure_digest(guard_raw), "cell": guard_job["cell"],
                 "job": {k: guard_job[k] for k in ("cell", "mode", "model", "budget", "arm") if k in guard_job},
                 "traceback": guard_text[guard_text.index("Traceback (most recent call last):"):].strip(),
                 "retry": closure_member(completion, guard_member.replace("worker.log", "receipt.json")),
                 "note": "Original load-time guard log contains no per-layer byte/ULP comparison."}
        assert "ValueError: Shared RoPE requires identical cos_cached buffers across layers" in guard["traceback"]
        probe = closure_member(initial, "run/probe/worker.json")
        pruning = next(r for r in probe["rows"] if r["stage"] == "hermes_pruning" and r["slots"] == 50013)
        pruning_bar = {"member": "run/probe/worker.json", "slots": 50013,
                       "peak_allocated_mib": pruning["peak_allocated_MiB"],
                       "gib": pruning["peak_allocated_MiB"]/1024}
    anchor_peaks = {r["arm"]: r["measured_peak_mib"] for r in anchor_rows}
    share = (anchor_peaks["native"]-anchor_peaks["logits16"])/(anchor_peaks["native"]-anchor_peaks["all"])*100

    c2_margins = []
    c2_unrounded = []
    with zipfile.ZipFile(path_c_dir / "path_c2_untargeted.zip") as z:
        for name in sorted(z.namelist()):
            if not name.endswith("-lean/job.json"):
                continue
            job = closure_member(z, name)
            if job["cohort"] != "untargeted":
                continue
            lean = closure_attempt(z, name.removesuffix("/job.json"))
            attr = closure_attempt(z, name.removesuffix("/job.json").removesuffix("-lean")+"-attribution")
            assert lean["status"] == attr["status"] == "ok"
            top = sorted(job["stages_cal_mib"].values(), reverse=True)
            assert abs(top[0]-top[1]-job["cal_margin_mib"]) <= 0.0002
            c2_margins.append({"cell": job["cell"], "member": name, "cal_margin_mib": job["cal_margin_mib"],
                               "recomputed_from_4dp_stages_mib": top[0]-top[1],
                               "cal_stages_mib": job["stages_cal_mib"]})
            observed = lean["peak_allocated_MiB"]
            originals[job["cell"]] = observed
            c2_unrounded.append({"cell": job["cell"], "saturated": job["is_saturated"],
                                 "prediction": job["cal_peak_mib"], "measured": observed,
                                 "error": abs(job["cal_peak_mib"]-observed)})
    assert len(c2_margins) == 72

    c1c4 = []
    c4_provenance = []
    for group, filename in (("c1", "path_c1_modern_rope.zip"), ("c4", "path_c4_internvl.zip")):
        with zipfile.ZipFile(path_c_dir / filename) as z:
            for name in sorted(z.namelist()):
                if not name.endswith("-attribution/job.json"):
                    continue
                job = closure_member(z, name)
                attr = closure_attempt(z, name.removesuffix("/job.json"))
                winner = max(attr["stages"], key=lambda s: attr["stages"][s]["peak_allocated_MiB"])
                key = "dynamic_cal_stage" if group == "c1" else "raw_stage"
                raw_key = "dynamic_raw_stage" if group == "c1" else "raw_stage"
                c1c4.append({"group": group, "cell": job["cell"], "member": name,
                             "raw_stage": job[raw_key], "author_designated_stage": job[key],
                             "measured_stage": winner, "hit": job[key] == winner})
                if group == "c4":
                    c4_provenance.append({"cell": job["cell"], "member": name, "model": job["model"],
                                          "prefix": job["prefix"], "repo": job["repo"],
                                          "tensor_sha256": attr["tensor_sha256"],
                                          "deduped_param_bytes": attr["deduped_param_bytes"],
                                          "config_sha256": attr.get("config_sha256"), "revision": attr.get("revision")})
    assert sum(r["hit"] for r in c1c4 if r["group"] == "c1") == 7
    assert sum(r["hit"] for r in c1c4 if r["group"] == "c4") == 14
    assert {r["prefix"] for r in c4_provenance} == {14}

    outer = closure_json(part3_dir / "sha256.json")
    members = {}
    cpu = None
    g1_protocol = None
    g1_receipts = {}
    g4_prefixes = {}
    g4_snapshots = {}
    g4_hidden = []
    g4_784_k = []
    for filename, expected in sorted(outer.items()):
        path = part3_dir / filename
        assert closure_digest(path.read_bytes()) == expected
        with zipfile.ZipFile(path) as z:
            assert z.testzip() is None
            manifest = closure_member(z, "sha256.json")
            assert set(manifest) == set(z.namelist()) - {"sha256.json"}
            assert all(closure_digest(z.read(name)) == sha for name, sha in manifest.items())
            receipts = [name for name in manifest if name.endswith(".json") and name not in
                        {"protocol.json", "analytical-offsets.json", "fake-offsets.json"}]
            members[filename] = {"crc": len(z.namelist()), "internal_sha256": len(manifest),
                                 "receipts": len(receipts), "outer_sha256": expected}
            if "faketensor" in filename:
                cpu = closure_member(z, "cpu.json")
                fake_offsets = closure_member(z, "fake-offsets.json")
                analytical_offsets = closure_member(z, "analytical-offsets.json")
                assert cpu["result"]["fake"]["offsets"] == fake_offsets
            elif "g1" in filename:
                g1_protocol = closure_member(z, "protocol.json")
                g1_receipts = {name.removesuffix(".json"): closure_member(z, name) for name in receipts}
            elif "g4" in filename:
                protocol = closure_member(z, "protocol.json")
                jobs = {j["id"]: j for j in protocol["jobs"]["g4"]}
                for name in receipts:
                    receipt = closure_member(z, name)
                    result = receipt["result"]
                    job = jobs[receipt["id"]]
                    model = job["model"]
                    g4_prefixes.setdefault(model, set()).add(job["prefix"])
                    g4_snapshots.setdefault(model, set()).add((result["revision"], result["config_sha256"]))
                    if job["id"].startswith("dev-"):
                        g4_hidden.append({"id": job["id"], "requested_hidden_states": result["requested_hidden_states"],
                                          "returned_hidden_states": result["hidden_states"]})
                for row in part3["g4_modern_prospective"]["prospective"]["rows"]:
                    if row["budget"] == 784 and row["model"] in ("1b", "8b") and row["arm"] == "all":
                        g4_784_k.append({"cell": row["id"], "observed_prefill_peak_k": row["prefill_peak_k_slots"]})
    totals = {k: sum(r[k] for r in members.values()) for k in ("crc", "internal_sha256", "receipts")}
    assert totals == {"crc": 276, "internal_sha256": 271, "receipts": 264}
    assert {k: sorted(v) for k,v in g4_prefixes.items()} == {"0.5b":[13],"1b":[14],"7b":[13],"8b":[14]}
    assert all(r["observed_prefill_peak_k"] == 4894 for r in g4_784_k)
    cpu_timing = {}
    for method in ("analytical", "fake"):
        result = cpu["result"][method]
        timing = {"cold": result["cold_process_s"], "batch": result["batch_wall_s"],
                  "warm": statistics.median(r["warm_s"][1] for r in result["cells"])}
        cpu_timing[method] = {"seconds": timing, "six_decimal_seconds": {k: f"{v:.6f}" for k,v in timing.items()},
                              "warm_repeats": result["warm_repeats"]}
    ratios = {k: cpu_timing["fake"]["seconds"][k]/cpu_timing["analytical"]["seconds"][k] for k in ("cold","batch","warm")}

    g1_jobs = []
    for j in g1_protocol["jobs"]["g1"]:
        receipt = g1_receipts[j["id"]]
        result = receipt.get("result") or {}
        g1_jobs.append({"id": j["id"], "sample": j["sample"], "schedule": j["schedule"],
                        "frames": j["frames"], "budget": j["budget"], "prefix": j["prefix"],
                        "raw_winner": j["raw"]["winner"], "cal_winner": j["cal"]["winner"],
                        "status": receipt.get("status", result.get("status")),
                        "elapsed_s": receipt.get("elapsed_s"), "answer_lengths": [len(a["tokens"]) for a in result.get("answers",[])],
                        "first_eos": [a.get("first_eos") for a in result.get("answers",[])]})
    assert len(g1_jobs) == 72
    g1 = part3["g1_timing_causality"]
    wall = {family: {k: v["elapsed_delta_s"] for k,v in g1[family].items()}
            for family in ("primary","nulls","factorial_descriptive")}
    # The G3 protocol uses two-decimal historical references. Compare against original lean receipts.
    g3_rounds = []
    for r in part3["g3_maxshape_probe"]["rows"]:
        if r["status"] != "ok":
            continue
        source_meas = originals[r["id"]]
        g3_rounds.append({"cell": r["id"], "archived_reference_mib": r["measured_mib"], "original_lean_mib": source_meas,
                          "probe_peak_mib": r["peak_mib"], "analytical_cal_peak_mib": r["predicted_cal_mib"],
                          "archive_probe_ae": r["probe_absolute_error_mib"],
                          "original_probe_ae": abs(r["peak_mib"]-source_meas),
                          "archive_analytical_ae": r["analytical_cal_error_mib"],
                          "original_analytical_ae": abs(r["predicted_cal_mib"]-source_meas)})
    lock_rows = path_c["c2_unseen_generalization"]["rows"]
    c2_rounding = {}
    for saturated in (True,False):
        rows = [r for r in c2_unrounded if r["saturated"] == saturated]
        rounded_rows = [r for r in lock_rows if r["is_saturated"] == saturated]
        c2_rounding[str(saturated)] = {"original_endpoints_medae": statistics.median(r["error"] for r in rows),
            "round_individual_error_then_median": statistics.median(r["cal_abs_err_mib"] for r in rounded_rows),
            "round_endpoints_then_median": statistics.median(abs(r["cal_pred_mib"]-r["measured_peak_mib"]) for r in rounded_rows)}
    exact_max = max(c2_unrounded, key=lambda r:r["error"])
    cpu_max = max((r for r in cpu["result"]["analytical"]["cells"] if r["cell"] in {j["cell"] for j in c2_unrounded}),
                  key=lambda r:r["abs_error_mib"])
    c4_high = max(path_c["c4_internvl"]["post_hoc_457_lifecycle_diff"]["high_kv_unmodeled_residuals"],key=lambda r:r["cp_residual_meas_minus_adj_mib"])
    # Restrict the modern residual comparison to the specified all arm, 50K; native is a separate diagnostic.
    g4_high = max((r for r in part3["g4_modern_prospective"]["prospective"]["rows"] if r["arm"]=="all" and r["budget"]==50000),
                  key=lambda r:abs(r["full_cal_stage_residual_mib"]["chunk_prefill"]))
    diag = frozen["diagnostics"]
    rounding = {
        "51.77/51.78": {"c2_original": exact_max, "part3_rounded_reference": {"cell": cpu_max["cell"], "error": cpu_max["abs_error_mib"], "measured": cpu_max["measured"], "prediction": max(cpu_max["cal"].values())},
                       "reason": "Part 3 took the two-decimal lean peak as oracle; Path C computed the error before measurement rounding."},
        "66.86/66.85": {"archive_exact": diag["sweep"]["errors"]["raw"][0], "part3": part3["cpu_faketensor"]["methods"]["analytical"]["metrics"]["sweep"]["raw"]["medae_mib"],
                       "reason": "Part 3 uses two-decimal historical measured peak references."},
        "49.47/49.46": {"archive_exact": diag["extra"]["errors"]["raw"][0], "part3": part3["cpu_faketensor"]["methods"]["analytical"]["metrics"]["extra"]["raw"]["medae_mib"],
                       "reason": "Part 3 uses two-decimal historical measured peak references."},
        "57.80/57.81": {"rounded_endpoints": 21157.52-21099.72, "exact": part3["g2_allocator_instrumentation"]["32k_span"]["allocated_mib"]["median"],
                       "reason": "Subtracting endpoints displayed to 2 decimals versus subtracting exact allocated peaks."},
        "Table XXIV": g3_rounds,
        "9.24/9.25_and_3.72/3.71": {"values_by_saturation": c2_rounding,
                       "reason": "Median of individually rounded cell errors can change the final hundredth; use full precision before reducing or rounding."},
        "696.6/696.41": {"historical_C4": c4_high, "prospective_G4": {"cell": g4_high["id"],"residual_pred_minus_meas":g4_high["full_cal_stage_residual_mib"]["chunk_prefill"]},
                        "reason": "Different studies and schedules, sign convention and display precision. C4 696.57 rounded to one decimal; G4 all-arm 50K signed residual is distinct."}
    }
    return {"sweep_raw_and_offsets": sweep, "frozen_stage_offsets_mib": stage_offsets,
            "c2_margins": c2_margins, "c1_c4_author_designated_stage": c1c4, "frozen_guard": guard,
            "cpu": {"environment": {k: cpu["result"][k] for k in ("cpu","threads","attention","dtype","unsupported")},
                    "versions": cpu["versions"], "fake_offsets": fake_offsets, "analytical_offsets": analytical_offsets,
                    "timing": cpu_timing, "speedups": ratios, "archive_counts": members, "totals": totals},
            "prefix_and_snapshot": {"c4": c4_provenance, "g4_prefixes": {k: sorted(v) for k,v in g4_prefixes.items()},
                "g4_revisions_and_config_sha256": {k: [{"revision":rev,"config_sha256":sha} for rev,sha in sorted(v)] for k,v in g4_snapshots.items()},
                "g4_784_k": g4_784_k, "arithmetic": "14 + 784 + 4096 = 4894",
                "limitation": "Historical C4 archive retains checkpoint repository, deduped parameter bytes and tensor hashes, but no resolved snapshot revision or config SHA-256 fields. G4 records those digests independently; they do not retroactively prove the C4 snapshot."},
            "anchor": {"arms": anchor_rows, "logits16_share_of_native_to_all_reduction_pct": share, "pruning_bar": pruning_bar,
                       "source": anchor_source.relative_to(root).as_posix(), "formula": "100*(native-logits16)/(native-all)"},
            "definitions": {"g1_jobs": g1_jobs, "g1_primary": g1_protocol["endpoints"]["g1"],
                "g1_null_rule": g1_protocol["endpoints"]["null"], "g1_null_observed": {k: {"paired_peak_or_gap":v["peak_delta_mib"],"passes":v["null_passes"]} for k,v in g1["nulls"].items()},
                "g1_wall_delta_seconds": wall, "g1_ids": g1_protocol["g1"], "g4_ids": g1_protocol["g4"],
                "selection": g1_protocol["selection"], "seed": g1_protocol["seed"],
                "selection_exact": "part3_g1_timing_causality.py: sort eligible sample IDs, seed 20261219 and shuffle, retain first clip per ceil(last cutoff/2), order by duration bin, draw one per 16 equal-size rank bins; alternating draws to G1 and G4.",
                "heuristic": "native -> chunk_prefill; otherwise B>=16000 -> qa_decode; otherwise 0.5b -> vision_tower; otherwise chunk_prefill (validate_path_c_evidence.py:_c2_baselines_and_bins).",
                "clip245_lookup": "Use frozen calibrated prediction on clip 245 for identical model, frames, budget and arm, independent of held-out clip schedule.",
                "abstain_reserved_above_cap": "Job decision ABSTAIN and historical measured_32g_reserved_mib > target_capacity_mib (validate_path_c_evidence.py:_summarize_c3).",
                "g4_hidden_state_ledger": sorted(g4_hidden,key=lambda r:r["id"]),
                "hidden_state_definition": "Requested is native arm intent; Returned checks getattr(result, 'hidden_states', None) is not None.",
                "eos": "Frozen GPU replay uses max_new_tokens=16 and stops at greedy EOS (streaming_memory_worker.py and inference/llavaov_hermes.py). Modern replay likewise stops at EOS (path_c_modern_runtime.py). G1 alone replaces the stop guard with if False, forces 16 forwards/tokens, and records first_eos; Eq. (8) is a fixed 16-step prediction envelope."},
            "rounding": rounding}


def c2_replay(smm, job, schedule, offsets, suppress=False, relocate=False):
    """Replay the locked stage_bytes equations, optionally skipping Gamma for J=1."""
    m = smm.MODELS[job["model"]]
    logits, capture, share = smm.ARMS[job["arm"]]
    J = 1 if share else m.layers
    widths = dict.fromkeys(smm.STAGES, 0)
    peaks, growth_events = {}, []
    P = 32768
    physical = logical = int(job["prefix"])
    cursor = 0

    def pos(n):
        return 8*m.layers*n

    def base(rows):
        return m.weights + 4*m.dim*rows + 2*m.layers*m.dim + 8*729

    def record(stage, value, detail):
        if value > widths[stage]:
            widths[stage] = value
            peaks[stage] = {**detail, "bytes": value, "raw_mib": value/smm.MIB}

    def forward(stage, c, q, start, overhead, logit_rows):
        nonlocal P
        k = c + q
        raw_mask = 2*q*(k+1) if q > 1 and c else 0
        mask = 2*q*((k+8)//8)*8 if raw_mask else 0
        att = 4*q*m.hidden + 4*k*m.hidden + mask
        mlp = 4*q*m.hidden + 6*q*m.mlp + mask
        projection = 6*m.vocab*logit_rows
        mask_copy = raw_mask + mask if mask != raw_mask else mask
        old = P
        P = max(P, start+q)
        buffers = {"attention": att, "mlp": mlp, "projection": projection, "mask_copy": mask_copy}
        R = base(J*P) + overhead + max(buffers.values())
        terms = {"stage": stage, "cursor": cursor, "cutoff": cutoff, "c": c, "q": q, "k": k, "logical_start": start,
                 "old_P": old, "new_P": P, "J": J, "base_bytes": base(J*P), "overhead_bytes": overhead,
                 "buffers_bytes": buffers, "mask_raw_bytes": raw_mask, "mask_aligned_bytes": mask, "R_bytes": R,
                 "branch": "R"}
        record(stage, R, terms)
        if P > old:
            scratch = m.dim*(16*P+4*old)
            # For positive P'-P the frozen loop attains its maximum at b=J.
            gamma = base(J*P) + overhead + att + scratch
            info = {**terms, "Gamma_bytes": gamma, "scratch_bytes": scratch,
                    "Gamma_minus_R_bytes": gamma-R, "Gamma_minus_R_mib": (gamma-R)/smm.MIB,
                    "persistent_delta_bytes": 4*m.dim*J*(P-old), "branch": "Gamma"}
            growth_events.append(info)
            if not (suppress and J <= 1):
                record(stage, gamma, info)

    def answer(question_tokens):
        q = question_tokens
        forward("qa_prefill", physical, q, logical, pos(physical+q)+8*q+2*q*m.hidden+m.kv*(2*physical+q), q)
        for step in range(16):
            c = physical+q+step
            forward("qa_decode", c, 1, logical+q+step, pos(c+1)+8+2*m.hidden+m.kv*(physical+2*c+1)+4*m.vocab*(q if step == 0 else 1), 1)

    for cutoff, question_tokens in schedule:
        stop = math.ceil(cutoff/2)
        while cursor < stop:
            f = min(int(job["frames"]), stop-cursor)
            q = 196*f
            x = 2*f*3*384**2
            a = 2*f*729*1152
            mv = 2*f*729*4304
            y = 2*q*m.hidden
            z = 2*f*729*m.hidden
            entry = base(J*P)+pos(physical)+m.kv*physical+x
            info = {"cursor": cursor, "cutoff": cutoff, "f": f, "c": physical, "P": P, "entry_bytes": entry}
            record("vision_tower", entry+max((0 if capture else 25)*a+2*a+2*mv,(2 if capture else 28)*a), info)
            record("projector_pool", entry+(1 if capture else 28)*a+max(2*z,z+y), info)
            k = physical+q
            forward("chunk_prefill",physical,q,logical,pos(physical)+x+y+m.kv*(physical+k),1 if logits else q)
            logical += q
            retained = min(k, int(job["prefix"])+int(job["budget"]))
            reset = k > retained and logical-1 > 31744
            comp = base(J*P)+m.kv*k+pos(k)
            reset_term = 0
            if k > retained:
                comp += m.kv*retained+pos(k)+2*pos(retained)
                if reset:
                    reset_term = 2*retained*(m.hidden+12*m.dim+3*m.kv_heads*m.dim)
                    comp += reset_term
            record("compression",comp,{"cursor":cursor,"cutoff":cutoff,"f":f,"k":k,"P":P,"logical_pre":logical,
                                      "retained":retained,"reset":reset,"reset_term_bytes":reset_term})
            logical = retained if reset else logical
            physical = retained
            cursor += f
        if not relocate:
            answer(question_tokens)
    if relocate:
        for cutoff, question_tokens in schedule:
            answer(question_tokens)
    stages = {s: widths[s]/smm.MIB+offsets[s] for s in smm.STAGES}
    return stages, peaks, growth_events


def analyze_c2(root: pathlib.Path) -> dict:
    sys.path.insert(0, str(root/"scripts"))
    sys.path.insert(0, str(root/"paper/paper_tcsvt/scripts"))
    import streaming_memory_model as smm
    import run_part2a_analyses as part2
    z_path = root/"evidence/archives/path-c-v3-2026-12-18/path_c2_untargeted.zip"
    anchor_lock = json.loads((root/"paper/paper_tcsvt/path_c_numbers_lock.json").read_text(encoding="utf-8"))
    offsets = anchor_lock["baseline_32g"]["merged"]["calibration_offsets_mib"]
    prepared = json.loads((root/"evidence/archives/streaming-memory-32g-2026-12-11/prepared.json").read_text(encoding="utf-8"))["models"]
    cells = []
    with zipfile.ZipFile(z_path) as z:
        def successful(base):
            receipt = json.loads(z.read(base+"/receipt.json"))
            ids = [i for i,a in enumerate(receipt["attempts"],1) if a["status"]=="ok"]
            assert len(ids)==1
            return json.loads(z.read(base+f"/attempt{ids[0]}.json"))
        summary = json.loads(z.read("c2/summary.json"))
        for row in summary["rows"]:
            cell = row["cell"]
            if cell.startswith("ctrl"):
                continue
            base = f"c2/c2-{cell}"
            job = json.loads(z.read(base+"-attribution/job.json"))
            attr = successful(base+"-attribution")
            lean = successful(base+"-lean")
            stages = {s:attr["stages"][s]["peak_allocated_MiB"] for s in smm.STAGES}
            assert row["measured_stage"] == max(stages,key=stages.get)
            cells.append({"job":job,"cell":cell,"measured":stages,"meas_win":row["measured_stage"],"meas_peak":lean["peak_allocated_MiB"],
                          "displayed_meas_peak":row["measured_peak_mib"]})
    assert len(cells)==72
    schedule_names = ("aware","blind_end","uniform","factual_relocation","saturated")
    def result(stages, cell):
        ordered=sorted(stages, key=stages.get, reverse=True)
        peak=stages[ordered[0]]
        return {"winner":ordered[0],"hit":ordered[0]==cell["meas_win"],"peak_mib":peak,
                "error_mib":abs(peak-cell["meas_peak"]),"margin_mib":peak-stages[ordered[1]],
                "runner_up":ordered[1],"stages_mib":stages}
    def summarize(data):
        byclip=defaultdict(list)
        for cell,res in data:
            byclip[cell["job"]["sample"]].append(int(res["hit"]))
        errors=[res["error_mib"] for cell,res in data]
        rounded_meas_errors=[abs(res["peak_mib"]-cell["displayed_meas_peak"]) for cell,res in data]
        return {"n":len(data),"hits":sum(res["hit"] for cell,res in data),"equal_clip_accuracy":statistics.mean(map(statistics.mean,byclip.values())),
                "medae_mib":statistics.median(errors),"maxae_mib":max(errors),
                "medae_using_displayed_meas_mib":statistics.median(rounded_meas_errors),
                "maxae_using_displayed_meas_mib":max(rounded_meas_errors)}
    modes = {"gamma_enabled":{}, "gamma_suppressed_j1":{}}
    per_cell_raw = {}
    traces = {}
    for cell in cells:
        job = cell["job"]
        sched=job["schedule"]
        tmax=max(t for t,q in sched)
        variants={"aware":sched,"blind_end":[(tmax,q) for t,q in sched],
                  "uniform":[(tmax*(i+1)/len(sched),q) for i,(t,q) in enumerate(sched)],"factual_relocation":sched}
        cid=cell["cell"]
        per_cell_raw[cid]=result(c2_replay(smm,job,sched,smm.ZERO)[0],cell)
        traces[cid]={}
        for key,suppress in (("gamma_enabled",False),("gamma_suppressed_j1",True)):
            modes[key][cid]={}
            for name,variant in variants.items():
                st,peaks,growth=c2_replay(smm,job,variant,offsets,suppress,name=="factual_relocation")
                modes[key][cid][name]=result(st,cell)
                if not suppress:
                    traces[cid][name]=(peaks,growth)
                    if name in ("aware","blind_end","uniform"):
                        orig=part2._eval_sched(job, variant, offsets)[2]
                    else:
                        orig=part2._eval_factual_chunks_relocated_qa(job,offsets)[2]
                    assert st==orig, (cid,name,st,orig)
            # Saturated proxy is defined with no growth transient in the locked ablation.
            modes[key][cid]["saturated"]=result(part2._eval_saturated_single(job,offsets)[2],cell)
    stage_summary={}
    paired={}
    for key, pred in modes.items():
        stage_summary[key]={s:summarize([(cell,pred[cell["cell"]][s]) for cell in cells]) for s in schedule_names}
        differences=defaultdict(list)
        for cell in cells:
            cid=cell["cell"]
            differences[cell["job"]["sample"]].append(int(pred[cid]["aware"]["hit"])-int(pred[cid]["blind_end"]["hit"]))
        clips=sorted(differences)
        clip_deltas={clip:statistics.mean(differences[clip]) for clip in clips}
        nz=[d for d in clip_deltas.values() if d]
        pos=sum(d>0 for d in nz)
        neg=len(nz)-pos
        def binomial_p(b,c):
            n=b+c
            return min(1.0, 2*sum(math.comb(n,i) for i in range(min(b,c)+1))/2**n) if n else 1.0
        perm=sum(abs(sum(d if mask & (1<<i) else -d for i,d in enumerate(nz)))>=abs(sum(nz))-1e-12
                 for mask in range(1<<len(nz)))/2**len(nz)
        strata=defaultdict(list)
        durations={c["job"]["sample"]:max(t for t,q in c["job"]["schedule"]) for c in cells}
        for clip in clips:
            d=durations[clip]
            strata[0 if d<180 else 1 if d<300 else 2 if d<600 else 3].append(clip)
        def bootstrap(stratified):
            rng=random.Random(20261217)
            boot_eq,boot_cell=[],[]
            groups=[strata[k] for k in sorted(strata)] if stratified else [clips]
            for _ in range(10000):
                sample=[clip for group in groups for clip in rng.choices(group,k=len(group))]
                boot_eq.append(statistics.mean(clip_deltas[c] for c in sample))
                boot_cell.append(sum(sum(differences[c]) for c in sample)/sum(len(differences[c]) for c in sample))
            return {"equal_clip_ci95":[sorted(boot_eq)[250],sorted(boot_eq)[9750]],
                    "cell_level_ci95":[sorted(boot_cell)[250],sorted(boot_cell)[9750]]}
        b=sum(d==1 for v in differences.values() for d in v)
        c=sum(d==-1 for v in differences.values() for d in v)
        paired[key]={"clips":len(clips),"nonzero_clips":len(nz),"positive_clips":pos,"negative_clips":neg,
                     "nonzero_clip_deltas":{str(clip):d for clip,d in clip_deltas.items() if d},
                     "sign_p":binomial_p(pos,neg),"permutation_p":perm,
                     "mcnemar_aware_only":b,"mcnemar_blind_only":c,"mcnemar_exact_p":binomial_p(b,c),
                     "equal_clip_accuracy_difference":statistics.mean(clip_deltas.values()),"cell_accuracy_difference":(b-c)/72,
                     "duration_stratified_bootstrap":bootstrap(True),"unstratified_clip_bootstrap":bootstrap(False),
                     "bootstrap_seed":20261217,"bootstrap_resamples":10000}
    enabled=modes["gamma_enabled"]
    suppressed=modes["gamma_suppressed_j1"]
    exact_margins = {c["cell"]:enabled[c["cell"]]["aware"]["margin_mib"] for c in cells}
    original_low=[c for c in cells if exact_margins[c["cell"]]<10]
    low={}
    for key,pred in modes.items():
        own_low=[c for c in cells if pred[c["cell"]]["aware"]["margin_mib"]<10]
        low[key]={"fixed_original_membership":summarize([(c,pred[c["cell"]]["aware"]) for c in original_low]),
                  "recomputed_membership":summarize([(c,pred[c["cell"]]["aware"]) for c in own_low])}
    special={}
    misses=[]
    bins={}
    for c in cells:
        cid=c["cell"]
        if c["job"]["sample"] in (194,226,282,429,113,333):
            special[cid]={"measured_stage":c["meas_win"],"measured_peak_mib":c["meas_peak"],
                          "gamma_enabled":enabled[cid],"gamma_suppressed_j1":suppressed[cid],
                          "cp_bump_aware_mib":enabled[cid]["aware"]["stages_mib"]["chunk_prefill"]-suppressed[cid]["aware"]["stages_mib"]["chunk_prefill"],
                          "cp_bump_blind_mib":enabled[cid]["blind_end"]["stages_mib"]["chunk_prefill"]-suppressed[cid]["blind_end"]["stages_mib"]["chunk_prefill"]}
        if not enabled[cid]["aware"]["hit"]:
            ranks=sorted(c["measured"],key=c["measured"].get,reverse=True)
            misses.append({"cell":cid,"predicted_stage":enabled[cid]["aware"]["winner"],
                           "predicted_margin_mib":exact_margins[cid],"measured_stage":ranks[0],"measured_runner_up":ranks[1],
                           "measured_stage_gap_mib":c["measured"][ranks[0]]-c["measured"][ranks[1]],"measured_stages_mib":c["measured"]})
    for lo,hi,label in ((0,10,"[0,10)"),(10,25,"[10,25)"),(25,50,"[25,50)"),(50,float("inf"),">=50")):
        sub=[c for c in cells if lo<=exact_margins[c["cell"]]<hi]
        hits=dict.fromkeys(("Heuristic","Clip-245 lookup","Schedule-blind","Ours Raw","Ours Cal"),0)
        for c in sub:
            j=c["job"]; cid=c["cell"]; m=c["meas_win"]
            rule=("chunk_prefill" if j["arm"]=="native" else "qa_decode" if int(j["budget"])>=16000 else "vision_tower" if j["model"]=="0.5b" else "chunk_prefill")
            prep=prepared[j["model"]]["245"]
            lookup=smm.prediction(smm.Cell(245,j["model"],j["frames"],j["budget"],j["arm"]),prep["schedule"],prep["prefix"],offsets)["predicted_winning_stage"]
            for k,p in (("Heuristic",rule),("Clip-245 lookup",lookup),("Schedule-blind",enabled[cid]["blind_end"]["winner"]),
                        ("Ours Raw",per_cell_raw[cid]["winner"]),("Ours Cal",enabled[cid]["aware"]["winner"])):
                hits[k]+=int(p==m)
        bins[label]={"n":len(sub),"hits":hits}
    scales={scale:summarize([(c,enabled[c["cell"]]["aware"]) for c in cells if c["job"]["model"]==scale]) for scale in ("0.5b","7b")}
    subarms={}
    for subarm in sorted({c["job"]["subarm"] for c in cells}):
        sub=[c for c in cells if c["job"]["subarm"]==subarm]
        vals=[enabled[c["cell"]]["aware"]["peak_mib"] for c in sub]
        subarms[subarm]={"n":len(sub),"distinct_raw_predicted_peaks":len({per_cell_raw[c["cell"]]["peak_mib"] for c in sub}),
                         "distinct_cal_predicted_peaks":len(set(vals)),"distinct_cal_peak_values_mib":sorted(set(vals))}
    worst=max(cells,key=lambda c:enabled[c["cell"]]["uniform"]["error_mib"])
    cid=worst["cell"]; j=worst["job"]
    tmax=max(t for t,q in j["schedule"])
    uni=[(tmax*(i+1)/len(j["schedule"]),q) for i,(t,q) in enumerate(j["schedule"])]
    un=enabled[cid]["uniform"]; aw=enabled[cid]["aware"]
    outlier={"cell":cid,"original_schedule":j["schedule"],"uniform_schedule":uni,"measured_peak_mib":worst["meas_peak"],
             "aware":aw,"uniform":un,"aware_peak_terms":traces[cid]["aware"][0][aw["winner"]],
             "uniform_peak_terms":traces[cid]["uniform"][0][un["winner"]],
             "uniform_growth_events":traces[cid]["uniform"][1],"aware_growth_events":traces[cid]["aware"][1],
             "projection_drop_bytes":traces[cid]["aware"][0][aw["winner"]]["buffers_bytes"]["projection"]-traces[cid]["uniform"][0][un["winner"]]["buffers_bytes"]["projection"],
             "uniform_overhead_increase_bytes":traces[cid]["uniform"][0][un["winner"]]["overhead_bytes"]-traces[cid]["aware"][0][aw["winner"]]["overhead_bytes"],
             "aware_minus_uniform_peak_mib":aw["peak_mib"]-un["peak_mib"],
             "error_using_displayed_meas_mib":abs(un["peak_mib"]-worst["displayed_meas_peak"])}
    # LOCO is evaluated on attribution peak + job's locked four-decimal raw stages, matching validate_path_c_evidence.py.
    loco=[]
    for c in cells:
        j=c["job"]
        train=[d for d in cells if (d["job"]["model"],d["job"]["arm"])==(j["model"],j["arm"]) and d["job"]["sample"]!=j["sample"]]
        off={s:statistics.median(d["measured"][s]-d["job"]["stages_raw_mib"][s] for d in train) for s in smm.STAGES}
        pred=max(j["stages_raw_mib"][s]+off[s] for s in smm.STAGES)
        loco.append((c,abs(pred-max(c["measured"].values()))))
    loco_result={"overall_loco_medae_mib":statistics.median(e for c,e in loco),
                 "unsaturated_loco_medae_mib":statistics.median(e for c,e in loco if not c["job"]["is_saturated"]),
                 "unsaturated_frozen_cal_medae_mib":statistics.median(enabled[c["cell"]]["aware"]["error_mib"] for c in cells if not c["job"]["is_saturated"]),
                 "unsaturated_frozen_cal_job_medae_mib":statistics.median(abs(c["job"]["cal_peak_mib"]-c["meas_peak"]) for c in cells if not c["job"]["is_saturated"]),
                 "overall_n":len(loco),"unsaturated_n":sum(not c["job"]["is_saturated"] for c,e in loco),
                 "saturated_frozen_cal_job_medae_mib":statistics.median(abs(c["job"]["cal_peak_mib"]-c["meas_peak"]) for c in cells if c["job"]["is_saturated"])}
    loco_result["median_of_display_rounded_cell_errors_mib"]={label:statistics.median(r["cal_abs_err_mib"] for r in anchor_lock["c2_unseen_generalization"]["rows"] if not r["cell"].startswith("ctrl") and r.get("is_saturated")==flag) for label,flag in (("saturated",True),("unsaturated",False))}
    max_cell=max(cells,key=lambda c:enabled[c["cell"]]["aware"]["error_mib"])
    rounding={"maximum_error_cell":max_cell["cell"],"prediction_mib":enabled[max_cell["cell"]]["aware"]["peak_mib"],
              "measured_lean_full_mib":max_cell["meas_peak"],"measured_displayed_mib":max_cell["displayed_meas_peak"],
              "error_full_mib":enabled[max_cell["cell"]]["aware"]["error_mib"],
              "error_using_displayed_meas_mib":abs(enabled[max_cell["cell"]]["aware"]["peak_mib"]-max_cell["displayed_meas_peak"])}
    arithmetic={}
    for cid in ("113-0.5b-f8-kv4000-all","333-0.5b-f8-kv4000-all"):
        growth=[e for e in traces[cid]["blind_end"][1] if e["stage"]=="chunk_prefill"]
        arithmetic[cid]={"blind_cp_growth_events":growth,"blind_cp_max":traces[cid]["blind_end"][0]["chunk_prefill"],
                         "blind_cp_stage_delta_suppression_mib":special[cid]["cp_bump_blind_mib"],
                         "old_capacity_cp_R_bytes":traces[cid]["aware"][0]["chunk_prefill"]["bytes"],
                         "full_cp_jump_blind_vs_aware_mib":enabled[cid]["blind_end"]["stages_mib"]["chunk_prefill"]-enabled[cid]["aware"]["stages_mib"]["chunk_prefill"],
                         "persistent_plus_transient_mib":(growth[0]["persistent_delta_bytes"]+growth[0]["Gamma_minus_R_bytes"])/smm.MIB}
    with zipfile.ZipFile(root/"evidence/archives/part3_2026_12/path_d_g1_timing.zip") as z:
        protocol=json.loads(z.read("protocol.json"))
        g1_arith={}
        for timing in ("time322-344","time326-344"):
            job=next(j for j in protocol["jobs"]["g1"] if j["id"]==f"84-{timing}")
            attr=json.loads(z.read(job["id"]+".json"))["result"]
            st,pk,events=c2_replay(smm,job,job["schedule"],offsets)
            sup,_,_=c2_replay(smm,job,job["schedule"],offsets,True)
            assert st==job["cal"]["stages"]
            g1_arith[timing]={"schedule":job["schedule"],"measured_cp_minus_vt_mib":attr["cp_minus_vt"],
                               "predicted_cp_minus_vt_mib":st["chunk_prefill"]-st["vision_tower"],
                               "suppressed_cp_minus_vt_mib":sup["chunk_prefill"]-sup["vision_tower"],
                               "cp_peak_terms":pk["chunk_prefill"],"growth_events":events,
                               "observed_cp_stage_receipt":attr["stages"]["chunk_prefill"],
                               "observed_vt_stage_receipt":attr["stages"]["vision_tower"],
                               "suppressed_cp_mib":sup["chunk_prefill"]}
        a,b=(g1_arith[t] for t in ("time322-344","time326-344"))
        arithmetic["g1"]={"pair":g1_arith,"predicted_difference_mib":a["predicted_cp_minus_vt_mib"]-b["predicted_cp_minus_vt_mib"],
                          "measured_difference_mib":a["measured_cp_minus_vt_mib"]-b["measured_cp_minus_vt_mib"],
                          "suppressed_difference_mib":a["suppressed_cp_minus_vt_mib"]-b["suppressed_cp_minus_vt_mib"],
                          "persistent_plus_transient_mib":(a["cp_peak_terms"]["persistent_delta_bytes"]+a["cp_peak_terms"]["Gamma_minus_R_bytes"])/smm.MIB,
                          "observed_cp_rope_capacity_difference_rows":a["observed_cp_stage_receipt"]["rope_rows_at_peak"][0]-b["observed_cp_stage_receipt"]["rope_rows_at_peak"][0],
                          "measured_delta_bytes":round((a["measured_cp_minus_vt_mib"]-b["measured_cp_minus_vt_mib"])*smm.MIB),
                          "equivalent_delta_P_rows_from_measured_bytes":round((a["measured_cp_minus_vt_mib"]-b["measured_cp_minus_vt_mib"])*smm.MIB)/(4*smm.MODELS["0.5b"].dim),
                          "persistent_delta_measured_equivalent_mib":4*smm.MODELS["0.5b"].dim*174/smm.MIB,
                          "persistent_delta_observed_table_shape_mib":4*smm.MODELS["0.5b"].dim*(a["observed_cp_stage_receipt"]["rope_rows_at_peak"][0]-b["observed_cp_stage_receipt"]["rope_rows_at_peak"][0])/smm.MIB,
                          "interpretation":"44,544 measured bytes are arithmetically equivalent to 174 persistent table rows; the archived CP stage shapes differ by 369 rows. The frozen table equation predicts 94,464 bytes (0.090087890625 MiB) for that shape change. The smaller measured difference cannot be identified as the exact table shape delta from these receipts."}
    return {"sources":[z_path.relative_to(root).as_posix(),"scripts/streaming_memory_model.py","scripts/validate_path_c_evidence.py",
                       "paper/paper_tcsvt/scripts/run_part2a_analyses.py","evidence/archives/streaming-memory-32g-2026-12-11/prepared.json",
                       "evidence/archives/part3_2026_12/path_d_g1_timing.zip"],"gamma_ablation":stage_summary,
            "paired_schedule_aware_vs_blind":paired,"low_margin_bin":low,"special_cells":special,"rotary_arithmetic":arithmetic,
            "per_scale":scales,"distinct_peaks_by_subarm":subarms,"all_calibrated_margins_mib":exact_margins,
            "misses":misses,"baseline_margin_bins":bins,"uniform_outlier":outlier,"loco_verification":loco_result,"rounding_audit":rounding,
            "measurement_note":"Primary peak absolute errors use the successful lean receipt's full precision, as used by archived c2 summary. Measured stage gaps use successful attribution receipt. LOCO uses attribution stage maxima and locked four-decimal raw predictions. Display-rounded peak alternatives are included to reconcile earlier CPU ablations."}


def analyze_g4(root):
    """Expand only the frozen component switches, then validate all six originals."""
    sys.path.insert(0, str(root / 'scripts'))
    import part3_g4_modern_prospective as frozen_g4
    import streaming_memory_model as sm
    import path_c_memory_models as pm

    components = {'cast', 'cache', 'rotary', 'vision'}
    original = {
        'legacy_445': set(), 'cast_only': {'cast'}, 'cache_only': {'cache'},
        'rotary_only': {'rotary'}, 'vision_only': {'vision'},
        'full_4571': components,
    }
    variants = dict(original)
    for component in ('vision', 'rotary', 'cast', 'cache'):
        variants['full_minus_' + component] = components - {component}
    for combo in ('cast_cache', 'cast_rotary', 'cache_rotary',
                  'cast_cache_rotary', 'cast_cache_vision'):
        variants[combo] = set(combo.split('_'))
    # These combinations duplicate specific leave-one-out switches, intentionally
    # retaining both requested labels. Reuse the frozen equations verbatim.
    source = inspect.getsource(frozen_g4.predict)
    old = 'return variant in (key + "_only", "full_4571")'
    assert source.count(old) == 1
    source = source.replace(old, 'return key in component_sets[variant]')
    namespace = dict(vars(frozen_g4), VARIANTS=tuple(variants), component_sets=variants)
    exec(compile(source, str(root / 'scripts' / 'part3_g4_modern_prospective.py'), 'exec'), namespace)
    predict = namespace['predict']

    def score(p, measured, winner):
        return {'predicted_peak_mib': p['peak'], 'predicted_winner': p['winner'],
                'hit': p['winner'] == winner,
                'signed_error_mib': p['peak'] - measured,
                'absolute_error_mib': abs(p['peak'] - measured)}

    source_path = root / 'evidence/archives/part3_2026_12/path_d_g4_modern.zip'
    rows = []
    with ZipFile(source_path) as archive:
        assert archive.testzip() is None
        hashes = json.loads(archive.read('sha256.json'))
        for member, digest in hashes.items():
            assert hashlib.sha256(archive.read(member)).hexdigest() == digest, member
        protocol = json.loads(archive.read('protocol.json'))
        script = root / 'scripts/part3_g4_modern_prospective.py'
        expected_hash = protocol['scripts'][script.name]
        assert hashlib.sha256(script.read_bytes()).hexdigest() == expected_hash
        offsets = protocol['offsets']
        jobs = [j for j in protocol['jobs']['g4'] if j['mode'] == 'prospective_test']
        for j in jobs:
            result = json.loads(archive.read(j['id'] + '.json'))['result']
            assert result['status'] == 'ok'
            observed = {s: x['peak_allocated_MiB'] for s, x in result['stages'].items()}
            measured = max(observed.values())
            winner = max(observed, key=observed.get)
            assert measured == result['peak_allocated_MiB']
            iv = j['model'] in pm.INTERNVL_MODELS
            m = (pm.INTERNVL_MODELS if iv else sm.MODELS)[j['model']]
            predictions = predict(j, offsets)
            for label in original:
                assert predictions[label] == j['components'][label], (j['id'], label)
            scores = {variant: {mode: score(p, measured, winner) for mode,p in modes.items()}
                      for variant,modes in predictions.items()}
            for label in original:
                for mode in ('raw', 'cal'):
                    for key in ('hit', 'absolute_error_mib'):
                        assert scores[label][mode][key] == result['scores'][label][mode][key]
            location = result['stages']['chunk_prefill']['location']
            matches = [c for c in result['chunks'] if c[:3] == location]
            assert len(matches) == 1
            chunk = matches[0]
            q = (chunk[2] - chunk[1]) * (256 if iv else 196)
            k = max(chunk[3])
            # Historical scalar (lock_paper_numbers.py) adds visual-logit bytes.
            # 4.57.1 eliminated the FP32 upcast, leaving 2 bytes per logit.
            visual_rows = (256 if iv else 196) * j['frames'] if j['arm'] == 'native' else 1
            vis_bytes = 2 * m.vocab * visual_rows
            simple = {
                'w_kb': (m.weights + m.kv * j['budget']) / sm.MIB,
                'w_kb_vis': (m.weights + m.kv * j['budget'] + vis_bytes) / sm.MIB,
                'w_kp0b': (m.weights + m.kv * (j['prefix'] + j['budget'])) / sm.MIB,
                'w_kp0b_vis': (m.weights + m.kv * (j['prefix'] + j['budget']) + vis_bytes) / sm.MIB,
            }
            rows.append({
                'id': j['id'], 'sample': j['sample'], 'model': j['model'],
                'arm': j['arm'], 'budget': j['budget'], 'frames': j['frames'], 'prefix': j['prefix'],
                'family': 'InternVL3' if iv else 'OneVision', 'dtype': result['dtype'],
                'weights_bytes': m.weights, 'receipt_deduped_param_bytes': result.get('deduped_param_bytes'),
                'kappa_bytes_per_slot': m.kv, 'visual_logit_rows': visual_rows, 'visual_logit_bytes': vis_bytes,
                'measured_peak_mib': measured, 'measured_winner': winner, 'measured_stages_mib': observed,
                'predictions': predictions, 'scores': scores, 'simple_baseline_predictions_mib': simple,
                'prefill_peak_location': location, 'prefill_peak_k_slots': k, 'prefill_peak_q_slots': q,
            })
    assert len(rows) == 128

    strata = {'all': rows}
    for field in ('family', 'model', 'arm'):
        for value in sorted({row[field] for row in rows}):
            group = [row for row in rows if row[field] == value]
            strata[field + ':' + value] = group
            if field != 'arm':
                for arm in ('all', 'native'):
                    strata[field + ':' + value + '/' + arm] = [r for r in group if r['arm'] == arm]

    def error_metrics(errors):
        return {'n': len(errors), 'median_ae_mib': median(errors),
                'max_ae_mib': max(errors), 'mean_ae_mib': mean(errors)}

    def metrics(subset, variant, mode):
        values = [r['scores'][variant][mode] for r in subset]
        out = error_metrics([v['absolute_error_mib'] for v in values])
        out['hits'] = sum(v['hit'] for v in values)
        out['accuracy'] = out['hits'] / out['n']
        z = 1.959963984540054
        p, n = out['accuracy'], out['n']
        center = (p + z*z/(2*n))/(1+z*z/n)
        half = z * sqrt(p*(1-p)/n + z*z/(4*n*n))/(1+z*z/n)
        out['wilson_95'] = [max(0, center-half), min(1, center+half)]
        return out

    factorial = {stratum: {variant: {mode: metrics(group, variant, mode) for mode in ('raw', 'cal')}
                            for variant in variants} for stratum, group in strata.items()}
    baselines = {stratum: {label: error_metrics([abs(r['simple_baseline_predictions_mib'][label] - r['measured_peak_mib'])
                                                 for r in group]) for label in rows[0]['simple_baseline_predictions_mib']}
                 for stratum, group in strata.items()}

    configurations = {}
    for row in rows:
        config = f"{row['model']}/{row['arm']}/{row['budget']}"
        configurations.setdefault(config, []).append(row)
    assert len(configurations) == 16 and all(len(group) == 8 for group in configurations.values())
    distinct = {}
    for variant in variants:
        distinct[variant] = {}
        for mode in ('raw', 'cal'):
            details = {c: {'hits': sum(r['scores'][variant][mode]['hit'] for r in group),
                           'n': len(group)} for c, group in configurations.items()}
            distinct[variant][mode] = {'n_configs': len(details),
                'all_cells_correct_configs': sum(v['hits'] == v['n'] for v in details.values()),
                'majority_correct_configs': sum(v['hits'] > v['n']/2 for v in details.values()),
                'cell_hits': sum(v['hits'] for v in details.values()), 'cell_count': len(rows), 'configs': details}

    misses = []
    masks = {}
    for row in rows:
        pred = row['predictions']['full_4571']['cal']['stages']
        meas = row['measured_stages_mib']
        cp, vt = 'chunk_prefill', 'vision_tower'
        if not row['scores']['full_4571']['cal']['hit']:
            misses.append({'id': row['id'], 'measured_vt_mib': meas[vt], 'predicted_vt_mib': pred[vt],
                           'vt_residual_pred_minus_meas_mib': pred[vt] - meas[vt],
                           'measured_cp_mib': meas[cp], 'predicted_cp_mib': pred[cp],
                           'cp_residual_pred_minus_meas_mib': pred[cp] - meas[cp],
                           'measured_cp_minus_vt_mib': meas[cp]-meas[vt],
                           'predicted_cp_minus_vt_mib': pred[cp]-pred[vt],
                           'gap_residual_pred_minus_meas_mib': (pred[cp]-pred[vt])-(meas[cp]-meas[vt])})
        if row['budget'] == 16000 and row['arm'] == 'all':
            q, k = row['prefill_peak_q_slots'], row['prefill_peak_k_slots']
            mask_raw, mask_aligned = 2*q*(k+1)/sm.MIB, 16*q*ceil((k+1)/8)/sm.MIB
            masks.setdefault(row['model'], []).append({'id': row['id'], 'q': q, 'k': k,
                'mask_2q_kplus1_mib': mask_raw, 'mask_16q_aligned_mib': mask_aligned,
                'cp_residual_pred_minus_meas_mib': pred[cp]-meas[cp],
                'cp_residual_plus_mask_mib': pred[cp]-meas[cp]+mask_aligned})
    assert len(misses) == 8
    mask_summary = {model: {'q': sorted({r['q'] for r in group}), 'k': sorted({r['k'] for r in group}),
        **{key: median(r[key] for r in group) for key in ('mask_2q_kplus1_mib', 'mask_16q_aligned_mib',
            'cp_residual_pred_minus_meas_mib', 'cp_residual_plus_mask_mib')}, 'rows': group}
        for model,group in masks.items()}

    # Track ties explicitly since all eight content replications may have identical maxima.
    def extremum(subset, variant, mode):
        maxerr = max(r['scores'][variant][mode]['absolute_error_mib'] for r in subset)
        matches = []
        for r in subset:
            p = r['predictions'][variant][mode]
            v = r['scores'][variant][mode]
            if v['absolute_error_mib'] == maxerr:
                s = p['winner']
                matches.append({'id': r['id'], 'family': r['family'], 'predicted_stage': s,
                                'measured_peak_mib': r['measured_peak_mib'],
                                'predicted_peak_mib': p['peak'], 'signed_error_mib': v['signed_error_mib'],
                                'applied_delta_s_mib': p['stages'][s] - r['predictions'][variant]['raw']['stages'][s],
                                'frozen_calibration_delta_s_mib': 0 if r['family'] == 'InternVL3' else offsets[s]})
        return {'max_ae_mib': maxerr, 'cells': matches}

    max_audit = {}
    for stratum, group in strata.items():
        max_audit[stratum] = {}
        for variant in original:
            raw, cal = (extremum(group, variant, mode) for mode in ('raw', 'cal'))
            identical = raw['max_ae_mib'] == cal['max_ae_mib']
            max_audit[stratum][variant] = {'raw': raw, 'cal': cal, 'equal_exact': identical,
                'equal_rounded_2dp': round(raw['max_ae_mib'], 2) == round(cal['max_ae_mib'], 2),
                'common_max_cells': sorted({r['id'] for r in raw['cells']} & {r['id'] for r in cal['cells']}),
                'zero_delta_iv3_cal_max': all(r['family'] == 'InternVL3' and r['applied_delta_s_mib'] == 0
                                             for r in cal['cells'])}
    exact_equal_rows = [(s,v) for s, group in max_audit.items() for v, vals in group.items() if vals['equal_exact']]
    max_equality = {'strata_count': len(strata), 'original_variant_count': len(original),
        'comparisons': len(strata)*len(original), 'equal_exact_count': len(exact_equal_rows),
        'equal_rounded_2dp_count': sum(vals['equal_rounded_2dp'] for g in max_audit.values() for vals in g.values()),
        'equal_exact_and_zero_delta_iv3_count': sum(max_audit[s][v]['zero_delta_iv3_cal_max'] for s,v in exact_equal_rows),
        'by_variant': {v: sum(max_audit[s][v]['equal_exact'] for s in strata) for v in original},
        'details': max_audit}
    return {'archive': str(source_path.relative_to(root)).replace('\\', '/'),
            'frozen_predictor_sha256': expected_hash, 'verified_original_predictions': len(rows)*len(original)*2,
            'offsets_mib': offsets, 'n': len(rows), 'components': {k: sorted(v) for k,v in variants.items()},
            'factorial_metrics': factorial,
            'simple_baseline_definition': 'W and kappa from frozen models; modern visual logits = 2*V*n where n=F*tokens_per_frame for native and 1 for all. W+kappa*B and W+kappa*B+vis are requested; p0-inclusive sensitivity follows the historical scalar definition. Peak-only, stage N/A. No inherited legacy scalar intercept because the requested formulas are raw.',
            'simple_baselines': baselines, 'full_cal_stage_misses': misses, 'mask_term_hypothesis': mask_summary,
            'max_error_equality': max_equality, 'distinct_configuration_accuracy': distinct,
            'configuration_pass_rule': 'All eight replicates in a model/arm/budget config must be hits; majority-correct count also provided.',
            'rows': rows}


def c3_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def c3_assets(root):
    sys.path.insert(0, str(root / 'scripts'))
    import streaming_memory_model as sm
    base = c3_json(root / 'paper/numbers_lock.json')
    archive_root = root / 'evidence/archives'
    with zipfile.ZipFile(archive_root / 'part3_2026_12/path_d_30_faketensor.zip') as z:
        protocol = json.loads(z.read('protocol.json'))
        cpu = json.loads(z.read('cpu.json'))['result']
    return sm, base, archive_root, protocol['jobs']['cpu'], cpu


def c3_confusion(rows, prediction, capacity, distinct=False):
    unique = {}
    for row in rows:
        key = (row['cell'], row['target_capacity_gib'])
        if distinct and key in unique:
            previous = unique[key]
            assert previous['status'] == row['status'], (key, 'inconsistent repeats')
            assert previous[prediction] == row[prediction]
        unique[key if distinct else row['run_id']] = row
    table = {'EXCEEDS': {'OOM': 0, 'OK': 0}, 'BOUNDARY_ABSTAIN': {'OOM': 0, 'OK': 0}}
    for row in unique.values():
        flag = 'EXCEEDS' if row[prediction] > row[capacity] else 'BOUNDARY_ABSTAIN'
        table[flag][row['status'].upper()] += 1
    tp, fp = table['EXCEEDS'].values()
    fn, tn = table['BOUNDARY_ABSTAIN'].values()
    n = tp + fp + fn + tn
    return {'n': n, 'table': table, 'precision': tp / (tp + fp) if tp + fp else None,
            'recall': tp / (tp + fn) if tp + fn else None,
            'abstain_rate': (fn + tn) / n if n else None}


def c3_confusion_sets(rows, predictions):
    return {pred: {cap: {allocator: {'pairs': c3_confusion(sub, pred, cap),
                                      'distinct_configs': c3_confusion(sub, pred, cap, True)}
                          for allocator in ('default', 'expandable_segments:True')
                          for sub in [[r for r in rows if r['allocator_conf'] == allocator and r[pred] is not None]]}
                   for cap in ('target_pool_cap_mib', 'effective_usable_cap_mib')}
            for pred in predictions}


def c3_upper_stages(sm, job, q_max):
    # Monotone maxima of legacy stage equations. At CP entry physical <= prefix+B
    # and logical <= max(31745,prefix+B). An over-budget chunk compacts when
    # logical-1 > 31744. QA restores its input state. Old/new capacity <= P.
    m = sm.MODELS[job['model']]
    logits, capture, shared = sm.ARMS[job['arm']]
    copies = 1 if shared else m.layers
    f = job['frames']
    c = job['prefix'] + job['budget']
    q = 196 * f
    capacity = max(32768, max(31745, c) + max(q, q_max + 16))
    d, dh, v = m.hidden, m.dim, m.vocab
    positions = lambda n: 8*m.layers*n
    base = m.weights + 4*dh*copies*capacity + 2*m.layers*dh + 8*729
    def forward(c, q, overhead, n):
        k = c+q
        raw_mask = 2*q*(k+1) if q > 1 and c else 0
        mask = 16*q*math.ceil((k+1)/8) if raw_mask else 0
        attention = 4*q*d+4*k*d+mask
        mlp = 4*q*d+6*q*m.mlp+mask
        projection = 6*v*n
        transient = max(attention, mlp, projection, raw_mask+mask)
        if capacity > 32768:
            transient = max(transient, attention+20*dh*capacity)
        return base+overhead+transient
    x = 2*f*3*384**2
    a = 2*f*729*1152
    mlp = 2*f*729*4304
    y = 2*q*d
    z = 2*f*729*d
    k = c+q
    entry = base+positions(c)+m.kv*c+x
    out = {
        'vision_tower': entry+max((0 if capture else 25)*a+2*a+2*mlp,(2 if capture else 28)*a),
        'projector_pool': entry+(1 if capture else 28)*a+max(2*z,z+y),
        'chunk_prefill': forward(c,q,positions(c)+x+y+m.kv*(c+k),1 if logits else q),
        'compression': base+m.kv*(k+c)+2*positions(k)+2*positions(c)+2*c*(d+12*dh+3*m.kv_heads*dh),
        'qa_prefill': forward(c,q_max,positions(c+q_max)+8*q_max+2*q_max*d+m.kv*(2*c+q_max),q_max),
        'qa_decode': max(forward(c+q_max+step,1,positions(c+q_max+step+1)+8+2*d+m.kv*(c+2*(c+q_max+step)+1)+4*v*(q_max if step==0 else 1),1) for step in range(16))
    }
    return {s: out[s]/sm.MIB for s in sm.STAGES}


def c3_peak_metrics(rows, pred_key, truth_key='measured', winner_key=None):
    errors = [r[pred_key]-r[truth_key] for r in rows if r.get(truth_key) is not None]
    out = {'n': len(errors), 'median_abs_error_mib': statistics.median(map(abs, errors)),
           'max_abs_error_mib': max(map(abs,errors)), 'median_signed_error_mib': statistics.median(errors),
           'underestimates': sum(x<0 for x in errors), 'overestimates_or_equal': sum(x>=0 for x in errors)}
    if winner_key is not None:
        out['stage_hits'] = sum(r[winner_key]==r['measured_stage'] for r in rows)
    return out


def c3_annotation_stats(root, archive_root, jobs, expected_annotation_hash, sm):
    path = root / 'data/streamingbench/streamingbench_realtime.json'
    actual_hash = hashlib.sha256(path.read_bytes().replace(b'\r\n',b'\n')).hexdigest()
    assert actual_hash == expected_annotation_hash
    annotations = c3_json(path)
    by_id = {int(re.search(r'sample_(\d+)_',r['video_path'])[1]): r['conversations'] for r in annotations}
    missing = sorted(set(range(1,501))-by_id.keys())
    exact_lengths = {}
    for job in jobs:
        n = job['sample']
        times = [q['end_time'] for q in by_id[n]]
        if times == [t for t,_ in job['schedule']]:
            lengths = [q for _,q in job['schedule']]
            if n in exact_lengths:
                assert exact_lengths[n] == lengths
            exact_lengths[n] = lengths
    for folder in ('streaming-memory-32g-2026-12-11','streaming-memory-completion-32g-2026-12-11'):
        for path2 in sorted((archive_root/folder).glob('*prepared*.json')):
            for model, clips in c3_json(path2)['models'].items():
                for n, j in clips.items():
                    n = int(n)
                    if n not in by_id or [q['end_time'] for q in by_id[n]] != [t for t,_ in j['schedule']]:
                        continue
                    lengths = [q for _,q in j['schedule']]
                    if n in exact_lengths:
                        assert exact_lengths[n] == lengths
                    exact_lengths[n] = lengths
    lengths = [q for lens in exact_lengths.values() for q in lens]
    questions = [q for clip in by_id.values() for q in clip]
    def describe(vals):
        return {'n':len(vals), 'min': min(vals), 'median':statistics.median(vals), 'max':max(vals), 'mean':statistics.mean(vals)}
    return {'annotation_sha256':actual_hash, 'clips':len(by_id),'questions':len(questions),
            'questions_per_clip':dict(sorted(Counter(len(v) for v in by_id.values()).items())),
            'missing_sample_ids':missing,'six_question_sample_ids':sorted(n for n,v in by_id.items() if len(v)==6),
            'exact_archived_token_lengths':describe(lengths), 'exact_tokenized_clips':len(exact_lengths),
            'tokenized_question_lengths_by_clip':dict(sorted(exact_lengths.items())),
            'unavailable_tokenized_clips':len(by_id)-len(exact_lengths),
            'unavailable_tokenized_questions':len(questions)-len(lengths),
            'full_prompt_character_lengths':describe([len(sm.prompt_text(q)) for q in questions]),
            'full_prompt_whitespace_word_lengths':describe([len(sm.prompt_text(q).split()) for q in questions]),
            'limitation':'Frozen legacy job schedules supply exact tokenizer counts for this subset. The registered tokenizer artifact is absent from locked archives and the local cache, so exact full-population token counts are unavailable under the locked-evidence-only constraint. Character/word lengths use the frozen prompt template on all annotations.'}


def c3_regression(sm, jobs, cpu, archive_root):
    import numpy as np
    feature_names = ['W_mib','B','F','sigma_log','sigma_cap','J','Q_max','saturation']
    def features(j):
        model = sm.MODELS[j['model']]
        log,cap,share=sm.ARMS[j['arm']]
        saturated = 196*math.ceil(max(t for t,_ in j['schedule'])/2)>=j['budget']
        return [model.weights/sm.MIB,j['budget'],j['frames'],int(log),int(cap),1 if share else model.layers,max(q for _,q in j['schedule']),int(saturated)]
    train = jobs[:5]
    test = jobs[5:]
    x = np.array([features(j) for j in train], dtype=float)
    xt = np.array([features(j) for j in test], dtype=float)
    center = x.mean(axis=0)
    scale = x.std(axis=0)
    constant = (scale == 0)
    scale[constant] = 1
    x = (x-center)/scale
    xt = (xt-center)/scale
    xt[:,constant] = 0
    with zipfile.ZipFile(archive_root/'streaming-memory-32g-2026-12-11/run.zip') as z:
        ys = []
        for j in train:
            r = json.loads(z.read(f"run/cells/{j['cell']}/attribution/worker.json"))
            lean = json.loads(z.read(f"run/cells/{j['cell']}/lean/worker.json"))
            ys.append([lean['peak_allocated_MiB']] + [r['stages'][s]['peak_allocated_MiB'] for s in sm.STAGES])
    y = np.array(ys)
    target_mean = y.mean(axis=0)
    truth = {r['cell']: r['measured'] for r in cpu['analytical']['cells']}
    result = {}
    for name, alpha in [('linear',0),('ridge',1)]:
        coef = np.linalg.lstsq(x, y-target_mean, rcond=None)[0] if alpha == 0 else np.linalg.solve(x.T@x+alpha*np.eye(x.shape[1]),x.T@(y-target_mean))
        preds = xt@coef+target_mean
        records = []
        for j, prediction in zip(test,preds):
            cell = j['cell']
            stages = dict(zip(sm.STAGES,[float(v) for v in prediction[1:]]))
            pstage = max(stages,key=stages.get)
            records.append({'cell':cell,'measured':truth[cell],'features':features(j),'direct_peak_prediction_mib':float(prediction[0]),'stagewise_peak_prediction_mib':stages[pstage], 'stage_prediction':pstage,'predicted_stages_mib':stages})
        result[name] = {'alpha':alpha,'training_mean':target_mean.tolist(), 'coefficient_matrix':coef.tolist(), 'records':records}
    return {'feature_names':feature_names,'training_cells':[j['cell'] for j in train], 'training_features': [features(j) for j in train], 'training_targets':ys, 'target_names':['lean_peak',*sm.STAGES], 'constant_features':[name for name,b in zip(feature_names,constant) if b], 'feature_center':center.tolist(), 'feature_scale':scale.tolist(), 'rank_centered':int(np.linalg.matrix_rank(x)), 'models':result,'protocol':'Independent OLS minimum-norm and ridge alpha=1 with intercept; center/standardize using only five anchors; fit lean peak and all six attribution stages; constant features receive zero slope. Saturation from total ingested frames. W,B,F,Q_max,saturation are constant at calibration, so scale/budget/schedule extrapolation is unidentifiable.'}


def analyze_c3(root: Path):
    sm,base,archive_root,jobs,cpu=c3_assets(root)
    offsets=base['merged']['calibration_offsets_mib']
    c2_jobs=jobs[35:]
    assert len(c2_jobs)==72
    c2_path=archive_root/'path-c-v3-2026-12-18/path_c2_untargeted.zip'
    with zipfile.ZipFile(c2_path) as z:
        c2_truth={r['cell']:r for r in json.loads(z.read('c2/summary.json'))['rows'] if not r['cell'].startswith('ctrl')}
    assert len(c2_truth)==72 and set(c2_truth)=={j['cell'] for j in c2_jobs}
    g3_path=archive_root/'part3_2026_12/path_d_g3_profiler.zip'
    with zipfile.ZipFile(g3_path) as z:
        g3_protocol=json.loads(z.read('protocol.json'))['jobs']['g3']
        g3_rows={j['cell']:json.loads(z.read(j['id']+'.json'))['result'] for j in g3_protocol}
    all_rows=[]
    c3_path=archive_root/'path-c-v3-2026-12-18/path_c3_oom.zip'
    with zipfile.ZipFile(c3_path) as z:
        c3_rows=json.loads(z.read('c3/summary.json'))['rows']
        for r in c3_rows:
            job=json.loads(z.read(f"c3/{r['run_id']}/job.json"))
            cell=sm.Cell(*(job[k] for k in ('sample','model','frames','budget','arm')))
            prediction=sm.prediction(cell,job['schedule'],job['prefix'],offsets)
            full=prediction['predicted_peak_MiB']
            assert math.isclose(full,r['cal_peak_mib'],abs_tol=.01)
            assert (full>r['target_pool_cap_mib'])==(job['decision']=='EXCEEDS')
            upper=c3_upper_stages(sm,job,max(q for _,q in job['schedule']))
            upper_raw=max(upper.values())
            upper_cal=max(upper[s]+offsets[s] for s in sm.STAGES)
            exact=sm.stage_bytes(cell,job['schedule'],job['prefix'])
            assert all(upper[s]>=exact[s]/sm.MIB for s in sm.STAGES)
            g3=g3_rows.get(r['cell'],{})
            all_rows.append({**r,'decision_archived':job['decision'],'full_analytical_cal_mib':full,'scalar_cal_mib':(sm.MODELS[job['model']].weights + sm.MODELS[job['model']].kv * job['budget']) / sm.MIB + offsets['naive'], 'scalar_with_prefix_cal_mib':prediction['naive_baseline_MiB'],'g3_probe_mib':g3.get('peak_mib') if g3.get('status')=='ok' else None,'upper_raw_mib':upper_raw,'upper_cal_mib':upper_cal,'upper_stages_raw_mib':upper,'Q_max':max(q for _,q in job['schedule']), 'measured_32g_allocated_mib':job.get('measured_32g_allocated_mib')})
    assert len(all_rows)==34
    envelope_c2=[]
    for job in c2_jobs:
        r=c2_truth[job['cell']]
        upper=c3_upper_stages(sm,job,max(q for _,q in job['schedule']))
        assert all(upper[s]>=job['raw']['stages'][s] for s in sm.STAGES)
        calibrated={s:upper[s]+offsets[s] for s in sm.STAGES}
        envelope_c2.append({'cell':job['cell'],'measured':r['measured_peak_mib'],'measured_stage':r['measured_stage'],'raw_upper_mib':max(upper.values()),'cal_upper_mib':max(calibrated.values()),'cal_upper_stage':max(calibrated,key=calibrated.get),'raw_upper_stages_mib':upper,'Q_max':max(q for _,q in job['schedule'])})
    historical=c3_json(root/'results/faketensor_schedule_aware.json')
    history={r['cell']:r['measured_stage'] for group in ('sweep','extra') for r in historical[group]['cells']}
    stage_truth={**history,**{k:r['measured_stage'] for k,r in c2_truth.items()}}
    regression=c3_regression(sm,jobs,cpu,archive_root)
    for model in regression['models'].values():
        for r in model['records']:
            r['measured_stage']=stage_truth[r['cell']]
        for name, rows in [('C2',model['records'][30:]),('benchmark_102',model['records'])]:
            model[name]={'direct_peak':c3_peak_metrics(rows,'direct_peak_prediction_mib'),'stagewise_peak':c3_peak_metrics(rows,'stagewise_peak_prediction_mib',winner_key='stage_prediction')}
    return {'c3_confusion':{'decision_rule':'EXCEEDS iff predicted peak strictly exceeds named threshold; otherwise BOUNDARY_ABSTAIN. Observed OOM in an abstention cell is not a safe-decision error. Distinct configs require repeat agreement. Precision is OOM/flags; recall is flags/OOM. G3 includes only successful measured probes.', 'scalar_offset_mib':offsets['naive'], 'scalar_definition':'Requested scalar W + kappa*B + delta_base; historical scalar includes p0, reported separately.', 'cohorts':c3_confusion_sets(all_rows,['full_analytical_cal_mib','scalar_cal_mib','scalar_with_prefix_cal_mib','g3_probe_mib','upper_raw_mib','upper_cal_mib']),'rows':all_rows,'g3_overlap_distinct_cells':sorted({r['cell'] for r in all_rows if r['g3_probe_mib'] is not None})},
            'schedule_free_envelope':{'protocol':'Substitute full prefix+B context, full visual chunks, factual per-clip maximum prompt length as an oracle bound; allow simultaneous peak terms and compaction; establish conservative legacy rotary capacity via max logical threshold or B plus largest query. Every stage is asserted >= exact schedule raw prediction; test empirical coverage separately. Online application must supply an a priori prompt length limit; a factual maximum available only retrospectively is not a deployable unknown-schedule bound.', 'C2_raw':c3_peak_metrics(envelope_c2,'raw_upper_mib'),'C2_calibrated':c3_peak_metrics(envelope_c2,'cal_upper_mib',winner_key='cal_upper_stage'),'C2_rows':envelope_c2,'C3_32g_measured_pairs':{k:c3_peak_metrics([r for r in all_rows if r['allocator_conf']=='default'],k,'measured_32g_allocated_mib') for k in ('upper_raw_mib','upper_cal_mib')}},
            'annotations':c3_annotation_stats(root,archive_root,jobs,base['sources']['annotations']['sha256'],sm),'anchor_regression':regression}


def run_local_timing(root: Path):
    sm,base,archive_root,jobs,cpu=c3_assets(root)
    historical=c3_json(root/'results/faketensor_schedule_aware.json')
    ref=[r for group in ('sweep','extra') for r in historical[group]['cells']]
    timings=jobs[5:35]
    assert [j['cell'] for j in timings]==[r['cell'] for r in ref]
    offsets=base['merged']['calibration_offsets_mib']
    cells=[sm.Cell(*(j[k] for k in ('sample','model','frames','budget','arm'))) for j in timings]
    repeats=[]
    per_cell_times=[]
    for rep in range(7):
        values=[]
        bulk_start=time.perf_counter_ns()
        for cell, j in zip(cells,timings):
            start=time.perf_counter_ns()
            sm.prediction(cell,j['schedule'],j['prefix'],offsets)
            values.append(time.perf_counter_ns()-start)
        repeats.append((time.perf_counter_ns()-bulk_start)/1e9)
        per_cell_times.append(values)
    historic_s=sum(r['standalone_memo_ms'] for r in ref)/1000
    median_s=statistics.median(repeats)
    return {'status':'completed','local_platform':platform.platform(),'processor':platform.processor(),'machine':platform.machine(),'logical_cores':os.cpu_count(),'python':platform.python_version(), 'historical_machine_label':'AMD64 12-core CPU (supplementary.tex); exact CPU model/host identifier unavailable in historical FakeTensor results.', 'historical_versions':historical['versions'],'machine_match_verified':False,'historical_standalone_fake_total_s':historic_s,'cells':[j['cell'] for j in timings], 'analytical_batch_wall_s_repeats':repeats,'local_median_batch_wall_s':median_s,'median_per_cell_wall_ms': [statistics.median(v)/1e6 for v in zip(*per_cell_times)],'cross_run_speedup_ratio_historical_fake_over_local_analytical':historic_s/median_s, 'protocol':'Seven uncached sequential batches of exactly 30 Supp Table X jobs; imports, file reads and Cell construction excluded; includes calibrated prediction; hardware match unverified so ratio is descriptive cross-run only.'}

def audit_table(lines, headers, rows):
    def cell(value):
        return str(value).replace("|", r"\|").replace("\n", " ")
    lines.extend(["| " + " | ".join(map(cell, headers)) + " |",
                  "| " + " | ".join("---" for _ in headers) + " |"])
    lines.extend("| " + " | ".join(map(cell, row)) + " |" for row in rows)
    lines.append("")


def percent(value):
    return "N/A" if value is None else f"{100*value:.2f}%"


def render_closure_report(payload):
    c2, g4, c3, ledger = (payload[k] for k in ("c2", "g4", "c3", "ledgers"))
    timing = payload["local_timing_observation"]
    lines = [
        "# Four-audit CPU closure — 2026-12-22", "",
        "[VERIFIED] All analyses reuse frozen archives, equations and calibration. The alternatives are retrospective CPU sensitivity analyses; no GPU run, fitted correction to the frozen estimator, or paper edit was performed. Full per-cell predictions, schedules, fit coefficients, extrema, receipts and source digests are in [audit_closure_lock.json](../../paper/paper_tcsvt/audit_closure_lock.json).",
        "", "## 1. Rotary-growth transient sensitivity", "",
        "Each calibrated result uses the original Clip-453 offsets. Suppression removes only the Gamma branch for shared J=1, preserving rotary-capacity growth and all other terms.", ""
    ]
    audit_table(lines, ["Schedule", "Gamma hits", "Equal-clip", "MedAE", "MaxAE",
                        "Suppressed hits", "Equal-clip", "MedAE", "MaxAE"],
        [(key, f"{a['hits']}/{a['n']}", percent(a["equal_clip_accuracy"]), f"{a['medae_mib']:.2f}", f"{a['maxae_mib']:.2f}",
          f"{b['hits']}/{b['n']}", percent(b["equal_clip_accuracy"]), f"{b['medae_mib']:.2f}", f"{b['maxae_mib']:.2f}")
         for key in ("aware","blind_end","uniform","factual_relocation","saturated")
         for a,b in [(c2["gamma_ablation"]["gamma_enabled"][key],c2["gamma_ablation"]["gamma_suppressed_j1"][key])]])
    audit_table(lines, ["Low margin [0,10) cohort", "Enabled", "Suppressed", "Enabled / suppressed MedAE"],
        [(key, f"{a['hits']}/{a['n']}", f"{b['hits']}/{b['n']}", f"{a['medae_mib']:.2f} / {b['medae_mib']:.2f}")
         for key in ("fixed_original_membership","recomputed_membership")
         for a,b in [(c2["low_margin_bin"]["gamma_enabled"][key],c2["low_margin_bin"]["gamma_suppressed_j1"][key])]])
    lines.extend(["### Paired 24-clip inference", "", "10,000 seeded cluster-bootstrap resamples; stratified by duration, with unstratified sensitivity retained in the lock.", ""])
    def ci_text(bounds):
        return f"[{100*bounds[0]:+.2f}, {100*bounds[1]:+.2f}] pp"
    audit_table(lines, ["Gamma", "Nonzero clips", "Sign / permutation p", "Equal-clip diff (95% CI)", "Cell-level diff (95% CI)", "McNemar p"],
        [(key, d["nonzero_clips"], f"{d['sign_p']:.5f} / {d['permutation_p']:.5f}",
          f"{100*d['equal_clip_accuracy_difference']:+.2f} pp {ci_text(d['duration_stratified_bootstrap']['equal_clip_ci95'])}",
          f"{100*d['cell_accuracy_difference']:+.2f} pp {ci_text(d['duration_stratified_bootstrap']['cell_level_ci95'])}", f"{d['mcnemar_exact_p']:.5f}")
         for key,d in c2["paired_schedule_aware_vs_blind"].items()])
    lines.extend(["### Requested clip diagnostics", ""])
    audit_table(lines, ["Cell","Measured stage","CP bump aware / collapse (MiB)","Aware CP−VT enabled / suppressed","Aware enabled → suppressed","Collapse enabled → suppressed"],
        [(cell,d["measured_stage"],f"{d['cp_bump_aware_mib']:.5f} / {d['cp_bump_blind_mib']:.5f}",
          " / ".join(f"{d[k]['aware']['stages_mib']['chunk_prefill']-d[k]['aware']['stages_mib']['vision_tower']:+.5f}" for k in ("gamma_enabled","gamma_suppressed_j1")),
          " → ".join(f"{d[k]['aware']['winner']} ({'hit' if d[k]['aware']['hit'] else 'miss'})" for k in ("gamma_enabled","gamma_suppressed_j1")),
          " → ".join(f"{d[k]['blind_end']['winner']} ({'hit' if d[k]['blind_end']['hit'] else 'miss'})" for k in ("gamma_enabled","gamma_suppressed_j1")))
         for cell,d in c2["special_cells"].items()])
    arithmetic = c2["rotary_arithmetic"]
    growth = arithmetic["113-0.5b-f8-kv4000-all"]["blind_cp_growth_events"][0]
    gp = arithmetic["g1"]
    event = gp["pair"]["time322-344"]["cp_peak_terms"]
    lines.extend([
        "### Exact rotary arithmetic", "",
        f"- [VERIFIED] Clip 113/333 collapse: P=32,768, P'=32,941, q=1,568, k=5,581, d_h=64. Scratch = 64(16×32,941+4×32,768) = {growth['scratch_bytes']:,} B. MLP−attention = {growth['buffers_bytes']['mlp']-growth['buffers_bytes']['attention']:,} B. Gamma−R(new) = {growth['Gamma_minus_R_bytes']:,} B = {growth['Gamma_minus_R_mib']:.9f} MiB; persistent increment 4×64×173 = {growth['persistent_delta_bytes']:,} B. Total jump = {arithmetic['113-0.5b-f8-kv4000-all']['persistent_plus_transient_mib']:.9f} MiB. The manuscript's 15.64 value is a truncated display; direct two-decimal rounding is 15.65.",
        f"- [VERIFIED] G1 timing: P'=33,137, P=32,768. Scratch = {event['scratch_bytes']:,} B; MLP−attention = {event['buffers_bytes']['mlp']-event['buffers_bytes']['attention']:,} B. Gamma−R(new) = {event['Gamma_minus_R_bytes']:,} B, persistent increment 4×64×369 = {event['persistent_delta_bytes']:,} B. Total predicted difference = {gp['predicted_difference_mib']:.9f} MiB. With Gamma suppressed, {gp['suppressed_difference_mib']:.9f} MiB.",
        f"- [VERIFIED] Measured difference {gp['measured_difference_mib']:.11f} MiB = {gp['measured_delta_bytes']:,} B, arithmetically equivalent to 4×64×174 rows. Observed CP rotary capacity difference is {gp['observed_cp_rope_capacity_difference_rows']} rows, whose table-size delta is {gp['persistent_delta_observed_table_shape_mib']:.9f} MiB. The measured difference cannot be identified uniquely as the persistent table delta from these receipts.",
        "", "## 2. G4 factorial and residual decomposition", "",
        f"[VERIFIED] {g4['verified_original_predictions']:,} original prediction variants reproduced from the archived protocol and matched receipt scores. Factorial switches reuse the same locked stage equation; no additional calibration. Each table cell is hits/n; MedAE/MaxAE in MiB.", ""
    ])
    groups = ("all","arm:all","arm:native","model:0.5b","model:1b","model:7b","model:8b")
    variants = tuple(g4["components"])
    for mode in ("raw","cal"):
        lines.extend([f"### {mode.capitalize()} ablations", ""])
        audit_table(lines, ["Variant", *groups],
            [(variant,*[f"{s['hits']}/{s['n']}; {s['median_ae_mib']:.2f}/{s['max_ae_mib']:.2f}"
             for group in groups for s in [g4["factorial_metrics"][group][variant][mode]]]) for variant in variants])
    lines.extend(["### Modern scalar peak-only baselines", "", g4["simple_baseline_definition"], ""])
    audit_table(lines, ["Scope","W+κB MedAE/MaxAE","W+κB+vis MedAE/MaxAE"],
        [(group,*[f"{g4['simple_baselines'][group][k]['median_ae_mib']:.2f}/{g4['simple_baselines'][group][k]['max_ae_mib']:.2f}"
                  for k in ("w_kb","w_kb_vis")]) for group in groups])
    lines.extend(["### Full-model eight misses", "", "Residual = predicted minus measured. Gap error = CP residual minus VT residual.", ""])
    audit_table(lines, ["Cell","Meas VT","Pred VT","VT residual","Meas CP","Pred CP","CP residual","Gap error"],
        [(r["id"],*[f"{r[k]:.5f}" for k in ("measured_vt_mib","predicted_vt_mib","vt_residual_pred_minus_meas_mib",
                                              "measured_cp_mib","predicted_cp_mib","cp_residual_pred_minus_meas_mib","gap_residual_pred_minus_meas_mib")])
         for r in g4["full_cal_stage_misses"]])
    lines.extend(["### 16K mask hypothesis", "", "[HYPOTHESIS] Aligned masks explain much of the residual magnitude. This is a numerical hypothesis; no modern runtime tracing or causal verification of the missing term was performed.", ""])
    audit_table(lines, ["Model","q","k","2q(k+1) MiB","16q ceil((k+1)/8) MiB","Measured CP residual","Residual + aligned mask"],
        [(k,",".join(map(str,r["q"])),",".join(map(str,r["k"])),*[f"{r[x]:.5f}" for x in ("mask_2q_kplus1_mib","mask_16q_aligned_mib","cp_residual_pred_minus_meas_mib","cp_residual_plus_mask_mib")])
          for k,r in g4["mask_term_hypothesis"].items()])
    eq = g4["max_error_equality"]
    lines.extend([f"### Maximum-error identity", "",
                  f"[VERIFIED] The requested 21/23 premise does not reproduce. There are {eq['strata_count']} strata and {eq['original_variant_count']} original variants, giving {eq['comparisons']} comparisons; {eq['equal_exact_count']} are exactly equal ({eq['equal_rounded_2dp_count']} at two decimals). All {eq['equal_exact_and_zero_delta_iv3_count']} exact identities have a zero-offset InternVL3 calibrated maximum. The lock supplies the exact maximum cells, ties, winners and applied offsets for every variant/stratum.",
                  ""])
    audit_table(lines, ["Variant","Equal extrema / strata"],[(v,f"{n}/{eq['strata_count']}") for v,n in eq["by_variant"].items()])
    audit_table(lines, ["Full stratum","Raw max cell(s)","Cal max cell(s)","Cal max applied δ_s (MiB)"],
        [(s,", ".join(r["id"] for r in d["full_4571"]["raw"]["cells"]),", ".join(r["id"] for r in d["full_4571"]["cal"]["cells"]),
          ", ".join(f"{r['applied_delta_s_mib']:.6f}" for r in d["full_4571"]["cal"]["cells"])) for s,d in eq["details"].items()])
    lines.extend(["## 3. Configuration accuracy and error decomposition", "", "### C2 scale and subarm counts", ""])
    audit_table(lines, ["Model","Hits","MedAE","MaxAE"],
        [(k,f"{r['hits']}/{r['n']}",f"{r['medae_mib']:.4f}",f"{r['maxae_mib']:.4f}") for k,r in c2["per_scale"].items()])
    audit_table(lines, ["Subarm","Cells","Distinct raw peaks","Distinct calibrated peaks"],
        [(k,r["n"],r["distinct_raw_predicted_peaks"],r["distinct_cal_predicted_peaks"]) for k,r in c2["distinct_peaks_by_subarm"].items()])
    audit_table(lines, ["C2 miss","Predicted stage","Measured stage","Predicted margin (MiB)","Measured winner–runner up (MiB)"],
        [(r["cell"],r["predicted_stage"],r["measured_stage"],f"{r['predicted_margin_mib']:.5f}",f"{r['measured_stage_gap_mib']:.5f}") for r in c2["misses"]])
    labels = ("Heuristic","Clip-245 lookup","Schedule-blind","Ours Raw","Ours Cal")
    audit_table(lines, ["Calibrated margin",*labels],
        [(k,*[f"{c2['baseline_margin_bins'][k]['hits'][x]}/{c2['baseline_margin_bins'][k]['n']}" for x in labels])
          for k in ("[0,10)","[10,25)","[25,50)",">=50")])
    outlier = c2["uniform_outlier"]
    loco = c2["loco_verification"]
    lines.extend([f"- [VERIFIED] Uniform outlier {outlier['cell']}: original schedule {outlier['original_schedule']} becomes {outlier['uniform_schedule']}. Peak visual chunk shrinks from q={outlier['aware_peak_terms']['q']} to q={outlier['uniform_peak_terms']['q']}; FP16+FP32 projection drops {outlier['projection_drop_bytes']:,} B while overhead increases {outlier['uniform_overhead_increase_bytes']:,} B. Predicted peak falls {outlier['aware_minus_uniform_peak_mib']:.6f} MiB. Exact absolute error {outlier['uniform']['error_mib']:.6f} MiB; with displayed measured peak {outlier['error_using_displayed_meas_mib']:.6f} MiB (982.24).",
                  f"- [VERIFIED] LOCO overall MedAE {loco['overall_loco_medae_mib']:.4f} MiB; frozen calibrated unsaturated MedAE {loco['unsaturated_frozen_cal_job_medae_mib']:.4f} MiB. Both round to 3.72. Unsaturated LOCO is a different cohort/statistic ({loco['unsaturated_loco_medae_mib']:.4f} MiB).",
                  "", "### G4 distinct configurations", "", g4["configuration_pass_rule"], ""])
    audit_table(lines, ["Variant","Raw cell hits","Raw config passes","Cal cell hits","Cal config passes"],
        [(k,f"{r['raw']['cell_hits']}/128",f"{r['raw']['all_cells_correct_configs']}/16",
          f"{r['cal']['cell_hits']}/128",f"{r['cal']['all_cells_correct_configs']}/16") for k,r in g4["distinct_configuration_accuracy"].items()])
    lines.extend(["## 4. Threshold screening and schedule-free bounds", "",
                  "Entries are flagged OOM / flagged OK / abstained OOM / abstained OK. Precision, recall and abstention are conditional on the observed allocator and named ceiling. A boundary abstention makes no safe-fit claim. The requested scalar uses W+κB+δ_base; the prefix-inclusive historical scalar is shown separately.", ""])
    cohorts = c3["c3_confusion"]["cohorts"]
    for scope in ("pairs","distinct_configs"):
        lines.extend([f"### {scope.replace('_',' ').capitalize()}", ""])
        rows=[]
        for predictor, caps in cohorts.items():
            for cap, allocators in caps.items():
                for allocator, values in allocators.items():
                    r=values[scope];t=r["table"]
                    rows.append((predictor, "pool" if cap=="target_pool_cap_mib" else "usable", allocator,r["n"],
                                 f"{t['EXCEEDS']['OOM']}/{t['EXCEEDS']['OK']}/{t['BOUNDARY_ABSTAIN']['OOM']}/{t['BOUNDARY_ABSTAIN']['OK']}",
                                 percent(r["precision"]),percent(r["recall"]),percent(r["abstain_rate"])))
        audit_table(lines,["Predictor","Ceiling","Allocator","n","2×2","Precision","Recall","Abstain"],rows)
    env = c3["schedule_free_envelope"]
    lines.extend(["### Schedule-free envelope", "",env["protocol"], "",
                  f" G3 overlap: {', '.join(c3['c3_confusion']['g3_overlap_distinct_cells'])}.", ""])
    audit_table(lines,["Cohort","Empirical coverage","MedAE (MiB)","MaxAE (MiB)","Stage hits"],
        [(k,f"{r['overestimates_or_equal']}/{r['n']}",f"{r['median_abs_error_mib']:.2f}",f"{r['max_abs_error_mib']:.2f}",r.get("stage_hits","N/A"))
         for k,r in [("C2 raw",env["C2_raw"]),("C2 cal",env["C2_calibrated"]),*env["C3_32g_measured_pairs"].items()]])
    ann = c3["annotations"]
    lines.extend([f"[VERIFIED] StreamingBench annotation SHA-256 {ann['annotation_sha256']}. {ann['clips']} clips, {ann['questions']} questions, counts {ann['questions_per_clip']}, missing IDs {ann['missing_sample_ids']}. Exact archived token lengths for {ann['exact_tokenized_clips']} clips: {ann['exact_archived_token_lengths']}. All-annotation character and whitespace counts are recorded separately. {ann['limitation']}", "",
                  "## 5. Anchor regression and local CPU timing", "", c3["anchor_regression"]["protocol"], ""])
    audit_table(lines,["Model","Scope","Direct peak MedAE/MaxAE","Stagewise MedAE/MaxAE","Stage hits"],
        [(name,scope,*[f"{r[k]['median_abs_error_mib']:.2f}/{r[k]['max_abs_error_mib']:.2f}" for k in ("direct_peak","stagewise_peak")],
          f"{r['stagewise_peak']['stage_hits']}/{r['stagewise_peak']['n']}")
         for name,model in c3["anchor_regression"]["models"].items() for scope in ("C2","benchmark_102") for r in [model[scope]]])
    lines.extend([f"[VERIFIED] Local timing observation (seven exact uncached 30-cell batches): {', '.join(f'{v:.9f}' for v in timing['analytical_batch_wall_s_repeats'])} s; median {timing['local_median_batch_wall_s']:.9f} s. Archived standalone FakeTensor total {timing['historical_standalone_fake_total_s']:.4f} s (502.50 s using displayed subtotals). Descriptive ratio {timing['cross_run_speedup_ratio_historical_fake_over_local_analytical']:.1f}×. Local {timing['machine']} / {timing['logical_cores']} logical cores, processor {timing['processor']}; historical host identity cannot be verified. Timing observation is frozen separately from reproducible mathematical data and is not remeasured by --check.", "",
                  "## 6. Missing ledger fields and rounding reconciliation", "",
                  "The complete per-cell fields are stored in the lock. The source tables below include every sweep cell, the 26 author-designated stage results, timing provenance, and rounding decisions.", ""])
    audit_table(lines,["Sweep cell","Raw winner","Raw peak","Cal winner","Applied δ_s","Cal peak"],
        [(r["cell"],r["raw_stage"],f"{r['raw_peak_mib']:.6f}",r["cal_stage"],f"{r['applied_offset_mib']:.6f}",f"{r['cal_peak_mib']:.6f}") for r in ledger["sweep_raw_and_offsets"]])
    audit_table(lines,["C1/C4 cell","Author-designated stage","Measured stage","Hit"],
        [(r["cell"],r["author_designated_stage"],r["measured_stage"],r["hit"]) for r in ledger["c1_c4_author_designated_stage"]])
    snap = ledger["prefix_and_snapshot"]
    lines.extend([f"- [VERIFIED] 72 calibrated C2 margins recovered from archived jobs (plus exact-precision replay in C2 section). C4 jobs use prefix 14. G4 uses {snap['g4_prefixes']}; {snap['arithmetic']}. {snap['limitation']}",
                  f"- [VERIFIED] Original frozen guard: {ledger['frozen_guard']['member']}; raw log SHA-256 {ledger['frozen_guard']['sha256']}. Traceback and completion receipt are preserved in lock.",
                  f"- [VERIFIED] Five anchor labels: {', '.join(r['arm'] for r in ledger['anchor']['arms'])}. Logits step contribution {ledger['anchor']['logits16_share_of_native_to_all_reduction_pct']:.8f}% = 69.8% of the ordered savings. 50K HERMES pruning peak {ledger['anchor']['pruning_bar']['peak_allocated_mib']:.8f} MiB / 1024 = {ledger['anchor']['pruning_bar']['gib']:.8f} GiB (11.71).",
                  f"- [VERIFIED] Pinned CPU revision {ledger['cpu']['versions']['revision']}; {ledger['cpu']['environment']['cpu']}, {ledger['cpu']['environment']['threads']} threads. Exact fake offsets in lock: {ledger['cpu']['fake_offsets']}.", ""])
    audit_table(lines,["Model","G4 snapshot revision","Config SHA-256"],
        [(k,r["revision"],r["config_sha256"]) for k,rows in snap["g4_revisions_and_config_sha256"].items() for r in rows])
    audit_table(lines,["Archive","CRC files","SHA-256 payloads","Receipts"],
        [*( (k,r["crc"],r["internal_sha256"],r["receipts"]) for k,r in ledger["cpu"]["archive_counts"].items()),
         ("Total",*[ledger["cpu"]["totals"][k] for k in ("crc","internal_sha256","receipts")])])
    audit_table(lines,["Timing","Analytical (s)","Fake (s)","Speedup exact inputs"],
        [(k,ledger["cpu"]["timing"]["analytical"]["six_decimal_seconds"][k],ledger["cpu"]["timing"]["fake"]["six_decimal_seconds"][k],f"{ledger['cpu']['speedups'][k]:.6f}×") for k in ("cold","batch","warm")])
    d = ledger["definitions"]
    lines.extend(["### Exact definitions", "", f"- G1/G4 selection: {d['selection_exact']} G1 {d['g1_ids']}; G4 {d['g4_ids']}.",
                  f"- G1 null rule: {d['g1_null_rule']} Saturated observed {d['g1_null_observed']['saturated']}; constant-Q {d['g1_null_observed']['constant_q']}. All 72 explicit schedules, raw/calibrated winners, elapsed times and EOS observations are in the lock.",
                  f"- Heuristic: {d['heuristic']}", f"- Clip-245 lookup: {d['clip245_lookup']}", f"- Allocator subclass: {d['abstain_reserved_above_cap']}",
                  f"- Development trace: {d['hidden_state_definition']}", f"- EOS: {d['eos']}", ""])
    audit_table(lines,["G1 family","Contrast","n","Min / median / mean / max elapsed delta (s)"],
        [(family,k,r["n"]," / ".join(f"{r[x]:.6f}" for x in ("min","median","mean","max"))) for family,group in d["g1_wall_delta_seconds"].items() for k,r in group.items()])
    rr=ledger["rounding"]
    lines.extend(["### Single-source rounding", "",
                  "Use full-precision receipt values before reducing or rounding in future generated tables. Published locks retain their original values.", ""])
    audit_table(lines,["Audit discrepancy","Exact source(s)","Reason"],
        [("51.77 / 51.78",f"{rr['51.77/51.78']['c2_original']['error']:.9f} / {rr['51.77/51.78']['part3_rounded_reference']['error']:.9f}",rr["51.77/51.78"]["reason"]),
         *[(k,f"{rr[k]['archive_exact']:.9f} / {rr[k]['part3']:.9f}",rr[k]["reason"]) for k in ("66.86/66.85","49.47/49.46")],
         ("57.80 / 57.81",f"{rr['57.80/57.81']['rounded_endpoints']:.9f} / {rr['57.80/57.81']['exact']:.9f}",rr["57.80/57.81"]["reason"]),
         ("9.24 / 9.25",f"{loco['saturated_frozen_cal_job_medae_mib']:.9f} / {loco['median_of_display_rounded_cell_errors_mib']['saturated']:.9f}",rr["9.24/9.25_and_3.72/3.71"]["reason"]),
         ("3.72 / 3.71",f"{loco['unsaturated_frozen_cal_job_medae_mib']:.9f} / {loco['median_of_display_rounded_cell_errors_mib']['unsaturated']:.9f}",rr["9.24/9.25_and_3.72/3.71"]["reason"]),
         ("696.6 / 696.41",f"C4 {rr['696.6/696.41']['historical_C4']['cp_residual_meas_minus_adj_mib']} / G4 {rr['696.6/696.41']['prospective_G4']['residual_pred_minus_meas']:.9f}",rr["696.6/696.41"]["reason"])])
    audit_table(lines,["Table XXIV cell","Original meas","Archived ref","Probe AE original / archived","Analytical AE original / archived"],
        [(r["cell"],f"{r['original_lean_mib']:.6f}",f"{r['archived_reference_mib']:.2f}",
          f"{r['original_probe_ae']:.6f}/{r['archive_probe_ae']:.6f}",f"{r['original_analytical_ae']:.6f}/{r['archive_analytical_ae']:.6f}")
         for r in rr["Table XXIV"]])
    lines.extend(["## Verification and open boundaries", "",
                  "[VERIFIED] Rebuild with `python -B paper/paper_tcsvt/scripts/build_audit_closure.py --check`. The check recomputes all deterministic content and the report, validating the preserved local timing observation without claiming exact repeatability of elapsed seconds.",
                  "", "[HYPOTHESIS] Gamma suppression and factorial alternatives are post-hoc. The G4 missing prefill lifetime and the frozen RoPE guard causes remain unresolved. Full-population token lengths and C4 resolved config/revision cannot be established from the immutable inputs. Next gate: inspect these CPU results before Commit 26 supplementary and Commit 27 main-paper revisions.", ""])
    return "\n".join(lines)


def build_closure(root):
    inputs = [
        "paper/numbers_lock.json", "paper/paper_tcsvt/path_c_numbers_lock.json",
        "paper/paper_tcsvt/part3_numbers_lock.json", "docs/part3_preregistration.json",
        "data/streamingbench/streamingbench_realtime.json", "results/faketensor_schedule_aware.json",
        "scripts/streaming_memory_model.py", "scripts/part3_g4_modern_prospective.py",
        "scripts/part3_g1_timing_causality.py", "scripts/validate_path_c_evidence.py",
        "scripts/path_c_modern_runtime.py", "scripts/streaming_memory_worker.py",
        "paper/paper_tcsvt/scripts/run_part2a_analyses.py",
        "evidence/archives/streaming-memory-32g-2026-12-11/prepared.json",
        "evidence/archives/streaming-memory-32g-2026-12-11/run.zip",
        "evidence/archives/streaming-memory-completion-32g-2026-12-11/completion_run.zip"
    ]
    for dirname in ("path-c-v3-2026-12-18", "part3_2026_12", "path-b-32g-2026-12-13"):
        inputs.extend(path.relative_to(root).as_posix() for path in
                      sorted((root / "evidence/archives" / dirname).glob("*.zip")))
    inputs.extend(("scripts/path_c_memory_models.py", "scripts/path_c_common.py",
                   "scripts/path_c_c4_worker.py", "inference/llavaov_hermes.py"))
    return {"schema_version": 1,
            "input_sha256": {name: closure_digest((root/name).read_bytes()) for name in inputs},
            "c2": analyze_c2(root), "g4": analyze_g4(root), "c3": analyze_c3(root), "ledgers": analyze_ledgers(root)}


def verify_timing_observation(observation):
    values = observation["analytical_batch_wall_s_repeats"]
    assert observation["status"] == "completed" and len(values) == 7 and all(v > 0 for v in values)
    assert len(observation["cells"]) == len(set(observation["cells"])) == 30
    archived = closure_json(ROOT/"results/faketensor_schedule_aware.json")
    reference = [r for group in ("sweep","extra") for r in archived[group]["cells"]]
    assert observation["cells"] == [r["cell"] for r in reference]
    assert observation["historical_standalone_fake_total_s"] == sum(r["standalone_memo_ms"] for r in reference)/1000
    assert observation["local_median_batch_wall_s"] == statistics.median(values)
    assert observation["cross_run_speedup_ratio_historical_fake_over_local_analytical"] == (
        observation["historical_standalone_fake_total_s"]/observation["local_median_batch_wall_s"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Verify lock and report without writing or re-timing")
    parser.add_argument("--refresh-timing", action="store_true", help="Record a new local wall-clock observation")
    args = parser.parse_args()
    if args.check and args.refresh_timing:
        parser.error("--check is read-only")
    existing = closure_json(LOCK_PATH) if LOCK_PATH.exists() else None
    if args.check and existing is None:
        parser.error("Audit closure lock does not exist")
    payload = build_closure(ROOT)
    payload["local_timing_observation"] = (existing["local_timing_observation"]
        if existing and not args.refresh_timing else run_local_timing(ROOT))
    verify_timing_observation(payload["local_timing_observation"])
    # Round-trip JSON makes key sorting independent of implementation order for the report.
    serialized = json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False) + "\n"
    report = render_closure_report(json.loads(serialized))
    if args.check:
        assert LOCK_PATH.read_text(encoding="utf-8") == serialized, "Audit closure lock differs"
        assert REPORT_PATH.read_text(encoding="utf-8") == report, "Audit closure report differs"
        print("Audit closure lock and deterministic report verified")
    else:
        LOCK_PATH.write_text(serialized,encoding="utf-8")
        REPORT_PATH.write_text(report,encoding="utf-8")
        print(f"Wrote {LOCK_PATH.name} and {REPORT_PATH.name}")
    print("C2 Gamma enabled/suppressed:",*[r["aware"]["hits"] for r in payload["c2"]["gamma_ablation"].values()])
    print("G4 original predictions verified:",payload["g4"]["verified_original_predictions"])
    print("Claims and evidence limitations documented in report.")


if __name__ == "__main__":
    main()
