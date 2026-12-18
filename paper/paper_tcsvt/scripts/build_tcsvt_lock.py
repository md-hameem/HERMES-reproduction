"""Build and verify the unified IEEE TCSVT numbers lock from frozen archives."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import pathlib
import statistics
import sys
import zipfile
from types import SimpleNamespace

ROOT = pathlib.Path(__file__).resolve().parents[3]
SCRIPTS_DIR = ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import path_c_memory_models as pcm
import streaming_memory_model as smm

MIB = 2**20
TCSVT_DIR = pathlib.Path(__file__).resolve().parents[1]
OUT_LOCK = TCSVT_DIR / "path_c_numbers_lock.json"

ARCHIVES = {
    "c1": ROOT / "evidence/archives/path-c-v3-2026-12-18/path_c1_modern_rope.zip",
    "c2": ROOT / "evidence/archives/path-c-v3-2026-12-18/path_c2_untargeted.zip",
    "c3": ROOT / "evidence/archives/path-c-v3-2026-12-18/path_c3_oom.zip",
    "c4": ROOT / "evidence/archives/path-c-v3-2026-12-18/path_c4_internvl.zip",
}
BASE_LOCK_PATH = ROOT / "paper/numbers_lock.json"
FAKETENSOR_SA_PATH = ROOT / "results/faketensor_schedule_aware.json"
STAGES = ("vision_tower", "projector_pool", "chunk_prefill", "compression", "qa_prefill", "qa_decode")


def sha256_file(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def wilson_95(hits: int, total: int) -> list[float]:
    if total == 0:
        return [0.0, 0.0]
    z = 1.959963984540054
    p = hits / total
    denom = 1.0 + z * z / total
    center = (p + z * z / (2.0 * total)) / denom
    half = z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * total)) / total) / denom
    return [round(max(0.0, center - half), 4), round(min(1.0, center + half), 4)]


def read_zip_json(zp: pathlib.Path, member: str) -> dict:
    with zipfile.ZipFile(zp) as zf:
        return json.loads(zf.read(member))


def extract_attr_map(zp: pathlib.Path) -> dict[str, dict]:
    out = {}
    with zipfile.ZipFile(zp) as zf:
        for name in sorted(zf.namelist()):
            if "attribution" in name and name.endswith("attempt1.json"):
                d = json.loads(zf.read(name))
                if d.get("status") == "ok" and "stages" in d:
                    out[d["cell"]] = d
    return out


def compute_post_hoc_457(
    summary_rows: list[dict],
    matrix_path: pathlib.Path,
    zp: pathlib.Path,
    model_specs: dict,
    is_c1: bool,
) -> dict:
    plan_cells = {c["cell"]: c for c in json.loads(matrix_path.read_text(encoding="utf-8"))["cells"]}
    attr_map = extract_attr_map(zp)
    tpf = 196 if is_c1 else 256
    rows_out = []
    abs_errs = []
    hits = 0

    for r in summary_rows:
        cell = r["cell"]
        c = plan_cells[cell]
        attr = attr_map[cell]
        spec = model_specs[c["model"]]
        kappa = 2 * spec.layers * spec.kv_heads * spec.dim * 2

        st_base = dict(c["stages_dynamic_raw_mib"] if is_c1 else c["stages_raw_mib"])
        st_meas = {s: round(attr["stages"][s]["peak_allocated_MiB"], 2) for s in STAGES}

        chunks = attr["chunks"]
        prev_phys_max = max(ch[3][0] - (ch[2] - ch[1]) * tpf for ch in chunks)
        max_ret = max(ch[4][0] for ch in chunks)
        max_pre_comp = max(ch[3][0] for ch in chunks)
        phys_for_qa = chunks[-1][4][0]
        q_vis = c["frames"] * tpf

        st_adj = dict(st_base)
        logit_cast_delta = (4 * spec.vocab * q_vis) / MIB if c["arm"] == "native" else 0.0
        cp_kv_delta = (kappa * prev_phys_max) / MIB
        comp_kv_delta = (kappa * max_ret) / MIB if max_pre_comp > max_ret else 0.0
        qp_kv_delta = (kappa * phys_for_qa) / MIB
        qd_kv_delta = (2 * kappa * phys_for_qa) / MIB

        st_adj["chunk_prefill"] -= logit_cast_delta + cp_kv_delta
        st_adj["compression"] -= comp_kv_delta
        st_adj["qa_prefill"] -= qp_kv_delta
        st_adj["qa_decode"] -= qd_kv_delta

        pred_stage = max(st_adj, key=st_adj.get)
        pred_mib = round(st_adj[pred_stage], 2)
        meas_mib = round(r["measured_peak_mib"], 2)
        meas_stage = r["measured_stage"]
        hit = pred_stage == meas_stage
        hits += int(hit)
        signed_err = round(pred_mib - meas_mib, 2)
        abs_errs.append(abs(signed_err))

        rows_out.append({
            "cell": cell,
            "model": c["model"],
            "frames": c["frames"],
            "budget": c["budget"],
            "arm": c["arm"],
            "measured_peak_mib": meas_mib,
            "measured_stage": meas_stage,
            "naive_raw_pred_mib": r["raw_pred_mib"],
            "naive_raw_pred_stage": r["raw_pred_stage"],
            "adj_pred_mib": pred_mib,
            "adj_pred_stage": pred_stage,
            "adj_signed_err_mib": signed_err,
            "adj_abs_err_mib": round(abs(signed_err), 2),
            "stage_match": hit,
            "deltas_removed_mib": {
                "fp32_logit_cast_4qV": round(logit_cast_delta, 2),
                "chunk_prefill_tuple_kv": round(cp_kv_delta, 2),
                "qa_decode_2kB_tuple_kv": round(qd_kv_delta, 2),
            },
            "remaining_stage_residuals_meas_minus_adj_mib": {
                s: round(st_meas[s] - st_adj[s], 2) for s in STAGES
            },
            "stages_measured_mib": st_meas,
            "stages_adj_mib": {s: round(st_adj[s], 2) for s in STAGES},
        })

    kv_high_cp = [
        {
            "cell": x["cell"],
            "cp_residual_meas_minus_adj_mib": x["remaining_stage_residuals_meas_minus_adj_mib"]["chunk_prefill"],
            "qd_residual_meas_minus_adj_mib": x["remaining_stage_residuals_meas_minus_adj_mib"]["qa_decode"],
        }
        for x in rows_out
        if x["budget"] >= 16000
    ]
    return {
        "fitted_parameters": 0,
        "protocol_note": "Strictly post-hoc zero-parameter lifecycle-diff accounting: removes only 4*q*V FP32 logit cast (native chunk_prefill) and legacy tuple-KV duplication (-kappa*physical in chunk_prefill/compression/qa_prefill, -2*kappa*physical in qa_decode).",
        "stage_acc": f"{hits}/{len(rows_out)}",
        "stage_wilson95": wilson_95(hits, len(rows_out)),
        "median_abs_err_mib": round(statistics.median(abs_errs), 2),
        "max_abs_err_mib": round(max(abs_errs), 2),
        "high_kv_unmodeled_residuals": kv_high_cp,
        "rows": rows_out,
    }


def extract_cos_cached_forensics(zp: pathlib.Path) -> list[dict]:
    records = []
    with zipfile.ZipFile(zp) as zf:
        for name in sorted(zf.namelist()):
            if name.endswith("attempt1.json"):
                d = json.loads(zf.read(name))
                if d.get("status") == "guard" and "guard_forensics" in d:
                    gf = d["guard_forensics"]
                    records.append({
                        "job_id": d["id"],
                        "cell": d["cell"],
                        "guard_error": d.get("guard_error"),
                        "mismatch_count": gf.get("mismatch_count"),
                        "first_mismatch": gf.get("first"),
                        "retry_attempt2_status": json.loads(
                            zf.read(name.replace("attempt1.json", "attempt2.json"))
                        ).get("status"),
                    })
    return records


def extract_c2_details(zp: pathlib.Path, cal_offs: dict[str, float]) -> tuple[dict, list[dict]]:
    c2_sum = read_zip_json(zp, "c2/summary.json")
    c2_man = read_zip_json(zp, "c2/manifest.json")
    # Build per-cell stage predictions from path_c2_matrix.json
    matrix = json.loads((SCRIPTS_DIR / "path_c2_matrix.json").read_text(encoding="utf-8"))
    unseen_meta = {c["cell"]: c for c in matrix.get("cells", [])}
    ctrl_meta = {c["cell"]: c for c in matrix.get("controlled_schedule_flips", [])}
    attr_map = extract_attr_map(zp)

    enriched_rows = []
    for r in c2_sum["rows"]:
        cell = r["cell"]
        meta = unseen_meta.get(cell) or ctrl_meta.get(cell) or {}
        row = dict(r)
        if meta:
            for k in ("stratum", "duration_s", "is_saturated", "max_retained_slots", "cal_margin_mib", "raw_margin_mib"):
                if k in meta:
                    row[k] = meta[k]
        if cell in attr_map:
            row["stages_measured_mib"] = {
                s: round(attr_map[cell]["stages"][s]["peak_allocated_MiB"], 2) for s in STAGES
            }
        enriched_rows.append(row)

    # Common calibrated-margin bins for both raw and cal (eliminates bin-denominator mismatch)
    c2_unseen_rows = [r for r in enriched_rows if not r["cell"].startswith("ctrl")]
    common_bins = {}
    for lo, hi, lbl in ((0.0, 10.0, "[0, 10)"), (10.0, 25.0, "[10, 25)"), (25.0, 50.0, "[25, 50)"), (50.0, 1e18, ">= 50")):
        sub = [r for r in c2_unseen_rows if lo <= r.get("cal_margin_mib", 0.0) < hi]
        rh = sum(1 for r in sub if r["raw_pred_stage"] == r["measured_stage"])
        ch = sum(1 for r in sub if r["cal_pred_stage"] == r["measured_stage"])
        r_errs = [r["raw_abs_err_mib"] for r in sub]
        c_errs = [r["cal_abs_err_mib"] for r in sub]
        common_bins[lbl] = {
            "n": len(sub),
            "raw_stage_acc": f"{rh}/{len(sub)}",
            "raw_pct": round(100.0 * rh / len(sub), 1) if sub else 0.0,
            "raw_wilson95": wilson_95(rh, len(sub)),
            "raw_median_abs_err_mib": round(statistics.median(r_errs), 2) if r_errs else 0.0,
            "cal_stage_acc": f"{ch}/{len(sub)}",
            "cal_pct": round(100.0 * ch / len(sub), 1) if sub else 0.0,
            "cal_wilson95": wilson_95(ch, len(sub)),
            "cal_median_abs_err_mib": round(statistics.median(c_errs), 2) if c_errs else 0.0,
        }

    # Exact schedule parameters for the 2 paired flips (4 endpoints)
    flip_details = []
    with zipfile.ZipFile(zp) as zf:
        for ctrl_id in ("c2-ctrl1-245-0.5b-f16-kv16000-all-cp", "c2-ctrl1-245-0.5b-f16-kv16000-all-qd",
                        "c2-ctrl2-408-0.5b-f16-kv16000-all-cp", "c2-ctrl2-408-0.5b-f16-kv16000-all-qd"):
            jb = json.loads(zf.read(f"c2/{ctrl_id}-attribution/job.json"))
            at = json.loads(zf.read(f"c2/{ctrl_id}-attribution/attempt1.json"))
            chs = at["chunks"]
            flip_details.append({
                "cell": jb["cell"],
                "sample": jb["sample"],
                "schedule_cutoffs_s": [int(round(t)) for t, _ in jb["schedule"]],
                "prompt_q": int(jb["schedule"][0][1]),
                "num_questions": len(jb["schedule"]),
                "chunks": len(chs),
                "final_chunk_frames": int(chs[-1][2] - chs[-1][1]),
                "peak_kv_slots": int(max(ch[4][0] for ch in chs)),
            })

    # Schedule-blind ablation (M01): identical total duration/frames & prompt lengths Q_k,
    # collapsing all questions to t_max so frame ingestion runs uninterrupted mid-stream.
    sb_hits = 0
    sb_errs = []
    sb_clip_hits: dict[int, list[int]] = {}
    sb_clip_errs: dict[int, list[float]] = {}
    aw_clip_hits: dict[int, list[int]] = {}
    sa_only = 0
    sb_only = 0
    with zipfile.ZipFile(zp) as zf:
        for r in c2_unseen_rows:
            jb = json.loads(zf.read(f"c2/c2-{r['cell']}-attribution/job.json"))
            t_max = max(float(t) for t, _ in jb["schedule"])
            blind_sched = [(t_max, int(q)) for _, q in jb["schedule"]]
            ns = SimpleNamespace(
                model=jb["model"],
                frames=int(jb["frames"]),
                budget=int(jb["budget"]),
                arm=jb["arm"],
            )
            st_bytes = smm.stage_bytes(ns, blind_sched, int(jb["prefix"]))
            st_cal = {s: st_bytes[s] / MIB + cal_offs[s] for s in STAGES}
            pred_stage = max(STAGES, key=lambda s: st_cal[s])
            pred_peak = st_cal[pred_stage]
            hit = pred_stage == r["measured_stage"]
            aw_hit = r["cal_pred_stage"] == r["measured_stage"]
            err = abs(pred_peak - r["measured_peak_mib"])
            sb_hits += int(hit)
            sb_errs.append(err)
            if aw_hit and not hit:
                sa_only += 1
            elif not aw_hit and hit:
                sb_only += 1
            smp = int(jb["sample"])
            sb_clip_hits.setdefault(smp, []).append(int(hit))
            aw_clip_hits.setdefault(smp, []).append(int(aw_hit))
            sb_clip_errs.setdefault(smp, []).append(err)

    disc = sa_only + sb_only
    if disc > 0:
        lo_k = min(sa_only, sb_only)
        mcnemar_p = min(1.0, 2.0 * sum(math.comb(disc, k) for k in range(lo_k + 1)) / (2.0**disc))
    else:
        mcnemar_p = 1.0
    sb_equal_clip_acc = statistics.mean(sum(v) / len(v) for v in sb_clip_hits.values())
    aw_equal_clip_acc = statistics.mean(sum(v) / len(v) for v in aw_clip_hits.values())

    summary_clean = {k: v for k, v in c2_sum.items() if k != "rows"}
    summary_clean["margin_bins_raw_on_cal_bins"] = common_bins
    summary_clean["schedule_blind_ablation"] = {
        "protocol_note": "Exact CPU replay collapsing all question cutoffs to clip duration t_max while preserving total frames, model, F, B, arm, Q_k, and frozen Clip-453 offsets.",
        "n": len(c2_unseen_rows),
        "cal_stage_acc": f"{sb_hits}/{len(c2_unseen_rows)}",
        "cal_pct": round(100.0 * sb_hits / len(c2_unseen_rows), 1),
        "cal_wilson95": wilson_95(sb_hits, len(c2_unseen_rows)),
        "cal_median_abs_err_mib": round(statistics.median(sb_errs), 2),
        "cal_max_abs_err_mib": round(max(sb_errs), 2),
        "equal_clip_stage_acc_pct": round(100.0 * sb_equal_clip_acc, 2),
        "aware_equal_clip_stage_acc_pct": round(100.0 * aw_equal_clip_acc, 2),
        "clip_acc_delta_pp": round(100.0 * (aw_equal_clip_acc - sb_equal_clip_acc), 2),
        "equal_clip_median_err_mib": round(statistics.median(statistics.median(v) for v in sb_clip_errs.values()), 2),
        "mcnemar_aware_only": sa_only,
        "mcnemar_blind_only": sb_only,
        "mcnemar_exact_p": round(mcnemar_p, 5),
    }
    summary_clean["controlled_flip_details"] = flip_details
    summary_clean["manifest_python"] = c2_man.get("python")
    summary_clean["cos_cached_forensics"] = extract_cos_cached_forensics(zp)
    summary_clean["rows"] = enriched_rows
    return summary_clean, enriched_rows


def extract_c3_details(zp: pathlib.Path) -> dict:
    c3_sum = read_zip_json(zp, "c3/summary.json")
    c3_man = read_zip_json(zp, "c3/manifest.json")
    enriched_rows = []
    with zipfile.ZipFile(zp) as zf:
        for r in c3_sum["rows"]:
            row = dict(r)
            jb = json.loads(zf.read(f"c3/{r['run_id']}/job.json"))
            row["decision"] = jb.get("decision")
            row["in_abstain_res_above_cap"] = bool(
                jb.get("decision") == "ABSTAIN"
                and jb.get("measured_32g_reserved_mib") is not None
                and jb["measured_32g_reserved_mib"] > jb["target_capacity_mib"]
            )
            enriched_rows.append(row)

    # Group into 17 matched (cell, cap, repeat) pairs & classify cohort explicitly
    pair_map = {}
    for r in enriched_rows:
        pk = (r["target_capacity_gib"], r["cell"], r["repeat"])
        pair_map.setdefault(pk, {})[r["allocator_conf"]] = r
    pair_cohorts = {}
    for pk, grp in pair_map.items():
        d_row, e_row = grp["default"], grp["expandable_segments:True"]
        if d_row["decision"] == "EXCEEDS":
            cohort = "EXCEEDS"
        elif d_row["status"] == "ok" and e_row["status"] == "ok":
            cohort = "BOTH-OK"
        elif d_row["status"] == "oom" and e_row["status"] == "ok":
            cohort = "FRAG-RESCUE"
        else:
            cohort = "NEAR-CAP-OOM"
        pair_cohorts[pk] = cohort
    for r in enriched_rows:
        r["cohort"] = pair_cohorts[(r["target_capacity_gib"], r["cell"], r["repeat"])]

    rows = enriched_rows
    # Verify exact r1/r2 repeat delta
    by_pair = {}
    for r in rows:
        key = (r["cell"], r["target_capacity_gib"], r["allocator_conf"])
        by_pair.setdefault(key, []).append(r)
    repeat_max_alloc_diff = 0.0
    repeat_max_res_diff = 0.0
    repeat_pairs = 0
    for grp in by_pair.values():
        if len(grp) == 2:
            repeat_pairs += 1
            repeat_max_alloc_diff = max(repeat_max_alloc_diff, abs(grp[0]["peak_allocated_mib"] - grp[1]["peak_allocated_mib"]))
            repeat_max_res_diff = max(repeat_max_res_diff, abs(grp[0]["peak_reserved_mib"] - grp[1]["peak_reserved_mib"]))

    def_ra = [r["reserved_to_alloc"] for r in rows if r["allocator_conf"] == "default" and r["status"] == "ok"]
    exp_ra = [r["reserved_to_alloc"] for r in rows if r["allocator_conf"] == "expandable_segments:True" and r["status"] == "ok"]
    ctx_overhead = sorted({r["init_context_overhead_mib"] for r in rows})
    cohort_counts = {}
    for c_name in pair_cohorts.values():
        cohort_counts[c_name] = cohort_counts.get(c_name, 0) + 1
    frag_distinct_configs = len({(pk[0], pk[1]) for pk, c_name in pair_cohorts.items() if c_name == "FRAG-RESCUE"})
    return {
        "summary": {k: v for k, v in c3_sum.items() if k != "rows"},
        "matched_pair_breakdown": {
            "total_pairs": len(pair_cohorts),
            "both_ok_pairs": cohort_counts.get("BOTH-OK", 0),
            "frag_rescue_pairs": cohort_counts.get("FRAG-RESCUE", 0),
            "frag_rescue_distinct_configs": frag_distinct_configs,
            "near_cap_oom_pairs": cohort_counts.get("NEAR-CAP-OOM", 0),
            "exceeds_pairs": cohort_counts.get("EXCEEDS", 0),
            "both_oom_pairs": cohort_counts.get("NEAR-CAP-OOM", 0) + cohort_counts.get("EXCEEDS", 0),
        },
        "manifest_python": c3_man.get("python"),
        "init_context_overhead_mib_observed": ctx_overhead,
        "pool_caps_mib": {"16g": 16384, "24g": 24576},
        "effective_usable_caps_mib": {
            "16g": round(16384 - ctx_overhead[0], 2),
            "24g": round(24576 - ctx_overhead[0], 2),
        },
        "repeat_pairs_count": repeat_pairs,
        "repeat_max_alloc_diff_mib": round(repeat_max_alloc_diff, 4),
        "repeat_max_res_diff_mib": round(repeat_max_res_diff, 4),
        "ok_reserved_to_alloc_range": {
            "default": [round(min(def_ra), 3), round(max(def_ra), 3)] if def_ra else [],
            "expandable_segments": [round(min(exp_ra), 3), round(max(exp_ra), 3)] if exp_ra else [],
        },
        "rows": rows,
    }


def extract_c1_or_c4(zp: pathlib.Path, prefix: str, matrix_path: pathlib.Path, model_specs: dict, is_c1: bool) -> dict:
    s = read_zip_json(zp, f"{prefix}/summary.json")
    man = read_zip_json(zp, f"{prefix}/manifest.json")
    plan_cells = {c["cell"]: c for c in json.loads(matrix_path.read_text(encoding="utf-8"))["cells"]}
    attr_map = extract_attr_map(zp)
    rows = []
    for r in s["rows"]:
        row = dict(r)
        c = plan_cells[r["cell"]]
        row["model"] = c["model"]
        row["frames"] = c["frames"]
        row["budget"] = c["budget"]
        row["arm"] = c["arm"]
        if r["cell"] in attr_map:
            row["stages_measured_mib"] = {
                st: round(attr_map[r["cell"]]["stages"][st]["peak_allocated_MiB"], 2) for st in STAGES
            }
        rows.append(row)
    post_hoc = compute_post_hoc_457(s["rows"], matrix_path, zp, model_specs, is_c1=is_c1)
    return {
        "summary": {k: v for k, v in s.items() if k != "rows"},
        "manifest_python": man.get("python"),
        "rows": rows,
        "post_hoc_457_lifecycle_diff": post_hoc,
    }


def build_payload() -> dict:
    base_lock = json.loads(BASE_LOCK_PATH.read_text(encoding="utf-8"))
    ft_sa = json.loads(FAKETENSOR_SA_PATH.read_text(encoding="utf-8"))
    c3_man = read_zip_json(ARCHIVES["c3"], "c3/manifest.json")
    c1_man = read_zip_json(ARCHIVES["c1"], "c1/manifest.json")

    c2_data, _ = extract_c2_details(ARCHIVES["c2"], base_lock["merged"]["calibration_offsets_mib"])
    c3_data = extract_c3_details(ARCHIVES["c3"])
    c1_data = extract_c1_or_c4(ARCHIVES["c1"], "c1", SCRIPTS_DIR / "path_c1_matrix.json", smm.MODELS, is_c1=True)
    c4_data = extract_c1_or_c4(ARCHIVES["c4"], "c4", SCRIPTS_DIR / "path_c4_matrix.json", pcm.INTERNVL_MODELS, is_c1=False)

    return {
        "schema_version": 1,
        "target_venue": "IEEE Transactions on Circuits and Systems for Video Technology (IEEE TCSVT)",
        "branch": "exp/path-c-v3",
        "provenance": {
            "base_numbers_lock_sha256": sha256_file(BASE_LOCK_PATH),
            "faketensor_schedule_aware_sha256": sha256_file(FAKETENSOR_SA_PATH),
            "archive_sha256": {k: sha256_file(p) for k, p in ARCHIVES.items()},
            "gpu_provenance_c3": c3_man.get("gpu_provenance"),
            "hardware_c3": c3_man.get("hardware"),
            "python_gate0_venv": c3_man.get("python"),
            "python_venv_modern": c1_man.get("python"),
        },
        "baseline_32g": {
            "streamingbench": base_lock["streamingbench"],
            "merged": base_lock["merged"],
            "session_a": base_lock["session_a"],
            "diagnostics": base_lock["diagnostics"],
            "gate0_logits": base_lock["gate0_logits"],
            "gate0_capture": base_lock["gate0_capture"],
            "intervention_evidence": base_lock["intervention_evidence"],
            "handoffs": base_lock["handoffs"],
            "latency_host": base_lock["latency_host"],
            "latency_tower": base_lock["latency_tower"],
            "rope_preregistration": base_lock["rope_preregistration"],
            "faketensor_schedule_aware": {
                "method": ft_sa["method"],
                "versions": ft_sa["versions"],
                "unique_fake_events": ft_sa["unique_fake_events"],
                "offsets_mib": ft_sa["offsets_mib"],
                "sweep_summary": ft_sa["sweep"]["summary"],
                "extra_summary": ft_sa["extra"]["summary"],
            },
        },
        "c2_unseen_generalization": c2_data,
        "c3_oom_allocator": c3_data,
        "c1_modern_runtime": c1_data,
        "c4_internvl": c4_data,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Verify lock matches regenerated JSON.")
    args = parser.parse_args()

    payload = build_payload()
    rendered = json.dumps(payload, indent=2, sort_keys=True) + "\n"

    if args.check:
        if not OUT_LOCK.exists():
            raise SystemExit(f"Missing lock file: {OUT_LOCK}")
        existing = OUT_LOCK.read_text(encoding="utf-8")
        if existing != rendered:
            raise SystemExit(f"Lock drift detected in {OUT_LOCK}; rerun without --check.")
        print(f"TCSVT numbers lock verified ({OUT_LOCK})")
        return

    OUT_LOCK.write_text(rendered, encoding="utf-8")
    print(f"Wrote {OUT_LOCK} ({len(rendered)} bytes)")
    for label, section in (("C1", payload["c1_modern_runtime"]), ("C4", payload["c4_internvl"])):
        ph = section["post_hoc_457_lifecycle_diff"]
        print(
            f"  {label} post-hoc 4.57.1 diff: {ph['stage_acc']} "
            f"(Wilson {ph['stage_wilson95']}), MedAE={ph['median_abs_err_mib']} MiB, MaxAE={ph['max_abs_err_mib']} MiB"
        )


if __name__ == "__main__":
    main()
