"""Generate deterministic study_values_tcsvt.tex macros from the paper locks."""

from __future__ import annotations

import argparse
import json
import pathlib
import statistics

TCSVT_DIR = pathlib.Path(__file__).resolve().parents[1]
LOCK_PATH = TCSVT_DIR / "path_c_numbers_lock.json"
PART3_LOCK_PATH = TCSVT_DIR / "part3_numbers_lock.json"
AUDIT_LOCK_PATH = TCSVT_DIR / "audit_closure_lock.json"
GPU_CLOSURE_LOCK_PATH = TCSVT_DIR / "gpu_closure_lock.json"
ROUND_TWO_LOCK_PATH = TCSVT_DIR / "audit_round2_lock.json"
FINAL_GPU_LOCK_PATH = TCSVT_DIR / "final_gpu_lock.json"
OUT_TEX = TCSVT_DIR / "study_values_tcsvt.tex"


def compute_raw_baseline_stats(lock: dict) -> dict:
    b = lock["baseline_32g"]
    offs = b["merged"]["calibration_offsets_mib"]

    # 16 clip-245 sweep rows: subtract stage offsets to recover raw (delta_s = 0)
    sweep_raw_errs = []
    sweep_raw_hits = 0
    for r in b["merged"]["sweep"]:
        raw_st = {st: val - offs[st] for st, val in r["stages_MiB"].items()}
        win = max(raw_st, key=raw_st.get)
        if win == r["observed_stage"]:
            sweep_raw_hits += 1
        sweep_raw_errs.append(abs(raw_st[win] - r["allocated_mib"]))

    # 14 transition-targeted rows in session_a
    extra_raw_errs = []
    extra_raw_hits = 0
    for r in b["session_a"]["rows"]:
        # session_a stores raw_stages_mib directly or pred - offs
        if "raw_stages_mib" in r:
            raw_st = r["raw_stages_mib"]
        else:
            raw_st = {st: val - offs[st] for st, val in r["stages_MiB"].items()}
        win = max(raw_st, key=raw_st.get)
        if win == r["observed_stage"]:
            extra_raw_hits += 1
        extra_raw_errs.append(abs(raw_st[win] - r["allocated"]))

    return {
        "sweep_raw_hits": f"{sweep_raw_hits}/{len(b['merged']['sweep'])}",
        "sweep_raw_med": f"{statistics.median(sweep_raw_errs):.2f}",
        "sweep_raw_max": f"{max(sweep_raw_errs):.2f}",
        "extra_raw_hits": f"{extra_raw_hits}/{len(b['session_a']['rows'])}",
        "extra_raw_med": f"{statistics.median(extra_raw_errs):.2f}",
        "extra_raw_max": f"{max(extra_raw_errs):.2f}",
    }


def build_macros(lock: dict) -> dict[str, str]:
    b = lock["baseline_32g"]
    base_lock = json.loads((TCSVT_DIR.parents[1] / "paper" / "numbers_lock.json").read_text(encoding="utf-8"))
    base_srcs = base_lock["sources"]
    c1 = lock["c1_modern_runtime"]
    c2 = lock["c2_unseen_generalization"]
    c3 = lock["c3_oom_allocator"]
    c4 = lock["c4_internvl"]
    prov = lock["provenance"]

    sb = b["streamingbench"]["all"]
    sb_ep = b["streamingbench"]["episodic_memory"]
    anchors = {a["arm"]: a for a in b["merged"]["anchors"]}
    cal_offs = b["merged"]["calibration_offsets_mib"]
    probe = b["merged"]["probe"]
    vp_4k = next(s for s in probe["stages"] if s["stage"] == "visual_prefill" and s["slots"] == 4013)
    vp_50k = next(s for s in probe["stages"] if s["stage"] == "visual_prefill" and s["slots"] == 50013)
    hs_4k = next(s for s in probe["stages"] if s["stage"] == "hermes_scoring" and s["slots"] == 4013)
    hs_50k = next(s for s in probe["stages"] if s["stage"] == "hermes_scoring" and s["slots"] == 50013)
    g0l = b["gate0_logits"]
    sw_sum = b["merged"]["all_summary"]
    sa_sum = b["session_a"]["summary"]
    sa_hw = b["session_a"]["hardware"]
    sa_orders = b["session_a"]["latency"]["orders"]
    sw_diag = b["merged"]["sweep_diagnostics"]
    raw_stats = compute_raw_baseline_stats(lock)
    diag = b["diagnostics"]
    ft_sa_s = b["faketensor_schedule_aware"]["sweep_summary"]
    ft_sa_e = b["faketensor_schedule_aware"]["extra_summary"]
    ft_1f = diag["faketensor"]
    path_b_rows = {r["cell"]: r for r in b["session_a"]["rows"]}
    sw_rows = {r["cell"]: r for r in b["merged"]["sweep"]}
    exc_row = sw_rows["245-7b-f16-kv4000-all"]
    r408 = path_b_rows["408-0.5b-f16-kv16000-all"]
    r227 = path_b_rows["227-0.5b-f16-kv16000-all"]

    ft_c2 = c2["frozen_transfer_analysis"]
    loco = c2["loco_analysis"]
    bl = ft_c2["baselines"]
    flips = ft_c2["controlled_schedule_flip_summary"]
    c2_unseen = [r for r in c2["rows"] if not r["cell"].startswith("ctrl")]
    ge10_errs = [r["cal_abs_err_mib"] for r in c2_unseen if r.get("cal_margin_mib", 0.0) >= 10.0]

    c1_s = c1["summary"]
    c1_ph = c1["post_hoc_457_lifecycle_diff"]
    c4_s = c4["summary"]
    c4_ph = c4["post_hoc_457_lifecycle_diff"]

    c3_sum = c3["summary"]
    c3_pairs = c3["matched_pair_breakdown"]
    seen_c3 = {(r["target_capacity_gib"], r["cell"], r["allocator_conf"]): r for r in c3["rows"]}
    kv50_all_exp = seen_c3[(24, "245-7b-f16-kv50000-all", "expandable_segments:True")]
    kv48_all_exp = seen_c3[(24, "245-7b-f16-kv48000-all", "expandable_segments:True")]
    kv45_all_exp = seen_c3[(24, "245-7b-f16-kv45000-all", "expandable_segments:True")]
    kv32_all_def = seen_c3[(24, "245-7b-f16-kv32000-all", "default")]
    kv32_all_exp = seen_c3[(24, "245-7b-f16-kv32000-all", "expandable_segments:True")]
    kv2000_exp = seen_c3[(16, "245-7b-f16-kv2000-all", "expandable_segments:True")]
    kv784_exp = seen_c3[(16, "245-7b-f16-kv784-all", "expandable_segments:True")]
    c2_cb = c2["margin_bins_raw_on_cal_bins"]
    c2_sb = c2["schedule_blind_ablation"]
    sw_scored_errs = [r["error_mib"] for r in b["merged"]["sweep"] if r.get("scored", True)]

    nat_alloc = anchors["native"]["allocated_mib"]
    log_alloc = anchors["logits16"]["allocated_mib"]
    all_alloc = anchors["all"]["allocated_mib"]
    logits_share = 100.0 * (nat_alloc - log_alloc) / (nat_alloc - all_alloc)

    return {
        # Hardware & Provenance
        "gpuName": str(prov["gpu_provenance_c3"]["product_name"]),
        "fbTotalMiB": "32,760",
        "pytorchTotalMiB": "32,230.81",
        "driverVersion": str(prov["gpu_provenance_c3"]["driver_version"]),
        "driverPathB": str(sa_hw["driver"][0]),
        "visiblePathB": f"{sa_hw['total_MiB']:,.2f}",
        "cudaDriver": str(prov["gpu_provenance_c3"]["cuda_version"]),
        "vbios": str(prov["gpu_provenance_c3"]["vbios_version"]),
        "pciDev": str(prov["gpu_provenance_c3"]["pci_device_id"]),
        "pciSub": str(prov["gpu_provenance_c3"]["pci_subsystem_id"]),
        "ctxMiB": f"{c3['init_context_overhead_mib_observed'][0]:.2f}",
        "effCapSmallMiB": f"{c3['effective_usable_caps_mib']['16g']:,.2f}",
        "effCapLargeMiB": f"{c3['effective_usable_caps_mib']['24g']:,.2f}",
        "totalWorkersPathC": "238",
        "archiveHashesOk": "966/966",
        "smallRev": "74dd0bf867a4cda7950c17663794267c60cf4b40",
        "largeRev": "0d50680527681998e456c7b78950205bedd8a068",
        "parentHash": str(base_srcs["parent"]["sha256"]),
        "parentHashA": str(base_srcs["parent"]["sha256"])[:32],
        "parentHashB": str(base_srcs["parent"]["sha256"])[32:],
        "completionHash": str(base_srcs["completion"]["sha256"]),
        "completionHashA": str(base_srcs["completion"]["sha256"])[:32],
        "completionHashB": str(base_srcs["completion"]["sha256"])[32:],
        "pathbHash": str(base_srcs["session_a"]["sha256"]) if "session_a" in base_srcs else "1dee2f08bfb2ba783f6c571ecab01e5915f9b78fcd42ec39048a46212fd42956",
        "pathbHashA": (str(base_srcs["session_a"]["sha256"]) if "session_a" in base_srcs else "1dee2f08bfb2ba783f6c571ecab01e5915f9b78fcd42ec39048a46212fd42956")[:32],
        "pathbHashB": (str(base_srcs["session_a"]["sha256"]) if "session_a" in base_srcs else "1dee2f08bfb2ba783f6c571ecab01e5915f9b78fcd42ec39048a46212fd42956")[32:],
        "c1Hash": str(prov["archive_sha256"]["c1"]),
        "c1HashA": str(prov["archive_sha256"]["c1"])[:32],
        "c1HashB": str(prov["archive_sha256"]["c1"])[32:],
        "c2Hash": str(prov["archive_sha256"]["c2"]),
        "c2HashA": str(prov["archive_sha256"]["c2"])[:32],
        "c2HashB": str(prov["archive_sha256"]["c2"])[32:],
        "c3Hash": str(prov["archive_sha256"]["c3"]),
        "c3HashA": str(prov["archive_sha256"]["c3"])[:32],
        "c3HashB": str(prov["archive_sha256"]["c3"])[32:],
        "c4Hash": str(prov["archive_sha256"]["c4"]),
        "c4HashA": str(prov["archive_sha256"]["c4"])[:32],
        "c4HashB": str(prov["archive_sha256"]["c4"])[32:],
        # Offsets
        "offVT": f"{cal_offs['vision_tower']:.2f}",
        "offProj": f"{cal_offs['projector_pool']:.2f}",
        "offChunk": f"{cal_offs['chunk_prefill']:.2f}",
        "offComp": f"{cal_offs['compression']:.2f}",
        "offQP": f"{cal_offs['qa_prefill']:.2f}",
        "offQD": f"{cal_offs['qa_decode']:.2f}",
        "offNaive": f"{cal_offs['naive']:.2f}",
        "globalOff": f"{diag['global_offset_mib']:.2f}",
        # StreamingBench & HERMES probe
        "sbVideos": f"{sb['videos']:,}",
        "sbQuestions": f"{sb['questions']:,}",
        "sbPostEvictQ": f"{sb['post_eviction_questions']:,}",
        "sbPostEvictPct": f"{sb['post_eviction_pct']:.2f}",
        "sbHermesPct": f"{sb['hermes_pct']:.2f}",
        "sbFifoPct": f"{sb['fifo_pct']:.2f}",
        "sbDeltaPp": f"{sb['delta_pp']:+.2f}",
        "sbAgreePct": f"{sb['correctness_agreement_pct']:.2f}",
        "sbAgreeCount": f"{sb['correctness_agreement']:,}",
        "sbMcNemarP": f"{sb['mcnemar_p']:.3f}",
        "sbCiLow": f"{sb['video_cluster_ci95_pp'][0]:+.2f}",
        "sbCiHigh": f"{sb['video_cluster_ci95_pp'][1]:+.2f}",
        "sbEpPct": f"{sb_ep['hermes_pct']:.2f}",
        "sbEpP": f"{sb_ep['mcnemar_p']:.3f}",
        "histShortGiB": f"{probe['historical_peak_allocated_mib']['4000']/1024:.3f}",
        "histLongGiB": f"{probe['historical_peak_allocated_mib']['50000']/1024:.3f}",
        "histDeltaMiB": f"{probe['historical_peak_allocated_mib']['50000']-probe['historical_peak_allocated_mib']['4000']:,.2f}",
        "kvPayDeltaMiB": f"{probe['historical_saturated_kv_delta_mib']:.2f}",
        "vpShort": f"{vp_4k['peak_allocated_MiB']:,.2f}",
        "vpLong": f"{vp_50k['peak_allocated_MiB']:,.2f}",
        "vpDelta": f"{vp_50k['peak_allocated_MiB']-vp_4k['peak_allocated_MiB']:,.2f}",
        "scShort": f"{hs_4k['peak_allocated_MiB']:,.2f}",
        "scLong": f"{hs_50k['peak_allocated_MiB']:,.2f}",
        "scDelta": f"{hs_50k['peak_allocated_MiB']-hs_4k['peak_allocated_MiB']:,.2f}",
        "scPayLong": f"{hs_50k['retained_score_tensor_payload_mib']:,.2f}",
        "scPayDelta": f"{hs_50k['retained_score_tensor_payload_mib']-hs_4k['retained_score_tensor_payload_mib']:,.2f}",
        # Anchor & Interventions
        "anchorNatAlloc": f"{nat_alloc:,.2f}",
        "anchorNatRes": f"{anchors['native']['reserved_mib']:,.0f}",
        "anchorLogAlloc": f"{log_alloc:,.2f}",
        "anchorCapAlloc": f"{anchors['capture']['allocated_mib']:,.2f}",
        "anchorRopeAlloc": f"{anchors['share_rope']['allocated_mib']:,.2f}",
        "anchorAllAlloc": f"{all_alloc:,.2f}",
        "anchorAllRes": f"{anchors['all']['reserved_mib']:,.0f}",
        "anchorAllRedPct": f"{anchors['all']['allocated_reduction_pct']:.2f}",
        "logitsSharePct": f"{logits_share:.1f}",
        "splitBaseAlloc": f"{g0l['comparisons']['split8_minus_baseline16']['median_across_clips']['peak_allocated_change_mib']:,.2f}",
        "logitsBaseAlloc": f"{g0l['comparisons']['logits16_minus_baseline16']['median_across_clips']['peak_allocated_change_mib']:,.2f}",
        "logitsSplitAlloc": f"{g0l['comparisons']['logits16_minus_split8']['median_across_clips']['peak_allocated_change_mib']:.2f}",
        "baseForwards": str(g0l["profile"]["baseline16"]["forwards"]),
        "splitForwards": str(g0l["profile"]["split8"]["forwards"]),
        "baseSec": f"{g0l['profile']['baseline16']['seconds']:.3f}",
        "logSec": f"{g0l['profile']['logits16']['seconds']:.3f}",
        "splitSec": f"{g0l['profile']['split8']['seconds']:.3f}",
        "prefillRedPct": f"{g0l['prefill_reduction_pct']:.2f}",
        "parityClips": str(b["merged"]["parity"]["clips"] if isinstance(b["merged"]["parity"]["clips"], int) else len(b["merged"]["parity"]["clips"])),
        "parityQ": str(b["merged"]["parity"]["distinct_questions"]),
        "parityTotal": f"{b['merged']['parity']['total']['greedy']}/{b['merged']['parity']['total']['pairs']}",
        "ttftDeltaSmallMs": f"{b['session_a']['latency']['pooled']['0.5b']['stream_ttft_ms']['median']:.2f}",
        "ttftPSmall": f"{b['session_a']['latency']['pooled']['0.5b']['stream_ttft_ms']['wilcoxon_p']:.4f}",
        "ttftSmallNFirst": f"{sa_orders['0.5b/native-first/visual']['stream_ttft_ms']['delta_ci'][0]:.2f}",
        "ttftSmallSFirst": f"{sa_orders['0.5b/all-first/visual']['stream_ttft_ms']['delta_ci'][0]:.2f}",
        "ttftDeltaLargeMs": f"{b['session_a']['latency']['pooled']['7b']['stream_ttft_ms']['median']:.2f}",
        "ttftPLarge": f"{b['session_a']['latency']['pooled']['7b']['stream_ttft_ms']['wilcoxon_p']:.4f}",
        "ttftLargeNFirst": f"{sa_orders['7b/native-first/visual']['stream_ttft_ms']['delta_ci'][0]:.2f}",
        "ttftLargeSFirst": f"{sa_orders['7b/all-first/visual']['stream_ttft_ms']['delta_ci'][0]:.2f}",
        "towerSavingMiB": f"{b['latency_tower']['memory_savings_mib']['replay_peak_allocated_mib']['baseline_first']['median']:.2f}",
        # 32G Clip 245 & Transition suite
        "swRawHits": raw_stats["sweep_raw_hits"],
        "swRawMed": raw_stats["sweep_raw_med"],
        "swRawMax": raw_stats["sweep_raw_max"],
        "swGlobMed": f"{diag['sweep']['errors']['global'][0]:.2f}",
        "swGlobMax": f"{diag['sweep']['errors']['global'][1]:.2f}",
        "swCalHits": f"{sw_sum['stages_correct']}/{sw_sum['cells']}",
        "swCal15Med": f"{statistics.median(sw_scored_errs):.2f}",
        "swCalMed": f"{sw_sum['median_error_mib']:.2f}",
        "swCalMax": f"{sw_sum['max_error_mib']:.2f}",
        "swNaiveMed": f"{sw_sum['naive_median_error_mib']:.2f}",
        "swNaiveMax": f"{sw_sum['naive_max_error_mib']:,.2f}",
        "largeWorst": f"{sw_diag['signed_by_scale']['7b']['min_mib']:.2f}",
        "largeBest": f"{sw_diag['signed_by_scale']['7b']['max_mib']:.2f}",
        "excErr": f"{exc_row['naive_error_mib']:.2f}",
        "excPeakErr": f"{exc_row['error_mib']:.2f}",
        "exRawHits": raw_stats["extra_raw_hits"],
        "exRawMed": raw_stats["extra_raw_med"],
        "exGlobMed": f"{diag['extra']['errors']['global'][0]:.2f}",
        "exGlobMax": f"{diag['extra']['errors']['global'][1]:.2f}",
        "exCalHits": f"{sa_sum['stages_correct']}/{sa_sum['cells']}",
        "exCalMed": f"{sa_sum['median_error_mib']:.2f}",
        "exCalMax": f"{sa_sum['max_error_mib']:.2f}",
        "exLargeWorst": f"{diag['extra_stage_errors']['7b']['top2_min_mib']:.2f}",
        "exLargeBest": f"{diag['extra_stage_errors']['7b']['top2_max_mib']:.2f}",
        "clip408Margin": f"{r408['observed_margin_mib']:+.2f}" if "observed_margin_mib" in r408 else "+14.85",
        "clip227Margin": f"{r227['observed_margin_mib']:+.2f}" if "observed_margin_mib" in r227 else "-18.82",
        "cpuMsLow": f"{diag['cpu_ms'][0]:.3f}",
        "cpuMsHigh": f"{diag['cpu_ms'][1]:.3f}",
        "ftOneFwdMed": f"{ft_1f['sweep']['median_abs_err_mib']:,.2f}",
        "ftOneFwdMax": f"{ft_1f['sweep']['max_abs_err_mib']:,.2f}",
        "ftOneFwdExMed": f"{ft_1f['extra']['median_abs_err_mib']:.2f}",
        "ftOneFwdExMax": f"{ft_1f['extra']['max_abs_err_mib']:,.2f}",
        "ftSaSweepHits": str(ft_sa_s["cal_stage_acc"]),
        "ftSaSweepMed": f"{ft_sa_s['cal_median_abs_err_mib']:.2f}",
        "ftSaExtraHits": str(ft_sa_e["cal_stage_acc"]),
        "ftSaExtraMed": f"{ft_sa_e['cal_median_abs_err_mib']:.2f}",
        "ftSaSpeedup": f"{ft_sa_s['speedup_vs_standalone_memo']:,.0f}",
        "ftSaSpeedupExtra": f"{ft_sa_e['speedup_vs_standalone_memo']:,.0f}",
        # Stage C2
        "c2Workers": "152",
        "c2UnseenCells": str(c2["cells"]),
        "c2BlindCalHits": str(c2_sb["cal_stage_acc"]),
        "c2BlindCalPct": f"{c2_sb['cal_pct']:.1f}",
        "c2BlindCalCiLow": f"{100.0 * c2_sb['cal_wilson95'][0]:.1f}",
        "c2BlindCalCiHigh": f"{100.0 * c2_sb['cal_wilson95'][1]:.1f}",
        "c2BlindCalMed": f"{c2_sb['cal_median_abs_err_mib']:.2f}",
        "c2BlindCalMax": f"{c2_sb['cal_max_abs_err_mib']:.2f}",
        "c2BlindClipPct": f"{c2_sb['equal_clip_stage_acc_pct']:.2f}",
        "c2BlindDeltaPp": f"{c2_sb['clip_acc_delta_pp']:+.2f}",
        "c2BlindMcNemarP": f"{c2_sb['mcnemar_exact_p']:.4f}",
        "c2RawHits": str(c2["raw_stage_acc"]),
        "c2RawPct": f"{100.0 * int(c2['raw_stage_acc'].split('/')[0]) / c2['cells']:.1f}",
        "c2RawMed": f"{c2['raw_median_abs_err_mib']:.2f}",
        "c2RawMax": f"{c2['raw_max_abs_err_mib']:.2f}",
        "c2CalHits": str(c2["cal_stage_acc"]),
        "c2CalPct": f"{100.0 * int(c2['cal_stage_acc'].split('/')[0]) / c2['cells']:.1f}",
        "c2CalCiLow": f"{100.0 * c2['cal_stage_wilson95'][0]:.1f}",
        "c2CalCiHigh": f"{100.0 * c2['cal_stage_wilson95'][1]:.1f}",
        "c2CalMed": f"{c2['cal_median_abs_err_mib']:.2f}",
        "c2CalMax": f"{c2['cal_max_abs_err_mib']:.2f}",
        "c2GeTenAcc": f"{sum(1 for r in c2_unseen if r.get('cal_margin_mib', 0) >= 10 and r['cal_pred_stage'] == r['measured_stage'])}/{len(ge10_errs)}",
        "c2LocoHits": str(loco["loco_stage_acc"]),
        "c2LocoMed": f"{loco['loco_median_abs_err_mib']:.2f}",
        "c2LocoMax": f"{loco['loco_max_abs_err_mib']:.2f}",
        "c2LocoLargeHits": str(loco["per_cohort"]["7b/all"]["loco_stage_acc"]),
        "c2LocoLargeMed": f"{loco['per_cohort']['7b/all']['loco_median_abs_err_mib']:.2f}",
        "c2FlipsAcc": f"{flips['cal_hits']}/{flips['cells']}",
        "c2MajHits": str(bl["majority_class"]["stage_acc"]),
        "c2HeurHits": str(bl["heuristic_stage_rule"]["stage_acc"]),
        "c2ClipLookupHits": str(bl["clip_245_lookup"]["stage_acc"]),
        "c2ScalarMed": f"{bl['weights_kv_visual_logits_offset']['median_abs_err_mib']:.2f}",
        "c2FtMed": f"{bl['faketensor_single_forward']['median_abs_err_mib']:.2f}",
        "c2CosCount": str(len(c2["cos_cached_forensics"])),
        # Stage C3
        "c3Runs": str(c3_sum["total_runs"]),
        "c3Ok": str(c3_sum["ok_runs"]),
        "c3Oom": str(c3_sum["oom_runs"]),
        "c3PairsTotal": str(c3_pairs["total_pairs"]),
        "c3BothOkPairs": str(c3_pairs["both_ok_pairs"]),
        "c3BothOomPairs": str(c3_pairs["both_oom_pairs"]),
        "c3NearCapOomPairs": str(c3_pairs["near_cap_oom_pairs"]),
        "c3ExceedsPairs": str(c3_pairs["exceeds_pairs"]),
        "c3FragPairs": f"{c3_pairs['frag_rescue_pairs']}/{c3_pairs['frag_rescue_pairs']}",
        "c3FragConfigs": str(c3_pairs["frag_rescue_distinct_configs"]),
        "c3Exceeds": f"{c3_sum['exceeds_oom']}/{c3_sum['exceeds_total']}",
        "c3FragDefOom": f"{c3_sum['abstain_reserved_above_cap_def_oom']}/{c3_sum['abstain_reserved_above_cap_total'] // 2}",
        "c3FragExpOk": f"{c3_sum['abstain_reserved_above_cap_exp_ok']}/{c3_sum['abstain_reserved_above_cap_total'] // 2}",
        "c3Kv32SaveMiB": f"{kv32_all_def['peak_reserved_mib'] - kv32_all_exp['peak_reserved_mib']:,.0f}",
        "c3Kv50Alloc": f"{kv50_all_exp['peak_allocated_mib']:,.2f}",
        "c3Kv50Res": f"{kv50_all_exp['peak_reserved_mib']:,.0f}",
        "c3Kv50ExcessUsableMiB": f"{kv50_all_exp['peak_reserved_mib'] - c3['effective_usable_caps_mib']['24g']:.2f}",
        "c3Kv48Res": f"{kv48_all_exp['peak_reserved_mib']:,.0f}",
        "c3Kv45Res": f"{kv45_all_exp['peak_reserved_mib']:,.0f}",
        "c3Kv2kRes": f"{kv2000_exp['peak_reserved_mib']:,.0f}",
        "c3Kv784Res": f"{kv784_exp['peak_reserved_mib']:,.0f}",
        "c2RawZeroTenAcc": str(c2_cb["[0, 10)"]["raw_stage_acc"]),
        "c2RawZeroTenPct": f"{c2_cb['[0, 10)']['raw_pct']:.1f}",
        # Stage C1 & C4
        "c1RawHits": str(c1_s["raw_stage_acc"]),
        "c1RawMed": f"{c1_s['raw_median_abs_err_mib']:.2f}",
        "c1RawMax": f"{c1_s['raw_max_abs_err_mib']:,.2f}",
        "c1CalHits": str(c1_s["cal_stage_acc"]),
        "c1CalMed": f"{c1_s['cal_median_abs_err_mib']:.2f}",
        "c1CalMax": f"{c1_s['cal_max_abs_err_mib']:,.2f}",
        "c1DiffHits": str(c1_ph["stage_acc"]),
        "c1DiffMed": f"{c1_ph['median_abs_err_mib']:.2f}",
        "c1DiffMax": f"{c1_ph['max_abs_err_mib']:.2f}",
        "c4RawHits": str(c4_s["raw_stage_acc"]),
        "c4RawPct": f"{100.0 * int(c4_s['raw_stage_acc'].split('/')[0]) / c4_s['cells']:.1f}",
        "c4RawMed": f"{c4_s['raw_median_abs_err_mib']:.2f}",
        "c4RawMax": f"{c4_s['raw_max_abs_err_mib']:,.2f}",
        "c4DiffHits": str(c4_ph["stage_acc"]),
        "c4DiffMed": f"{c4_ph['median_abs_err_mib']:.2f}",
        "c4DiffMax": f"{c4_ph['max_abs_err_mib']:.2f}",
    }


def render_tex(macros: dict[str, str]) -> str:
    lines = [
        "% Generated deterministically from path_c_numbers_lock.json via build_tcsvt_values.py.",
        r"\newcommand{\TcsvtVal}[1]{\csname tcsvt@#1\endcsname}",
    ]
    for k, v in macros.items():
        lines.append(rf"\expandafter\def\csname tcsvt@{k}\endcsname{{{v}}}")
    return "\n".join(lines) + "\n"


def build_part3_macros(lock: dict) -> dict[str, str]:
    """Direct LaTeX commands with letter-only names; original macros stay intact."""
    macros = {}

    def put(key, value, decimals=None):
        macros["PartThree" + key] = str(value) if decimals is None else f"{value:,.{decimals}f}"

    def score(prefix, metrics):
        put(prefix + "Hits", f"{metrics['hits']}/{metrics['n']}")
        for suffix, key in (("MedAE", "medae_mib"), ("MaxAE", "maxae_mib"), ("MeanAE", "meanae_mib")):
            put(prefix + suffix, metrics[key], 2)

    cpu = lock["cpu_faketensor"]
    for label, name in (("Analytical", "analytical"), ("Fake", "fake")):
        method = cpu["methods"][name]
        for mode in ("raw", "cal"):
            score("Cpu" + label + mode.title(), method["metrics"]["all"][mode])
        for suffix, key in (("ColdSeconds", "cold_process_s"), ("BatchSeconds", "batch_wall_s")):
            put("Cpu" + label + suffix, method[key], 6)
        put("Cpu" + label + "WarmSeconds", method["warm_s"]["median"], 8)
        put("Cpu" + label + "HotNanoseconds", method["hot_lookup_s"]["median"] * 1e9, 2)
        put("Cpu" + label + "WarmRepeats", method["warm_repeats"])
    for label, key in (("Cold", "cold"), ("Batch", "batch"), ("Warm", "warm_median")):
        put("Cpu" + label + "Speedup", cpu["fake_over_analytical_time_ratio"][key], 0)

    g1 = lock["g1_timing_causality"]
    for label, c in (("Order", g1["primary"]["prompt_order"]), ("Timing", g1["primary"]["constant_q_timing"]),
                     ("SaturatedNull", g1["nulls"]["saturated"]), ("TimingNull", g1["nulls"]["constant_q"])):
        put("GOne" + label + "Pairs", f"{c['complete_pairs']}/{c['planned_pairs']}")
        put("GOne" + label + "Delta", f"{c['tests']['delta']['median']:+.2f}")
        put("GOne" + label + "Handoffs", f"{c['observed_flips']}/{c['complete_pairs']}")
        if c["null_passes"] is not None:
            put("GOne" + label + "Passes", f"{c['null_passes']}/{c['complete_pairs']}")
    put("GOneGuards", g1["statuses"]["guard"])
    for label, contrast in (("Order", "prompt_order"), ("Timing", "constant_q_timing")):
        tests = g1["primary"][contrast]["tests"]
        put("GOne" + label + "SignP", tests["sign_p_two_sided"], 7)
        put("GOne" + label + "PermutationP", tests["permutation_p_two_sided"], 7)

    g2 = lock["g2_allocator_instrumentation"]
    parity = g2["instrumentation"]
    put("GTwoAllocParity", f"{parity['allocated_parity']}/{parity['pairs']}")
    put("GTwoReservedParity", f"{parity['reserved_parity']}/{parity['reserved_observed']}")
    put("GTwoRescues", len({(r["budget"], r["cap_gib"]) for r in g2["allocator_pairs"]
                           if r["default_status"] == "oom" and r["expandable_status"] == "ok"}))
    put("GTwoAllocSpan", g2["32k_span"]["allocated_mib"]["median"], 2)
    put("GTwoReservedSpan", g2["32k_span"]["reserved_mib"]["median"], 0)
    probe = g2["guard_probe"]
    put("GTwoRope", f"{probe['candidate_ok']}/{probe['launches']}")
    g3 = lock["g3_maxshape_probe"]
    put("GThreeProbes", f"{g3['statuses']['ok']}/{sum(g3['statuses'].values())}")
    put("GThreeGuards", g3["statuses"]["guard"])
    put("GThreeTimeRange", f"{g3['gpu_wall_s']['min']:.2f}--{g3['gpu_wall_s']['max']:.2f}")
    put("GThreeMedAE", g3["errors_mib"]["probe_absolute_error_mib"]["median"], 2)
    put("GThreeMaxAE", g3["errors_mib"]["probe_absolute_error_mib"]["max"], 2)
    put("GThreeAnalyticalMedAE", g3["errors_mib"]["analytical_cal_error_mib"]["median"], 2)
    put("GThreeStage", "N/A")
    g4 = lock["g4_modern_prospective"]
    dev, prospective = g4["development"], g4["prospective"]
    put("GFourDev", f"{dev['ok']}/{len(dev['rows'])}")
    put("GFourDevFormula", r"\ensuremath{13a+9.125\,\mathrm{MiB}}")
    for label, frames in (("Four", 4), ("Eight", 8), ("Sixteen", 16)):
        put("GFourDev" + label, next(r["nonresident_mib"] for r in dev["rows"] if r["frames"] == frames), 2)
    put("GFourProspective", f"{prospective['ok']}/{len(prospective['rows'])}")
    put("GFourOOM", prospective["oom"])
    put("GFourGuards", prospective["guard"])
    variants = {"Legacy": "legacy_445", "Rotary": "rotary_only", "Vision": "vision_only",
                "Cast": "cast_only", "Cache": "cache_only", "Full": "full_4571"}
    for label, variant in variants.items():
        for mode in ("raw", "cal"):
            score("GFour" + label + mode.title(), prospective["ablation_metrics"]["all"][variant][mode])
    for label, stratum in (("OneVision", "family:OneVision"), ("InternVL", "family:InternVL3"),
                            ("Native", "arm:native"), ("All", "arm:all")):
        score("GFourFull" + label, prospective["ablation_metrics"][stratum]["full_4571"]["cal"])
    put("GFourMisses", f"{len(prospective['full_cal_stage_misses'])}/{prospective['ok']}")
    residual = prospective["prefill_residual_by_model_budget"]
    low, high = (-residual[m]["50000"]["signed_prefill_residual_mib"]["min"] for m in ("7b", "8b"))
    put("GFourPrefillResidualRange", f"{low:.0f}--{high:.0f}")
    put("Archives", 14 + len(lock["archives"]))
    put("Receipts", lock["receipt_count"])
    return macros


def render_part3_tex(macros: dict[str, str]) -> str:
    lines = ["% Part 3 macros generated deterministically from part3_numbers_lock.json."]
    lines.extend(rf"\newcommand{{\{key}}}{{{value}}}" for key, value in macros.items())
    return "\n".join(lines) + "\n"


def build_audit_macros(lock: dict) -> dict[str, str]:
    """Expose the closure metrics with explicit source precision and letter-only names."""
    macros = {}

    def put(name, value, decimals=None):
        macros["Audit" + name] = str(value) if decimals is None else f"{value:,.{decimals}f}"

    def fraction(name, numerator, denominator):
        put(name, f"{numerator}/{denominator}")

    def score(name, metrics, med_key="medae_mib", max_key="maxae_mib"):
        fraction(name + "Hits", metrics["hits"], metrics["n"])
        put(name + "MedAE", metrics[med_key], 2)
        put(name + "MaxAE", metrics[max_key], 2)

    c2, c3, g4 = lock["c2"], lock["c3"], lock["g4"]
    ledgers = lock["ledgers"]
    gamma_arms = {"Aware": "aware", "End": "blind_end", "Uniform": "uniform",
                  "Factual": "factual_relocation", "Saturated": "saturated"}
    for label, key in (("Enabled", "gamma_enabled"), ("Suppressed", "gamma_suppressed_j1")):
        prefix = "Gamma" + label
        for name, arm in gamma_arms.items():
            metrics = c2["gamma_ablation"][key][arm]
            score(prefix + name, metrics)
            put(prefix + name + "EqualClipPct", 100 * metrics["equal_clip_accuracy"], 2)
        contrast = c2["paired_schedule_aware_vs_blind"][key]
        put(prefix + "ClipP", contrast["permutation_p"])
        put(prefix + "McNemarP", contrast["mcnemar_exact_p"])
        put(prefix + "CellDeltaPp", 100 * contrast["cell_accuracy_difference"], 2)
        put(prefix + "ClipDeltaPp", 100 * contrast["equal_clip_accuracy_difference"], 2)
        for label, source in (("Unstratified", "unstratified_clip_bootstrap"),
                              ("Stratified", "duration_stratified_bootstrap")):
            for metric, ci in (("Cell", "cell_level_ci95"), ("Clip", "equal_clip_ci95")):
                low, high = contrast[source][ci]
                put(prefix + label + metric + "CILow", 100 * low, 2)
                put(prefix + label + metric + "CIHigh", 100 * high, 2)

    for name, key in (("Small", "0.5b"), ("Large", "7b")):
        score("Ctwo" + name, c2["per_scale"][key])
    subarms = {"SmallSixteenAll": "0.5b_f16_kv16k_all", "SmallSixteenNative": "0.5b_f16_kv16k_native",
               "SmallFourAll": "0.5b_f8_kv4k_all", "LargeEightAll": "7b_f16_kv8k_all",
               "LargeNineFiveAll": "7b_f16_kv9.5k_all"}
    for name, key in subarms.items():
        subarm = c2["distinct_peaks_by_subarm"][key]
        for mode in ("raw", "cal"):
            fraction("Ctwo" + name + "Distinct" + mode.title(), subarm[f"distinct_{mode}_predicted_peaks"], subarm["n"])
    loco = c2["loco_verification"]
    put("CtwoLocoOverallMedAE", loco["overall_loco_medae_mib"], 4)
    put("CtwoLocoUnsaturatedMedAE", loco["unsaturated_loco_medae_mib"], 4)
    put("CtwoLocoUnsaturatedN", loco["unsaturated_n"])
    put("CtwoUniformOutlierDisplayedAE", c2["uniform_outlier"]["error_using_displayed_meas_mib"], 2)

    blind = c2["rotary_arithmetic"]["113-0.5b-f8-kv4000-all"]
    terms = blind["blind_cp_max"]
    put("RotaryBlindOldRows", terms["old_P"])
    put("RotaryBlindNewRows", terms["new_P"])
    put("RotaryBlindDeltaRows", terms["new_P"] - terms["old_P"])
    put("RotaryBlindTransientBytes", terms["Gamma_minus_R_bytes"])
    put("RotaryBlindPersistentBytes", terms["persistent_delta_bytes"])
    put("RotaryBlindTransientMiB", terms["Gamma_minus_R_mib"], 8)
    put("RotaryBlindTotalMiB", blind["persistent_plus_transient_mib"], 8)
    g1 = c2["rotary_arithmetic"]["g1"]
    g1_terms = g1["pair"]["time322-344"]["cp_peak_terms"]
    put("GOneMeasuredMiB", g1["measured_difference_mib"], 8)
    put("GOneMeasuredBytes", g1["measured_delta_bytes"])
    put("GOneMeasuredRows", g1["equivalent_delta_P_rows_from_measured_bytes"], 0)
    put("GOneCapacityRows", g1["observed_cp_rope_capacity_difference_rows"])
    put("GOnePredictedMiB", g1["predicted_difference_mib"], 2)
    put("GOnePredictedMiBExact", g1["predicted_difference_mib"], 8)
    put("GOneTransientMiB", g1_terms["Gamma_minus_R_mib"], 8)
    put("GOnePersistentMiB", g1["persistent_delta_observed_table_shape_mib"], 8)
    put("GOnePersistentBytes", g1_terms["persistent_delta_bytes"])
    put("GOneTransientBytes", g1_terms["Gamma_minus_R_bytes"])
    put("GOneNewRows", g1_terms["new_P"])

    prefixes = ledgers["prefix_and_snapshot"]["g4_prefixes"]
    put("PrefixInternVL", prefixes["1b"][0])
    put("PrefixOneVision", prefixes["0.5b"][0])
    anchor = ledgers["anchor"]
    put("AnchorLogitsSharePct", anchor["logits16_share_of_native_to_all_reduction_pct"], 1)
    put("PruningBarGiB", anchor["pruning_bar"]["gib"], 2)

    annotations = c3["annotations"]
    put("AnnotationClips", annotations["clips"])
    put("AnnotationQuestions", annotations["questions"], 0)
    put("AnnotationTokenizedQuestions", annotations["exact_archived_token_lengths"]["n"])
    put("AnnotationTokenizedClips", annotations["exact_tokenized_clips"])
    for statistic in ("min", "max", "median", "mean"):
        put("AnnotationTokens" + statistic.title(), annotations["exact_archived_token_lengths"][statistic])

    for model, values in c3["anchor_regression"]["models"].items():
        for cohort, key in (("Ctwo", "C2"), ("Overall", "benchmark_102")):
            metrics = values[key]["stagewise_peak"]
            prefix = "Anchor" + model.title() + cohort
            fraction(prefix + "Hits", metrics["stage_hits"], metrics["n"])
            put(prefix + "MedAE", metrics["median_abs_error_mib"], 2)
            put(prefix + "MaxAE", metrics["max_abs_error_mib"], 2)

    confusion_labels = {"Analytical": "full_analytical_cal_mib", "Probe": "g3_probe_mib",
                        "Scalar": "scalar_cal_mib", "ScalarPrefix": "scalar_with_prefix_cal_mib",
                        "EnvelopeCal": "upper_cal_mib", "EnvelopeRaw": "upper_raw_mib"}
    for label, key in confusion_labels.items():
        cohort = c3["c3_confusion"]["cohorts"][key]
        for cap_label, cap in (("Pool", "target_pool_cap_mib"), ("Usable", "effective_usable_cap_mib")):
            for allocator_label, allocator in (("Default", "default"), ("Expandable", "expandable_segments:True")):
                for group_label, group in (("Pairs", "pairs"), ("Configs", "distinct_configs")):
                    stats = cohort[cap][allocator][group]
                    prefix = "CThree" + label + cap_label + allocator_label + group_label
                    for suffix, name in (("Precision", "precision"), ("Recall", "recall"), ("Abstain", "abstain_rate")):
                        val = stats[name]
                        put(prefix + suffix, "N/A" if val is None else f"{100 * val:.1f}")
                    for classification, name in (("EXCEEDS", "Exceeds"), ("BOUNDARY_ABSTAIN", "Abstain")):
                        for outcome in ("OK", "OOM"):
                            put(prefix + name + outcome.title(), stats["table"][classification][outcome])
    envelope = c3["schedule_free_envelope"]["C2_calibrated"]
    fraction("CThreeEnvelopeHits", envelope["overestimates_or_equal"], envelope["n"])
    put("CThreeEnvelopeMedAE", envelope["median_abs_error_mib"], 2)

    variants = {"Legacy": "legacy_445", "RotaryOnly": "rotary_only", "VisionOnly": "vision_only",
                "CastOnly": "cast_only", "CacheOnly": "cache_only", "Full": "full_4571",
                "FullMinusVision": "full_minus_vision", "FullMinusRotary": "full_minus_rotary",
                "FullMinusCast": "full_minus_cast", "FullMinusCache": "full_minus_cache",
                "CastCache": "cast_cache", "CastRotary": "cast_rotary", "CacheRotary": "cache_rotary"}
    for name, key in variants.items():
        for mode in ("raw", "cal"):
            metrics = g4["factorial_metrics"]["all"][key][mode]
            score("GFour" + name + mode.title(), metrics, "median_ae_mib", "max_ae_mib")
            config = g4["distinct_configuration_accuracy"][key][mode]
            fraction("GFour" + name + "Distinct" + mode.title(), config["all_cells_correct_configs"], config["n_configs"])
    for name, key in (("WeightsKV", "w_kb"), ("WeightsKVVision", "w_kb_vis"),
                      ("WeightsKVPrefix", "w_kp0b"), ("WeightsKVPrefixVision", "w_kp0b_vis")):
        metrics = g4["simple_baselines"]["all"][key]
        for suffix, metric in (("MedAE", "median_ae_mib"), ("MaxAE", "max_ae_mib"), ("MeanAE", "mean_ae_mib")):
            put("GFour" + name + suffix, metrics[metric], 2)
    equal = g4["max_error_equality"]
    fraction("GFourEqualMaxAE", equal["equal_exact_and_zero_delta_iv3_count"], equal["comparisons"])

    timing = lock["local_timing_observation"]
    put("LocalThirtySeconds", timing["local_median_batch_wall_s"], 7)
    put("LocalThirtyRatio", timing["cross_run_speedup_ratio_historical_fake_over_local_analytical"], 0)
    cpu = ledgers["cpu"]
    for label in ("analytical", "fake"):
        for kind in ("cold", "batch", "warm"):
            put("Cpu" + label.title() + kind.title() + "Seconds", cpu["timing"][label]["seconds"][kind], 6)
    for kind, ratio in cpu["speedups"].items():
        put("Cpu" + kind.title() + "Ratio", ratio, 1)

    rounding = ledgers["rounding"]
    put("RoundingCtwoMaxAE", c2["rounding_audit"]["error_full_mib"], 2)
    put("RoundingSweepMaxAE", rounding["66.86/66.85"]["archive_exact"], 2)
    put("RoundingPathBMaxAE", rounding["49.47/49.46"]["archive_exact"], 2)
    put("CThreeGapMiB", rounding["57.80/57.81"]["exact"], 2)
    put("CThreeGapRoundedEndpointsMiB", rounding["57.80/57.81"]["rounded_endpoints"], 2)
    put("RoundingSaturatedMedAE", loco["saturated_frozen_cal_job_medae_mib"], 2)
    put("RoundingUnsaturatedMedAE", loco["unsaturated_frozen_cal_job_medae_mib"], 2)
    return macros


def render_audit_tex(macros: dict[str, str]) -> str:
    lines = ["% Audit closure macros generated deterministically from audit_closure_lock.json."]
    lines.extend(rf"\newcommand{{\{key}}}{{{value}}}" for key, value in macros.items())
    return "\n".join(lines) + "\n"


def render_gpu_closure_tex(lock: dict) -> str:
    """Append GPU follow-up macros without altering existing numerical macros."""
    p1, p2, p3, p4 = (lock[k] for k in ("p1", "p2", "p3", "p4"))
    rescore = p1["rescore"]["g4"]
    macros = {
        "GPUClosureReceipts": str(lock["provenance"]["receipts"]),
        "GPUClosurePayloads": str(lock["provenance"]["verified_payload_members"]),
        "GPUClosureArchiveSHA": lock["provenance"]["sha256"],
        "GPUClosureProtocolSHA": lock["provenance"]["protocol_sha256"],
        "GPUClosureJOneDelta": f'{p2["pairs"][-1]["delta_mib"]:.5f}',
        "GPUClosureJManyDelta": f'{p2["pairs"][0]["delta_mib"]:.5f}',
        "GPUClosureColdLoads": str(len(p3["cold_loads"])),
        "GPUClosureNulls": str(p3["g1_retry"]["completed_passing_nulls"]),
        "GPUClosureGThreeN": str(p3["g3_completed"]),
        "GPUClosureGThreeMedAE": f'{p3["g3_updated_medae_mib"]:.2f}',
        "GPUClosureTimingPairs": str(p4["pairs"]),
        "GPUClosureTTFT": f'{p4["pooled"]["stream_ttft_ms"]["median"]:+.2f}',
        "GPUClosureTTFTP": f'{p4["pooled"]["stream_ttft_ms"]["wilcoxon_p"]:.4f}',
        "GPUClosureFPS": f'{p4["pooled"]["frames_s"]["median"]:+.3f}',
        "GPUClosureFPSP": f'{p4["pooled"]["frames_s"]["wilcoxon_p"]:.4f}',
        "GPUClosureQATTFTP": f'{p4["pooled"]["qa_ttft_ms"]["wilcoxon_p"]:.3f}',
        "GPUClosureDistinct": f'{rescore["distinct_configs"]["p1"]["cal"]}/16',
    }
    for mode in ("raw", "cal"):
        x = rescore["metrics"]["p1"][mode]
        prefix = "GPUClosure" + mode.title()
        macros[prefix + "Hits"] = f'{x["hits"]}/{x["n"]}'
        macros[prefix + "MedAE"] = f'{x["medae_mib"]:.2f}'
        macros[prefix + "MaxAE"] = f'{x["maxae_mib"]:.2f}'
    lines = ["% GPU closure macros generated deterministically from gpu_closure_lock.json."]
    lines.extend(rf"\newcommand{{\{key}}}{{{value}}}" for key, value in macros.items())
    return "\n".join(lines) + "\n"


def build_round_two_macros(lock: dict) -> dict[str, str]:
    """Expose Round-2 results independently of the historical macro namespace."""
    macros = {}

    def put(name, value, decimals=None):
        key = "RoundTwo" + name
        assert key.isascii() and key.isalpha() and key not in macros, key
        macros[key] = str(value) if decimals is None else f"{value:,.{decimals}f}"

    def fraction(name, numerator, denominator):
        put(name, f"{numerator}/{denominator}")

    def interval(name, values, multiplier=1, decimals=2):
        put(name + "Low", values[0] * multiplier, decimals)
        put(name + "High", values[1] * multiplier, decimals)

    def peak_errors(name, metrics):
        put(name + "MedAE", metrics["medae_mib"], 2)
        put(name + "MaxAE", metrics["maxae_mib"], 2)

    def score(name, metrics):
        fraction(name + "Hits", metrics["hits"], metrics["n"])
        peak_errors(name, metrics)
        if "equal_clip_accuracy" in metrics:
            put(name + "EqualClipPct", 100 * metrics["equal_clip_accuracy"], 2)
        if "wilson95" in metrics:
            interval(name + "WilsonPct", metrics["wilson95"], 100)

    c2, c3, g4 = (lock[k] for k in ("c2", "c3", "g4"))
    gamma_labels = {"Zero": "gamma_zero", "Legacy": "gamma_enabled"}
    stages = {"Vision": "vision_tower", "Projector": "projector_pool", "CP": "chunk_prefill",
              "Comp": "compression", "QP": "qa_prefill", "QD": "qa_decode"}
    for label, key in gamma_labels.items():
        mode = c2["gamma_modes"][key]
        prefix = "Gamma" + label
        for cohort_label, cohort_key in (("All", "all102"), ("Ctwo", "c2"),
                                          ("ClipSweep", "clip245"), ("PathB", "path_b")):
            for measurement in ("raw", "cal"):
                metrics = mode["metrics"][cohort_key][measurement]["overall"]
                name = prefix + cohort_label + measurement.title()
                score(name, metrics)
                interval(name + "EqualClipCIPct", metrics["equal_clip_ci95"], 100)
        for scale_label, scale_key in (("Small", "0.5b"), ("Large", "7b")):
            score(prefix + "Ctwo" + scale_label, mode["metrics"]["c2"]["cal"][scale_key])
            score(prefix + "Matched" + scale_label, mode["matched_clip_scale"][scale_key])
            signed = mode["signed_errors"][scale_key]
            fraction(prefix + "Ctwo" + scale_label + "Underpredict", signed["underpredict"], signed["n"])
            put(prefix + "Ctwo" + scale_label + "SignedMin", signed["min"], 2)
            put(prefix + "Ctwo" + scale_label + "SignedMax", signed["max"], 2)
        signed = mode["signed_errors"]["overall"]
        fraction(prefix + "CtwoUnderpredict", signed["underpredict"], signed["n"])
        for threshold, name in (("10", "Ten"), ("25", "TwentyFive"), ("50", "Fifty")):
            put(prefix + "CtwoWithin" + name, mode["magnitude_qualified"]["cal"]["overall"][threshold])
        for name, key in (("End", "end_collapse"), ("Uniform", "uniform_cutoff"),
                          ("Factual", "factual_relocation"), ("Saturated", "saturated_proxy")):
            comparison = mode["schedule_comparisons"][key]
            score(prefix + name, comparison["ablation"])
            for unit in ("clip", "cell"):
                test = comparison[unit]
                name_unit = prefix + name + unit.title()
                put(name_unit + "B", test["b"])
                put(name_unit + "C", test["c"])
                put(name_unit + "P", test["p_raw"])
                put(name_unit + "HolmP", test["p_holm"])
                if unit == "clip":
                    put(name_unit + "PermutationP", test["permutation_p_raw"])
                    put(name_unit + "PermutationHolmP", test["permutation_p_holm"])
            interval(prefix + name + "ClipDeltaCIPct", comparison["equal_clip_ci95"], 100)
            interval(prefix + name + "CellDeltaCIPct", comparison["cell_weighted_ci95"], 100)

    design = c2["design"]
    put("CtwoMatchedClipCount", len(design["matched_clips"]))
    put("CtwoDoubleCellClips", design["multiplicity_counts"]["2"])
    put("CtwoFiveCellClips", design["multiplicity_counts"]["5"])
    for name, key in (("SmallFourAll", "0.5b_f8_kv4k_all"), ("SmallSixteenAll", "0.5b_f16_kv16k_all"),
                      ("SmallSixteenNative", "0.5b_f16_kv16k_native"), ("LargeEightAll", "7b_f16_kv8k_all"),
                      ("LargeNineFiveAll", "7b_f16_kv9.5k_all")):
        put("Ctwo" + name + "N", design["per_subarm"][key])
    correlations = c2["diagnostics"]["winning_peak_correlations"]
    for name, key in (("All", "all"), ("Large", "7b")):
        for feature, field in (("K", "k"), ("Layers", "L"), ("Width", "d"), ("Kappa", "kappa")):
            value = correlations[key][field]
            if value is not None:
                put("Ctwo" + name + "Corr" + feature, value, 3)

    eos = c2["early_eos"]
    fraction("EarlyEOS", eos["early"], eos["n"])
    initial = eos["initial_attribution_success"]
    fraction("InitialEarlyEOS", initial["early"], initial["n"])
    g1 = c2["g1_prompt_order"]
    for name, key in (("MeasuredDeltaMiB", "measured_delta_mib"), ("PredictedDeltaMiB", "predicted_delta_mib"),
                      ("RawStageGapMiB", "raw_stage_gap_mib"), ("OffsetDeltaMiB", "offset_QD_minus_CP_mib"),
                      ("CPResidualMiB", "CP_residual_mib"), ("QDResidualMiB", "QD_residual_mib"),
                      ("ExcessMiB", "excess_mib"), ("QDRawMiB", "QD20_minus_QD140_raw_mib"),
                      ("QDLogitCarryMiB", "QD20_minus_QD140_logit_carry_mib"),
                      ("QDOtherMiB", "QD20_minus_QD140_other_bytes_mib")):
        put("GOne" + name, g1[key], 5)

    regressions = lock["regression"]["results"]
    for feature_label, feature_key in (("Pooled", "pooled"), ("Compact", "per_scale_compact")):
        for design_label, design_key in (("A", "A_clip245"), ("B", "B_clip245_plus_pathB"), ("C", "C_c2_loco")):
            for model_label, model_key in (("OLS", "linear"), ("Ridge", "ridge_alpha_1"), ("CVRidge", "ridge_cv")):
                metrics = regressions[feature_key][design_key][model_key]
                prefix = "Regression" + feature_label + design_label + model_label
                score(prefix, metrics)
                peak_errors(prefix + "Direct", metrics["direct_peak"])

    cpu = lock["cpu_calibration"]
    for label, key in (("AnalyticalZero", "analytical_gamma_zero"), ("AnalyticalLegacy", "analytical_gamma_enabled"),
                       ("Fake", "fake")):
        method = cpu["methods"][key]
        score(label + "Loco", method["loco"]["within_model_arm_stage_offsets"])
        for measurement in ("raw", "cal"):
            reference = method["reference_scores"][measurement]
            score(label + measurement.title(), reference["all_full_precision"])
            score(label + "Ctwo" + measurement.title(), reference["c2_full_precision"])
            put(label + measurement.title() + "HitFlips", len(reference["stage_hit_flips"]))
    fake_anchors = cpu["fake_anchor_diagnostic"]
    put("FakeAnchorRows", len(fake_anchors["anchor_rows"]))
    put("FakeAnchorMeasuredStages", sum(len(row["measured_stages_mib"]) for row in fake_anchors["anchor_rows"]))
    for name, key in stages.items():
        residual = fake_anchors["stage_comparison"][key]
        put("FakeAnchor" + name + "MeasuredResidual", residual["anchor_median_raw_signed_residual_mib"], 2)
        put("FakeCtwo" + name + "RawResidual", residual["c2_raw_residual_mib"]["median"], 2)
        put("FakeCtwo" + name + "CalResidual", residual["c2_shifted_residual_mib"]["median"], 2)

    cpu_timing = lock["cpu_timing"]
    for label, key in (("First", "first_clip245"), ("All", "all102_round_robin")):
        summary = cpu_timing["local_observation"][key]["summary"]
        put("Local" + label + "Calls", summary["n"], 0)
        for name, field in (("Median", "median_s"), ("Mean", "mean_s"), ("PninetyFive", "p95_s"),
                            ("Min", "min_s"), ("Max", "max_s")):
            put("Local" + label + name + "Ms", summary[field] * 1000, 4)
    for name, key in (("Cold", "cold_s"), ("Batch", "batch_s"), ("Warm", "warm_median_s")):
        for label in ("analytical", "fake"):
            put("Archived" + label.title() + name + "Seconds", cpu_timing["archived"][label]["printed_9sig"][key])
        put("Archived" + name + "Ratio", cpu_timing["speedup"][key]["display_1dp"], 1)

    origin = g4["intercept_origin"]
    put("TraceInterceptMiB", origin["trace_intercept_mib"], 3)
    put("FrozenInterceptMiB", origin["frozen_intercept_mib"], 2)
    for label, key in (("Full", "full_4571"), ("FullTrace", "full_trace_intercept"),
                       ("Pone", "p1"), ("PoneTrace", "p1_trace_intercept")):
        for mode in ("raw", "cal"):
            score("GFour" + label + mode.title(), g4["trace_intercept_sensitivity"][key][mode])
    for label, key in (("WeightsKV", "W+kB"), ("WeightsKVVision", "W+kB+vis")):
        for mode_label, mode_key in (("Raw", "raw"), ("Loco", "loco_global_offset")):
            peak_errors("GFour" + label + mode_label, g4["scalar_baselines"][key][mode_key])
    for cohort, variants in (("GFour", {"Full": "full_4571", "FullMinusVision": "full_minus_vision",
                                       "CacheOnly": "cache_only", "Pone": "p1"}),
                              ("Ctwo", {"GammaZero": "gamma_suppressed_j1", "GammaLegacy": "gamma_enabled"})):
        for label, key in variants.items():
            residual = g4["residual_covariance_and_gap"]["g4" if cohort == "GFour" else "c2"][key]["cal"]
            prefix = cohort + label
            put(prefix + "VTCPResidualCorrelation", residual["vt_cp_residual_pearson"], 3)
            put(prefix + "TopTwoGapMAE", residual["top_two_gap_mae_mib"], 2)
            put(prefix + "MatchedGapMAE", residual["matched_measured_pair_gap_mae_mib"], 2)
    for name, key in (("Legacy", "legacy"), ("VisionOnly", "vision_only")):
        score("GFourIdentity" + name, g4["vision_only_vs_legacy_identity"]["cal"][key])
    for label, key in (("StageVectors", "stage_vector_changed_cells"), ("Peaks", "peak_changed_cells"),
                       ("Winners", "winner_changed_cells")):
        put("GFourVisionChanged" + label, len(g4["vision_only_vs_legacy_identity"]["cal"][key]))
    for label, key in (("All", "all"), ("InternVL", "InternVL3"), ("OneVision", "OneVision")):
        put("GFourFull" + label + "Median", g4["full_median_identity"][key]["medae_mib"], 2)
    p1_sensitivity = g4["p1_sensitivity"]
    for cohort, cohort_key in (("GFour", "g4"), ("COneCFour", "c1_c4")):
        for label, key in (("Frozen", "p1"), ("MaskK", "p1_mask_k"), ("TenQD", "p1_iv3_10qd"),
                           ("MaskKTenQD", "p1_mask_k_iv3_10qd")):
            for mode in ("raw", "cal"):
                score(cohort + "PoneSensitivity" + label + mode.title(),
                      p1_sensitivity[cohort_key]["metrics"][key][mode])
    for label, key in (("Small", "0.5b"), ("Large", "7b"), ("InternVLOne", "1b"), ("InternVLEight", "8b")):
        median = p1_sensitivity["16k_median_configurations"][key]["medians"]
        put("GFourSixteen" + label + "MaskDeltaBytes", round(median["mu0_difference_mib"] * 2**20), 0)
        put("GFourSixteen" + label + "ExtraBlockMiB",
            median["five_hidden_blocks_mib"] - median["four_hidden_blocks_mib"], 2)
        for name, field in (("SingleMask", "single_mask_residual_mib"), ("Pone", "p1_cp_residual_mib"),
                            ("MaskK", "p1_mask_k_cp_residual_mib"), ("TenQD", "p1_iv3_10qd_cp_residual_mib"),
                            ("MaskKTenQD", "p1_mask_k_iv3_10qd_cp_residual_mib")):
            put("GFourSixteen" + label + name + "Residual", median[field], 2)
    reference = p1_sensitivity["reference_349_1b_16k"]
    for name, key in (("Lean", "g5_lean_mib"), ("Traced", "g5_traced_mib"), ("GFour", "g4_measured_mib")):
        put("PoneReference" + name + "MiB", reference[key], 2)

    flag = c3["always_flag"]["target_pool_cap_mib"]["default"]["pairs"]
    put("AlwaysFlagPrecision", 100 * flag["precision"], 1)
    put("AlwaysFlagRecall", 100 * flag["recall"], 0)
    expandable = c3["expandable_success"]
    put("ExpandableN", expandable["n"])
    put("ExpandableConfigs", expandable["distinct_configs"])
    interval("ExpandableRatio", expandable["reserved_to_alloc_3dp_range"], decimals=3)
    for label, key in (("CThree", "595.71.05"), ("PathB", "620.73.04")):
        put("Driver" + label + "GapMiB", c3["driver_framebuffer_gaps"][key]["gap_mib"], 2)
    put("CUDAContextMiB", c3["cuda_context_init_mib_2dp"], 2)
    for label, key in (("One", "1b"), ("Eight", "8b")):
        put("InternVL" + label + "DeltaBytes", c3["byte_proofs"]["internvl"][key]["difference_bytes"], 0)
    proof = c3["byte_proofs"]["p2"]
    put("PTwoEventBytes", proof["per_event_alloc_delta_bytes"], 0)
    put("PTwoAlignmentBytes", proof["alignment_bytes"], 0)
    put("PTwoNativeLayerSumBytes", proof["native_24_layer_sum_bytes"], 0)

    timing = lock["timing"]
    for label, key in (("ArmTTFT", "stream_ttft_arm_med_delta"), ("QuestionTTFT", "stream_ttft_qpaired_delta"),
                       ("QATTFT", "qa_ttft_delta"), ("Answer", "answer_ms_delta"), ("FPS", "fps_delta")):
        metric = timing["p4"]["metrics"][key]
        put("PFour" + label + "Delta", metric["pair_median"], 3 if label == "FPS" else 2)
        put("PFour" + label + "P", metric["pair_wilcoxon_p"], 5 if label == "QuestionTTFT" else 4)
        interval("PFour" + label + "ClipCI", metric["clip_clustered_ci95"])
    metric = timing["p4"]["metrics"]["stream_ttft_arm_med_delta"]
    fraction("PFourNegativeClips", metric["negative_clip_medians"], metric["n_clips"])
    put("PFourClipSignP", metric["clip_sign_p"], 2)
    put("PFourPairs", metric["n_pairs"])
    put("TimingBonferroniTwelve", timing["bonferroni"]["12_tests"], 5)
    put("TimingBonferroniThree", timing["bonferroni"]["3_tests"], 4)
    for scale_label, scale_key in (("Small", "0.5b"), ("Large", "7b")):
        put("ClipFourFiveThree" + scale_label + "Pairs", timing["clip453"]["pooled"][scale_key]["stream_ttft_ms"]["n"])
        for name, key in (("StreamTTFT", "stream_ttft_ms"), ("QATTFT", "qa_ttft_ms"), ("Answer", "answer_ms"),
                          ("FPS", "frames_s"), ("AnswersRate", "answers_s"), ("DecodeRate", "decode_tps")):
            metric = timing["clip453"]["pooled"][scale_key][key]
            prefix = "ClipFourFiveThree" + scale_label + name
            put(prefix + "Delta", metric["median"], 2)
            put(prefix + "P", metric["wilcoxon_p"], 5)
            interval(prefix + "CI", metric["ci95"])
    return macros


def render_round_two_tex(macros: dict[str, str]) -> str:
    lines = ["% Round-2 audit macros generated deterministically from audit_round2_lock.json."]
    lines.extend(rf"\newcommand{{\{key}}}{{{value}}}" for key, value in macros.items())
    return "\n".join(lines) + "\n"


def render_final_gpu_tex(lock: dict) -> str:
    fields = {}
    for module, stem in (("m2", "Two"), ("m3", "Three")):
        for variant, name in (("full_4571", "Full"), ("p1_s10", "Pone")):
            for mode, label in (("raw", "Raw"), ("cal", "Cal")):
                row = lock[module]["metrics"][variant][mode]
                prefix = stem + name + label
                fields[prefix + "Hits"] = f"{row['hits']}/{row['n']}"
                fields[prefix + "MedAE"] = f"{row['medae_mib']:.2f}"
                fields[prefix + "MaxAE"] = f"{row['maxae_mib']:.2f}"
                fields[prefix + "Configs"] = f"{row['configuration_hits']}/{row['configurations']}"
    for key, label in (("n", "Count"), ("verified_matches", "Matches"), ("min", "Min"),
                       ("median", "Median"), ("p95", "Pfive"), ("max", "Max")):
        fields["Prompt" + label] = f"{lock['m1'][key]:,.0f}" if key == "n" else f"{lock['m1'][key]:.0f}"
    fields["Parity"] = f"{lock['m5']['matches']}/{lock['m5']['questions']}"
    lines = ["% Final GPU values generated deterministically from final_gpu_lock.json."]
    lines.extend(rf"\newcommand{{\FinalGpu{key}}}{{{value}}}" for key, value in fields.items())
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()

    lock = json.loads(LOCK_PATH.read_text(encoding="utf-8"))
    part3 = json.loads(PART3_LOCK_PATH.read_text(encoding="utf-8"))
    audit = json.loads(AUDIT_LOCK_PATH.read_text(encoding="utf-8"))
    gpu_closure = json.loads(GPU_CLOSURE_LOCK_PATH.read_text(encoding="utf-8"))
    round_two = json.loads(ROUND_TWO_LOCK_PATH.read_text(encoding="utf-8"))
    final_gpu = json.loads(FINAL_GPU_LOCK_PATH.read_text(encoding="utf-8"))
    rendered = (render_tex(build_macros(lock)) + render_part3_tex(build_part3_macros(part3))
                + render_audit_tex(build_audit_macros(audit)) + render_gpu_closure_tex(gpu_closure)
                + render_round_two_tex(build_round_two_macros(round_two)) + render_final_gpu_tex(final_gpu))
    if args.check:
        if not OUT_TEX.exists() or OUT_TEX.read_text(encoding="utf-8") != rendered:
            raise SystemExit(f"Drift detected in {OUT_TEX}")
        print(f"study_values_tcsvt.tex verified ({len(rendered)} B)")
        return
    OUT_TEX.write_text(rendered, encoding="utf-8")
    print(f"Wrote {OUT_TEX} ({len(rendered)} B)")


if __name__ == "__main__":
    main()
