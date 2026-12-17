"""Validate Path C evidence, compute Wilson/cluster/LOCO/baseline stats, and pack ZIPs."""
from __future__ import annotations

import argparse
import json
import math
import random
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean, median
from zipfile import ZIP_DEFLATED, ZipFile

import path_c_common as c
import streaming_memory_model as m

STAGE_ORDER = ("c3", "c2", "c1", "c4")
ALL_STAGE_CHOICES = (*STAGE_ORDER, "c5", "all")
MARGIN_BINS = ((0.0, 10.0, "[0, 10)"), (10.0, 25.0, "[10, 25)"), (25.0, 50.0, "[25, 50)"), (50.0, math.inf, ">= 50"))


def _out_dir(root: Path, stage: str, dry_run: bool) -> Path:
    return root / ("path-c-mock" if dry_run else "path-c-out") / stage


def wilson_ci(hits: int, total: int, z: float = 1.959963984540054) -> list[float]:
    if total <= 0:
        return [0.0, 0.0]
    p = hits / total
    denom = 1.0 + (z * z) / total
    center = (p + (z * z) / (2.0 * total)) / denom
    half = (z / denom) * math.sqrt((p * (1.0 - p)) / total + (z * z) / (4.0 * total * total))
    return [round(max(0.0, center - half), 4), round(min(1.0, center + half), 4)]


def _read_receipt(folder: Path, job: dict) -> dict | None:
    receipt_path = folder / "receipt.json"
    if not receipt_path.is_file():
        return None
    receipt = c.read(receipt_path)
    last = receipt["attempts"][-1]
    res_path = folder / f"attempt{len(receipt['attempts'])}.json"
    c.require(c.sha_file(res_path) == last["sha256"], f"Corrupt attempt JSON {res_path}")
    data = c.read(res_path)
    c.require(data["cell"] == job["cell"] and data["mode"] == job["mode"], f"Job identity mismatch {folder}")
    return data


def _validate_worker_ok(data: dict, job: dict):
    c.require(data.get("status") == "ok", f"Expected status ok for {job['id']}")
    c.require(
        math.isfinite(data["peak_allocated_MiB"]) and data["peak_allocated_MiB"] > 0,
        f"Invalid peak_allocated_MiB in {job['id']}",
    )
    c.require(
        data["peak_reserved_MiB"] >= data["peak_allocated_MiB"],
        f"Reserved < allocated in {job['id']}",
    )
    c.require(len(data["answers"]) == len(job["schedule"]), f"Answer count mismatch in {job['id']}")
    for a in data["answers"]:
        c.require(len(a["tokens"]) >= 1, f"Empty answer tokens in {job['id']}")
    if job["mode"] == "attribution":
        c.require(bool(data["stages"]), f"Missing stage dict in {job['id']}")
        max_stage = max(v["peak_allocated_MiB"] for v in data["stages"].values())
        c.require(math.isclose(max_stage, data["peak_allocated_MiB"], rel_tol=1e-6), f"Stage max mismatch {job['id']}")


def _summarize_c3(records: list[tuple[dict, dict]]) -> dict:
    rows = []
    for job, data in records:
        alloc = data["peak_allocated_MiB"]
        res = data["peak_reserved_MiB"]
        rows.append(
            dict(
                run_id=job["run_id"],
                cell=job["cell"],
                budget=job["budget"],
                arm=job["arm"],
                repeat=job.get("repeat", 1),
                is_boundary_cell=job.get("is_boundary_cell", False),
                target_capacity_gib=job["target_capacity_gib"],
                target_pool_cap_mib=data.get("target_pool_cap_mib", job["target_capacity_mib"]),
                effective_usable_cap_mib=data.get("effective_usable_cap_mib"),
                allocator_conf=job["allocator_conf"],
                cal_peak_mib=job["cal_peak_mib"],
                headroom_vs_cal_mib=job.get("headroom_vs_cal_mib"),
                status=data["status"],
                peak_allocated_mib=round(alloc, 2),
                peak_reserved_mib=round(res, 2),
                reserved_to_alloc=round(res / alloc, 3) if alloc > 0 else None,
                stage_at_oom=data.get("stage_at_oom"),
                init_context_overhead_mib=data.get("init_context_overhead_mib"),
            )
        )
    ok_count = sum(1 for r in rows if r["status"] == "ok")
    oom_count = sum(1 for r in rows if r["status"] == "oom")
    exceeds_runs = [r for r, (job, _) in zip(rows, records) if job.get("decision") == "EXCEEDS"]
    abstain_res_exceed = [
        r for r, (job, _) in zip(rows, records)
        if job.get("decision") == "ABSTAIN"
        and job.get("measured_32g_reserved_mib") is not None
        and job["measured_32g_reserved_mib"] > job["target_capacity_mib"]
    ]
    return dict(
        total_runs=len(rows),
        ok_runs=ok_count,
        oom_runs=oom_count,
        exceeds_total=len(exceeds_runs),
        exceeds_oom=sum(1 for r in exceeds_runs if r["status"] == "oom"),
        abstain_reserved_above_cap_total=len(abstain_res_exceed),
        abstain_reserved_above_cap_def_oom=sum(
            1 for r in abstain_res_exceed if r["allocator_conf"] == "default" and r["status"] == "oom"
        ),
        abstain_reserved_above_cap_exp_ok=sum(
            1 for r in abstain_res_exceed if r["allocator_conf"] != "default" and r["status"] == "ok"
        ),
        rows=rows,
    )


def _bin_label(margin_mib: float) -> str:
    for lo, hi, lbl in MARGIN_BINS:
        if lo <= margin_mib < hi:
            return lbl
    return ">= 50"


def _cluster_bootstrap(clip_accs: list[float], clip_med_errs: list[float], seed: int = 20261217, draws: int = 10000) -> dict:
    if not clip_accs:
        return {}
    rng = random.Random(seed)
    n = len(clip_accs)
    acc_boots, err_boots = [], []
    for _ in range(draws):
        idx = [rng.randrange(n) for _ in range(n)]
        acc_boots.append(mean(clip_accs[i] for i in idx))
        err_boots.append(median(clip_med_errs[i] for i in idx))
    acc_boots.sort()
    err_boots.sort()
    return dict(
        clips=n,
        mean_clip_stage_acc=round(mean(clip_accs), 4),
        clip_stage_acc_ci95=[round(acc_boots[int(0.025 * draws)], 4), round(acc_boots[math.ceil(0.975 * draws) - 1], 4)],
        median_clip_err_mib=round(median(clip_med_errs), 2),
        clip_err_ci95=[round(err_boots[int(0.025 * draws)], 2), round(err_boots[math.ceil(0.975 * draws) - 1], 2)],
    )


def _loco_c2(cell_records: list[tuple[dict, dict, dict | None]]) -> dict:
    """Within-(model, arm) Leave-One-Clip-Out evaluation over untargeted C2 attribution cells."""
    by_cohort: dict[tuple[str, str], dict[int, list[tuple[dict, dict]]]] = defaultdict(lambda: defaultdict(list))
    for job, _lean, attr in cell_records:
        if job.get("cohort", "untargeted") != "untargeted":
            continue
        if attr is not None and attr["status"] == "ok":
            by_cohort[(job["model"], job["arm"])][int(job["sample"])].append((job, attr))

    if not by_cohort:
        return dict(clips_with_attr=0, note="Insufficient attribution clips for LOCO")

    loco_errors = []
    loco_hits = 0
    total_eval = 0
    per_cohort = {}
    clip_accs_map: dict[int, list[int]] = defaultdict(list)
    clip_errs_map: dict[int, list[float]] = defaultdict(list)

    for (model_key, arm_key), by_sample in sorted(by_cohort.items()):
        samples = sorted(by_sample)
        if len(samples) < 2:
            continue
        cell_residuals = {}
        for sid in samples:
            for job, attr in by_sample[sid]:
                cell_residuals[job["cell"]] = {
                    st: attr["stages"][st]["peak_allocated_MiB"] - job["stages_raw_mib"][st]
                    for st in c.STAGES
                }
        cohort_errs, cohort_hits = [], 0
        for held in samples:
            train_cells = [pair for sid in samples if sid != held for pair in by_sample[sid]]
            offsets = {
                st: median(cell_residuals[j["cell"]][st] for j, _ in train_cells)
                for st in c.STAGES
            }
            for job, attr in by_sample[held]:
                total_eval += 1
                meas_stages = {st: attr["stages"][st]["peak_allocated_MiB"] for st in c.STAGES}
                meas_win = max(meas_stages, key=meas_stages.get)
                meas_peak = meas_stages[meas_win]

                loco_stages = {st: job["stages_raw_mib"][st] + offsets[st] for st in c.STAGES}
                loco_win = max(loco_stages, key=loco_stages.get)
                loco_peak = loco_stages[loco_win]

                err = abs(loco_peak - meas_peak)
                hit = int(loco_win == meas_win)
                loco_errors.append(err)
                loco_hits += hit
                cohort_errs.append(err)
                cohort_hits += hit
                clip_accs_map[held].append(hit)
                clip_errs_map[held].append(err)
        per_cohort[f"{model_key}/{arm_key}"] = dict(
            clips=len(samples),
            cells=len(cohort_errs),
            loco_stage_acc=f"{cohort_hits}/{len(cohort_errs)}",
            loco_stage_wilson95=wilson_ci(cohort_hits, len(cohort_errs)),
            loco_median_abs_err_mib=round(median(cohort_errs), 2),
            loco_max_abs_err_mib=round(max(cohort_errs), 2),
        )

    sids = sorted(clip_accs_map)
    return dict(
        clips_evaluated=len(sids),
        cells_evaluated=total_eval,
        loco_stage_acc=f"{loco_hits}/{total_eval}" if total_eval else "0/0",
        loco_stage_wilson95=wilson_ci(loco_hits, total_eval),
        loco_median_abs_err_mib=round(median(loco_errors), 2) if loco_errors else None,
        loco_max_abs_err_mib=round(max(loco_errors), 2) if loco_errors else None,
        cluster_summary=_cluster_bootstrap(
            [mean(clip_accs_map[s]) for s in sids],
            [median(clip_errs_map[s]) for s in sids],
        ),
        per_cohort=per_cohort,
    )


def _c2_baselines_and_bins(pairs: list[tuple[dict, dict, dict | None]]) -> dict:
    """Compute all 5 preregistered baselines, margin bins, saturation split, subarms, controlled flips, and cluster stats."""
    prep245 = c.read(c.PARENT_PREPARED_JSON)["models"]
    offsets = c.calibration_offsets()
    clip245_cache = {}
    bins_cal = {lbl: dict(hits=0, n=0, errs=[]) for _, _, lbl in MARGIN_BINS}
    bins_raw = {lbl: dict(hits=0, n=0, errs=[]) for _, _, lbl in MARGIN_BINS}
    subarm_stats = defaultdict(lambda: dict(n=0, raw_hits=0, cal_hits=0, raw_errs=[], cal_errs=[]))
    sat_stats = defaultdict(lambda: dict(n=0, raw_hits=0, cal_hits=0, raw_errs=[], cal_errs=[]))
    by_clip_raw_hits, by_clip_cal_hits = defaultdict(list), defaultdict(list)
    by_clip_raw_errs, by_clip_cal_errs = defaultdict(list), defaultdict(list)

    obs_stages = []
    b245_errs, b245_hits = [], 0
    rule_hits = 0
    wkv_errs = []
    ctrl_rows = []
    unique_traces = set()
    n_attr = 0

    for job, lean, attr in pairs:
        if lean["status"] != "ok" or attr is None or attr["status"] != "ok":
            continue
        meas_peak = lean["peak_allocated_MiB"]
        meas_win = max(attr["stages"], key=lambda s: attr["stages"][s]["peak_allocated_MiB"])

        if job.get("cohort", "untargeted") == "controlled_schedule_flip":
            ctrl_rows.append(dict(
                cell=job["cell"],
                pair_id=job.get("pair_id"),
                sample=job["sample"],
                measured_peak_mib=round(meas_peak, 2),
                measured_stage=meas_win,
                raw_pred_stage=job["raw_stage"],
                raw_pred_mib=job["raw_peak_mib"],
                cal_pred_stage=job["cal_stage"],
                cal_pred_mib=job["cal_peak_mib"],
                raw_hit=bool(job["raw_stage"] == meas_win),
                cal_hit=bool(job["cal_stage"] == meas_win),
            ))
            continue

        n_attr += 1
        obs_stages.append(meas_win)
        unique_traces.add((int(job["sample"]), job["model"], int(job["frames"]), int(job["budget"]), job["arm"]))

        rb = _bin_label(job.get("raw_margin_mib", 0.0))
        cb = _bin_label(job.get("cal_margin_mib", 0.0))
        r_err = abs(job["raw_peak_mib"] - meas_peak)
        c_err = abs(job["cal_peak_mib"] - meas_peak)
        r_hit = int(job["raw_stage"] == meas_win)
        c_hit = int(job["cal_stage"] == meas_win)

        bins_raw[rb]["n"] += 1
        bins_raw[rb]["hits"] += r_hit
        bins_raw[rb]["errs"].append(r_err)
        bins_cal[cb]["n"] += 1
        bins_cal[cb]["hits"] += c_hit
        bins_cal[cb]["errs"].append(c_err)

        sa = subarm_stats[job.get("subarm", "all")]
        sa["n"] += 1
        sa["raw_hits"] += r_hit
        sa["cal_hits"] += c_hit
        sa["raw_errs"].append(r_err)
        sa["cal_errs"].append(c_err)

        sat_key = "saturated" if job.get("is_saturated", True) else "unsaturated"
        sb = sat_stats[sat_key]
        sb["n"] += 1
        sb["raw_hits"] += r_hit
        sb["cal_hits"] += c_hit
        sb["raw_errs"].append(r_err)
        sb["cal_errs"].append(c_err)

        sid = int(job["sample"])
        by_clip_raw_hits[sid].append(r_hit)
        by_clip_cal_hits[sid].append(c_hit)
        by_clip_raw_errs[sid].append(r_err)
        by_clip_cal_errs[sid].append(c_err)

        rule = ("chunk_prefill" if job["arm"] == "native" else "qa_decode" if int(job["budget"]) >= 16000
                else "vision_tower" if job["model"] == "0.5b" else "chunk_prefill")
        rule_hits += int(rule == meas_win)

        sig = (job["model"], job["frames"], job["budget"], job["arm"])
        if sig not in clip245_cache:
            sp245 = prep245[job["model"]]["245"]
            clip245_cache[sig] = m.prediction(
                m.Cell(245, job["model"], job["frames"], job["budget"], job["arm"]),
                sp245["schedule"],
                sp245["prefix"],
                offsets,
            )
        p245 = clip245_cache[sig]
        b245_errs.append(abs(p245["predicted_peak_MiB"] - meas_peak))
        b245_hits += int(p245["predicted_winning_stage"] == meas_win)

        mod_spec = m.MODELS[job["model"]]
        logits_flag, _, _ = m.ARMS[job["arm"]]
        logit_bytes = 0 if logits_flag else 6 * mod_spec.vocab * 196 * int(job["frames"])
        wkv_pred = (mod_spec.weights + mod_spec.kv * (13 + int(job["budget"])) + logit_bytes) / m.MIB + offsets["naive"]
        wkv_errs.append(abs(wkv_pred - meas_peak))

    ft_single_errs = []
    ft_path = c.ROOT / "results/faketensor_baseline.json"
    if ft_path.is_file():
        ft_data = c.read(ft_path)
        ft_map = {(r["model"], r["frames"], r["arm"]): r["predicted_peak_mib"] for r in ft_data.get("configs", [])}
        for job, lean, attr in pairs:
            if job.get("cohort", "untargeted") != "untargeted":
                continue
            if lean["status"] == "ok" and attr is not None and attr["status"] == "ok":
                key = (job["model"], int(job["frames"]), job["arm"])
                if key in ft_map:
                    ft_single_errs.append(abs(ft_map[key] - lean["peak_allocated_MiB"]))

    def _fmt_bins(bmap):
        out = {}
        for _, _, lbl in MARGIN_BINS:
            d = bmap[lbl]
            out[lbl] = dict(
                n=d["n"],
                stage_hits=d["hits"],
                stage_acc=f"{d['hits']}/{d['n']}" if d["n"] else "0/0",
                wilson_95_ci=wilson_ci(d["hits"], d["n"]),
                median_abs_err_mib=round(median(d["errs"]), 2) if d["errs"] else None,
            )
        return out

    def _fmt_group(gmap):
        return {
            k: dict(
                n=v["n"],
                raw_stage_acc=f"{v['raw_hits']}/{v['n']}",
                raw_wilson95=wilson_ci(v["raw_hits"], v["n"]),
                raw_median_abs_err_mib=round(median(v["raw_errs"]), 2),
                cal_stage_acc=f"{v['cal_hits']}/{v['n']}",
                cal_wilson95=wilson_ci(v["cal_hits"], v["n"]),
                cal_median_abs_err_mib=round(median(v["cal_errs"]), 2),
            )
            for k, v in gmap.items()
        }

    sids = sorted(by_clip_cal_hits)
    raw_cluster = _cluster_bootstrap([mean(by_clip_raw_hits[s]) for s in sids], [median(by_clip_raw_errs[s]) for s in sids])
    cal_cluster = _cluster_bootstrap([mean(by_clip_cal_hits[s]) for s in sids], [median(by_clip_cal_errs[s]) for s in sids])
    maj_st, maj_hits = Counter(obs_stages).most_common(1)[0] if obs_stages else (None, 0)

    return dict(
        untargeted_cells=n_attr,
        unique_trace_signatures=len(unique_traces),
        frozen_transfer_cluster_raw=raw_cluster,
        frozen_transfer_cluster_cal=cal_cluster,
        margin_bins_raw=_fmt_bins(bins_raw),
        margin_bins_cal=_fmt_bins(bins_cal),
        saturation_split=_fmt_group(sat_stats),
        subarms=_fmt_group(subarm_stats),
        controlled_schedule_flip_summary=dict(
            cells=len(ctrl_rows),
            raw_hits=sum(1 for r in ctrl_rows if r["raw_hit"]),
            cal_hits=sum(1 for r in ctrl_rows if r["cal_hit"]),
            rows=ctrl_rows,
        ),
        baselines=dict(
            majority_class=dict(
                stage=maj_st,
                n=n_attr,
                stage_acc=f"{maj_hits}/{n_attr}" if n_attr else "0/0",
                wilson_95_ci=wilson_ci(maj_hits, n_attr),
            ),
            heuristic_stage_rule=dict(
                n=n_attr,
                stage_acc=f"{rule_hits}/{n_attr}" if n_attr else "0/0",
                wilson_95_ci=wilson_ci(rule_hits, n_attr),
            ),
            clip_245_lookup=dict(
                n=n_attr,
                stage_acc=f"{b245_hits}/{n_attr}" if n_attr else "0/0",
                wilson_95_ci=wilson_ci(b245_hits, n_attr),
                median_abs_err_mib=round(median(b245_errs), 2) if b245_errs else None,
                max_abs_err_mib=round(max(b245_errs), 2) if b245_errs else None,
            ),
            weights_kv_visual_logits_offset=dict(
                n=n_attr,
                median_abs_err_mib=round(median(wkv_errs), 2) if wkv_errs else None,
                max_abs_err_mib=round(max(wkv_errs), 2) if wkv_errs else None,
            ),
            faketensor_single_forward=dict(
                n=len(ft_single_errs),
                median_abs_err_mib=round(median(ft_single_errs), 2) if ft_single_errs else None,
                max_abs_err_mib=round(max(ft_single_errs), 2) if ft_single_errs else None,
            ),
        ),
    )


def _paired_summary(pairs: list[tuple[dict, dict, dict | None]], pred_key_raw: str, stage_key_raw: str,
                    pred_key_cal: str | None = None, stage_key_cal: str | None = None) -> dict:
    raw_errs, cal_errs = [], []
    raw_hits, cal_hits, n_attr, oom_count = 0, 0, 0, 0
    rows = []
    for job, lean, attr in pairs:
        if lean["status"] == "oom":
            oom_count += 1
            rows.append(dict(cell=job["cell"], status="oom", error=lean.get("error")))
            continue
        meas_peak = lean["peak_allocated_MiB"]
        if attr is not None and attr["status"] == "ok":
            n_attr += 1
            meas_win = max(attr["stages"], key=lambda s: attr["stages"][s]["peak_allocated_MiB"])
            raw_errs.append(abs(job[pred_key_raw] - meas_peak))
            raw_hits += int(job[stage_key_raw] == meas_win)
            row = dict(
                cell=job["cell"],
                status="ok",
                measured_peak_mib=round(meas_peak, 2),
                measured_stage=meas_win,
                raw_pred_mib=round(job[pred_key_raw], 2),
                raw_pred_stage=job[stage_key_raw],
                raw_abs_err_mib=round(abs(job[pred_key_raw] - meas_peak), 2),
            )
            if pred_key_cal and stage_key_cal:
                cal_errs.append(abs(job[pred_key_cal] - meas_peak))
                cal_hits += int(job[stage_key_cal] == meas_win)
                row.update(
                    cal_pred_mib=round(job[pred_key_cal], 2),
                    cal_pred_stage=job[stage_key_cal],
                    cal_abs_err_mib=round(abs(job[pred_key_cal] - meas_peak), 2),
                )
            rows.append(row)
        else:
            raw_errs.append(abs(job[pred_key_raw] - meas_peak))
            rows.append(dict(cell=job["cell"], status=lean["status"], measured_peak_mib=round(meas_peak, 2)))

    out = dict(
        cells=len(pairs),
        ok_cells=len(pairs) - oom_count,
        oom_cells=oom_count,
        attr_cells=n_attr,
        raw_stage_acc=f"{raw_hits}/{n_attr}" if n_attr else "0/0",
        raw_stage_wilson95=wilson_ci(raw_hits, n_attr),
        raw_median_abs_err_mib=round(median(raw_errs), 2) if raw_errs else None,
        raw_max_abs_err_mib=round(max(raw_errs), 2) if raw_errs else None,
        rows=rows,
    )
    if cal_errs and n_attr:
        out.update(
            cal_stage_acc=f"{cal_hits}/{n_attr}",
            cal_stage_wilson95=wilson_ci(cal_hits, n_attr),
            cal_median_abs_err_mib=round(median(cal_errs), 2),
            cal_max_abs_err_mib=round(max(cal_errs), 2),
        )
    return out


def _pack_stage(stage: str, out_dir: Path, archive_path: Path, summary: dict):
    archive_path.parent.mkdir(parents=True, exist_ok=True)
    summary_file = out_dir / "summary.json"
    c.write(summary_file, summary)
    files = sorted(
        p for p in out_dir.rglob("*")
        if p.is_file() and p.name != "SHA256SUMS.txt" and "mock-scratch" not in p.parts
    )
    sums = [f"{c.sha_file(p)}  {stage}/{p.relative_to(out_dir).as_posix()}" for p in files]
    sums_file = out_dir / "SHA256SUMS.txt"
    sums_file.write_text("\n".join(sums) + "\n", encoding="utf-8")

    tmp = archive_path.with_suffix(".zip.tmp")
    with ZipFile(tmp, "w", compression=ZIP_DEFLATED) as zf:
        for p in files:
            zf.write(p, arcname=f"{stage}/{p.relative_to(out_dir).as_posix()}")
        zf.write(sums_file, arcname=f"{stage}/SHA256SUMS.txt")
    tmp.replace(archive_path)
    return dict(archive=str(archive_path), bytes=archive_path.stat().st_size, sha256=c.sha_file(archive_path))


def validate_and_pack(stage: str, root: Path, dry_run: bool, pack: bool = False) -> dict:
    out_dir = _out_dir(root, stage, dry_run)
    manifest = c.read(out_dir / "manifest.json")
    c.require(manifest["stage"] == stage and manifest["dry"] == dry_run, f"Manifest mismatch in {out_dir}")
    queue = c.jobs(stage)

    if stage == "c3":
        records = []
        for job in queue:
            data = _read_receipt(out_dir / job["id"], job)
            c.require(data is not None, f"Missing worker receipt: {job['id']}")
            c.require(data["status"] in ("ok", "oom"), f"Invalid status in {job['id']}")
            if data["status"] == "ok":
                _validate_worker_ok(data, job)
            records.append((job, data))
        summary = dict(stage=stage, dry=dry_run, **_summarize_c3(records))
    else:
        by_cell = defaultdict(dict)
        for job in queue:
            by_cell[job["cell"]][job["mode"]] = job
        pairs = []
        for cell, modes in by_cell.items():
            lean_job = modes["lean"]
            attr_job = modes.get("attribution")
            lean = _read_receipt(out_dir / lean_job["id"], lean_job)
            c.require(lean is not None, f"Missing lean worker: {lean_job['id']}")
            if lean["status"] == "ok":
                _validate_worker_ok(lean, lean_job)
                if attr_job is not None:
                    attr = _read_receipt(out_dir / attr_job["id"], attr_job)
                    c.require(attr is not None, f"Missing attribution worker: {attr_job['id']}")
                    if attr["status"] == "ok":
                        _validate_worker_ok(attr, attr_job)
                else:
                    attr = None
            else:
                attr = None
            pairs.append((lean_job, lean, attr))

        if stage == "c2":
            untargeted_pairs = [p for p in pairs if p[0].get("cohort", "untargeted") == "untargeted"]
            stats = _paired_summary(untargeted_pairs, "raw_peak_mib", "raw_stage", "cal_peak_mib", "cal_stage")
            stats["frozen_transfer_analysis"] = _c2_baselines_and_bins(pairs)
            stats["loco_analysis"] = _loco_c2(pairs)
            summary = dict(stage=stage, dry=dry_run, **stats)
        elif stage == "c1":
            stats = _paired_summary(
                pairs,
                "dynamic_raw_peak_mib",
                "dynamic_raw_stage",
                "dynamic_cal_peak_mib",
                "dynamic_cal_stage",
            )
            summary = dict(stage=stage, dry=dry_run, **stats)
        elif stage == "c5":
            stats = _paired_summary(pairs, "raw_peak_mib", "raw_stage", "cal_peak_mib", "cal_stage")
            summary = dict(stage=stage, dry=dry_run, **stats)
        else:
            stats = _paired_summary(pairs, "raw_peak_mib", "raw_stage")
            summary = dict(stage=stage, dry=dry_run, **stats)

    if pack:
        dest_dir = root / ("path-c-mock-archives" if dry_run else "path-c-archives")
        packed = _pack_stage(stage, out_dir, dest_dir / c.ARCHIVES[stage], summary)
        summary["packed"] = packed
        print(f"[{stage}] VALIDATED + PACKED -> {packed['archive']} ({packed['bytes']:,} B, sha256={packed['sha256'][:16]}...)", flush=True)
    else:
        print(f"[{stage}] VALIDATED OK", flush=True)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", default="all", choices=ALL_STAGE_CHOICES)
    parser.add_argument("--root", type=Path, default=c.DEFAULT)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--pack", action="store_true")
    args = parser.parse_args()

    stages = STAGE_ORDER if args.stage == "all" else (args.stage,)
    all_summaries = {}
    for stage in stages:
        all_summaries[stage] = validate_and_pack(stage, args.root.resolve(), args.dry_run, pack=args.pack)
    print(json.dumps({k: {kk: vv for kk, vv in v.items() if kk != "rows"} for k, v in all_summaries.items()}, indent=2), flush=True)


if __name__ == "__main__":
    main()
