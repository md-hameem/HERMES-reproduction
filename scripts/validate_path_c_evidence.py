"""Validate Path C evidence, compute summary stats (incl. C2 LOCO), and pack stage ZIPs."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import median
from zipfile import ZIP_DEFLATED, ZipFile

import path_c_common as c
import streaming_memory_model as m

STAGE_ORDER = ("c3", "c2", "c1", "c4")


def _out_dir(root: Path, stage: str, dry_run: bool) -> Path:
    return root / ("path-c-mock" if dry_run else "path-c-out") / stage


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
                target_capacity_gib=job["target_capacity_gib"],
                target_capacity_mib=job["target_capacity_mib"],
                allocator_conf=job["allocator_conf"],
                cal_peak_mib=job["cal_peak_mib"],
                status=data["status"],
                peak_allocated_mib=round(alloc, 2),
                peak_reserved_mib=round(res, 2),
                reserved_to_alloc=round(res / alloc, 3) if alloc > 0 else None,
                failure_stage=data.get("failure_stage"),
                init_context_overhead_mib=data.get("init_context_overhead_mib"),
            )
        )
    ok_count = sum(1 for r in rows if r["status"] == "ok")
    oom_count = sum(1 for r in rows if r["status"] == "oom")
    return dict(total_runs=len(rows), ok_runs=ok_count, oom_runs=oom_count, rows=rows)


def _loco_c2(cell_records: list[tuple[dict, dict, dict | None]]) -> dict:
    """Leave-One-Clip-Out evaluation over all observed untargeted C2 attribution cells."""
    by_sample = defaultdict(list)
    for job, lean, attr in cell_records:
        if attr is not None and attr["status"] == "ok":
            by_sample[int(job["sample"])].append((job, attr))
    samples = sorted(by_sample)
    if len(samples) < 2:
        return dict(clips_with_attr=len(samples), note="Insufficient attribution clips for LOCO")

    loco_errors, raw_errors, frozen_errors = [], [], []
    loco_stage_hits, raw_stage_hits, frozen_stage_hits = 0, 0, 0
    total_eval = 0

    # Precompute stage residuals against raw equation bytes per cell
    cell_residuals = {}
    for sid in samples:
        for job, attr in by_sample[sid]:
            res = {}
            for st in c.STAGES:
                meas = attr["stages"][st]["peak_allocated_MiB"]
                pred_raw = job["stages_raw_mib"][st]
                res[st] = meas - pred_raw
            cell_residuals[job["cell"]] = res

    per_clip = []
    for held in samples:
        train_cells = [pair for sid in samples if sid != held for pair in by_sample[sid]]
        offsets = {
            st: median(cell_residuals[j["cell"]][st] for j, _ in train_cells)
            for st in c.STAGES
        }
        clip_errs = []
        for job, attr in by_sample[held]:
            total_eval += 1
            meas_stages = {st: attr["stages"][st]["peak_allocated_MiB"] for st in c.STAGES}
            meas_win = max(meas_stages, key=meas_stages.get)
            meas_peak = meas_stages[meas_win]

            loco_stages = {st: job["stages_raw_mib"][st] + offsets[st] for st in c.STAGES}
            loco_win = max(loco_stages, key=loco_stages.get)
            loco_peak = loco_stages[loco_win]

            raw_err = abs(job["raw_peak_mib"] - meas_peak)
            cal_err = abs(job["cal_peak_mib"] - meas_peak)
            loco_err = abs(loco_peak - meas_peak)

            raw_errors.append(raw_err)
            frozen_errors.append(cal_err)
            loco_errors.append(loco_err)
            clip_errs.append(loco_err)

            raw_stage_hits += int(job["raw_stage"] == meas_win)
            frozen_stage_hits += int(job["cal_stage"] == meas_win)
            loco_stage_hits += int(loco_win == meas_win)

        per_clip.append(dict(sample=held, cells=len(clip_errs), loco_median_abs_err_mib=round(median(clip_errs), 2)))

    return dict(
        clips_evaluated=len(samples),
        cells_evaluated=total_eval,
        raw_stage_acc=f"{raw_stage_hits}/{total_eval}",
        frozen_cal_stage_acc=f"{frozen_stage_hits}/{total_eval}",
        loco_stage_acc=f"{loco_stage_hits}/{total_eval}",
        raw_median_abs_err_mib=round(median(raw_errors), 2),
        frozen_cal_median_abs_err_mib=round(median(frozen_errors), 2),
        loco_median_abs_err_mib=round(median(loco_errors), 2),
        raw_max_abs_err_mib=round(max(raw_errors), 2),
        loco_max_abs_err_mib=round(max(loco_errors), 2),
        per_clip=per_clip,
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
        raw_median_abs_err_mib=round(median(raw_errs), 2) if raw_errs else None,
        raw_max_abs_err_mib=round(max(raw_errs), 2) if raw_errs else None,
        rows=rows,
    )
    if cal_errs and n_attr:
        out.update(
            cal_stage_acc=f"{cal_hits}/{n_attr}",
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
            attr_job = modes["attribution"]
            lean = _read_receipt(out_dir / lean_job["id"], lean_job)
            c.require(lean is not None, f"Missing lean worker: {lean_job['id']}")
            if lean["status"] == "ok":
                _validate_worker_ok(lean, lean_job)
                attr = _read_receipt(out_dir / attr_job["id"], attr_job)
                c.require(attr is not None, f"Missing attribution worker: {attr_job['id']}")
                if attr["status"] == "ok":
                    _validate_worker_ok(attr, attr_job)
            else:
                attr = None
            pairs.append((lean_job, lean, attr))

        if stage == "c2":
            stats = _paired_summary(pairs, "raw_peak_mib", "raw_stage", "cal_peak_mib", "cal_stage")
            stats["loco"] = _loco_c2(pairs)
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
        else:  # c4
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
    parser.add_argument("--stage", default="all", choices=(*STAGE_ORDER, "all"))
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
