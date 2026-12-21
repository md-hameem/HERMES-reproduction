"""Verify and lock the final Part 3 archives without changing source evidence."""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import math
import statistics as stats
import zipfile
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
ARCHIVES = ROOT / "evidence/archives/part3_2026_12"
PLAN = ROOT / "docs/part3_preregistration.json"
LOCK = Path(__file__).resolve().parents[1] / "part3_numbers_lock.json"
MIB = 2**20
CURRENT = "ca9b4141c93658a48d09a629bab8cbe287cab3666591ce25e6c0d15e841a4b2e"
LEGACY = "7247fc39aa6342b8a1d8cafb4122958a023b3085090e975ba0cf0d447bdeb36d"
MODERN = "464215e76f6d531904813485c57008ed778cbc2ba26b9954f10b65aba8cc1e58"
SPECS = {
    "cpu": ("30_faketensor", 1, CURRENT),
    "g1": ("g1_timing", 72, LEGACY),
    "g2": ("g2_allocator", 35, LEGACY),
    "g3": ("g3_profiler", 16, LEGACY),
    "g4": ("g4_modern", 140, MODERN),
}
VARIANTS = (
    "legacy_445",
    "rotary_only",
    "vision_only",
    "cast_only",
    "cache_only",
    "full_4571",
)
# Historical cross-check: these three attempts were independently verified in
# the frozen Path C archives. Keep the Part 3 ingestion inputs limited to the
# five Part 3 ZIPs, their digest manifest, and the preregistration.
PATH_C_GUARDS = {
    "source": "evidence/archives/path-c-v3-2026-12-18/path_c2_untargeted.zip",
    "sha256": "b22a3e16799a606dc675fc39aa61144068e07589980a44adef2625443f2578cb",
    "attempts": [
        "c2/c2-113-0.5b-f8-kv4000-all-attribution/attempt1.json",
        "c2/c2-132-0.5b-f16-kv16000-all-attribution/attempt1.json",
        "c2/c2-ctrl1-245-0.5b-f16-kv16000-all-qd-lean/attempt1.json",
    ],
    "other_path_c_archives_guard_count": 0,
}


def require(condition, detail):
    if not condition:
        raise ValueError(detail)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def encoded(value):
    return (
        json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n"
    ).encode()


def same(a, b):
    return math.isclose(a, b, rel_tol=1e-10, abs_tol=1e-8)


def distribution(values):
    values = list(values)
    if not values:
        return {"n": 0, "min": None, "median": None, "max": None, "mean": None}
    return {
        "n": len(values),
        "min": min(values),
        "median": stats.median(values),
        "max": max(values),
        "mean": stats.mean(values),
    }


def wilson(hits, n):
    if not n:
        return None
    z = 1.959963984540054
    p = hits / n
    denom = 1 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    radius = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return [max(0.0, center - radius), min(1.0, center + radius)]


def accuracy(scores):
    errors = [s["absolute_error_mib"] for s in scores]
    hits = sum(s["hit"] for s in scores)
    return {
        "n": len(scores),
        "hits": hits,
        "accuracy": hits / len(scores),
        "wilson95": wilson(hits, len(scores)),
        "medae_mib": stats.median(errors),
        "maxae_mib": max(errors),
        "meanae_mib": stats.mean(errors),
    }


def paired_tests(deltas):
    """Two-sided exact sign and paired sign-randomization tests; zeroes are ties."""
    nonzero = [d for d in deltas if d != 0]
    positive = sum(d > 0 for d in nonzero)
    n = len(nonzero)
    k = min(positive, n - positive)
    sign_p = min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2**n)
    observed = abs(sum(nonzero))
    perm_p = (
        sum(
            abs(sum(s * d for s, d in zip(signs, nonzero, strict=True)))
            >= observed - 1e-10
            for signs in itertools.product((-1, 1), repeat=n)
        )
        / 2**n
    )
    return {
        "n": len(deltas),
        "positive": positive,
        "negative": n - positive,
        "ties": len(deltas) - n,
        "sign_p_two_sided": sign_p,
        "permutation_p_two_sided": perm_p,
        "delta": distribution(deltas),
    }


def ingest():
    raw = PLAN.read_bytes()
    require(sha(raw) == CURRENT, "Unexpected preregistration SHA")
    plan = json.loads(raw)
    outer_raw = (ARCHIVES / "sha256.json").read_bytes()
    outer = json.loads(outer_raw)
    expected_names = {f"path_d_{name}.zip" for name, _, _ in SPECS.values()}
    require(set(outer) == expected_names, "Outer manifest coverage")
    require(
        {p.name for p in ARCHIVES.glob("path_d_*.zip")} == expected_names, "ZIP set"
    )
    archives, receipts, extras = {}, {}, {}
    for group, (name, count, protocol) in SPECS.items():
        path = ARCHIVES / f"path_d_{name}.zip"
        data = path.read_bytes()
        require(sha(data) == outer[path.name], f"Outer checksum: {path.name}")
        with zipfile.ZipFile(path) as archive:
            names = archive.namelist()
            require(len(names) == len(set(names)), f"Duplicate ZIP member: {path.name}")
            require(archive.testzip() is None, f"CRC failure: {path.name}")
            manifest = json.loads(archive.read("sha256.json"))
            require(
                set(manifest) == set(names) - {"sha256.json"},
                f"Inner coverage: {path.name}",
            )
            for member, digest in manifest.items():
                require(
                    sha(archive.read(member)) == digest,
                    f"Inner SHA: {path.name}/{member}",
                )
            require(
                archive.read("protocol.json") == raw, f"Embedded protocol: {path.name}"
            )
            ids = ["cpu"] if group == "cpu" else [j["id"] for j in plan["jobs"][group]]
            auxiliary = (
                ["analytical-offsets.json", "fake-offsets.json"]
                if group == "cpu"
                else []
            )
            require(
                len(ids) == count and len(set(ids)) == count, f"Plan count: {group}"
            )
            require(
                set(names)
                == {
                    "protocol.json",
                    "sha256.json",
                    *auxiliary,
                    *(i + ".json" for i in ids),
                },
                f"Receipt coverage: {group}",
            )
            rows = {}
            for ident in ids:
                receipt = json.loads(archive.read(ident + ".json"))
                require(
                    receipt["id"] == ident and receipt["protocol"] == protocol,
                    f"Receipt identity/provenance: {group}/{ident}",
                )
                require(
                    isinstance(receipt["result"], dict)
                    and "status" in receipt["result"],
                    f"Receipt schema: {group}/{ident}",
                )
                rows[ident] = receipt
            if group == "cpu":
                extras = {n: archive.read(n) for n in auxiliary}
            archives[group] = {
                "file": path.name,
                "sha256": outer[path.name],
                "bytes": len(data),
                "internal_files": len(names),
                "sha_verified_files": len(manifest),
                "checksum_manifest_sha256": sha(archive.read("sha256.json")),
                "crc_verified_files": len(names),
                "bad": 0,
                "embedded_protocol_sha256": CURRENT,
                "receipt_protocol_sha256": protocol,
                "receipts": len(rows),
                "statuses": dict(Counter(r["result"]["status"] for r in rows.values())),
            }
            if group == "g4":
                archives[group]["dev_receipt_sha256"] = {
                    j["id"]: sha(archive.read(j["id"] + ".json"))
                    for j in plan["jobs"][group]
                    if j["mode"] == "dev_trace"
                }
            receipts[group] = rows
    require(sum(a["receipts"] for a in archives.values()) == 264, "Total receipts")
    return plan, archives, receipts, extras, sha(outer_raw)


def cpu_summary(plan, receipt, extras):
    result = receipt["result"]
    require(result["status"] == "ok" and not result["unsupported"], "CPU status")
    output = {
        "environment": {k: result[k] for k in ("cpu", "dtype", "attention", "threads")},
        "versions": receipt["versions"],
        "methods": {},
    }
    expected = [r["cell"] for r in plan["jobs"]["cpu"][5:]]
    require(len(expected) == 102 and len(set(expected)) == 102, "CPU evaluation cells")
    for method in ("analytical", "fake"):
        report = result[method]
        data = extras[method + "-offsets.json"]
        require(
            json.loads(data) == report["offsets"]
            and sha(data) == report["offset_sha256"],
            f"CPU offsets: {method}",
        )
        require(
            report["warm_repeats"] == (3 if method == "analytical" else 1), "Warm count"
        )
        require([r["cell"] for r in report["cells"]] == expected, "CPU order")
        rows = []
        for index, cell in enumerate(report["cells"]):
            row = {
                "cell": cell["cell"],
                "cohort": "sweep" if index < 16 else "extra" if index < 30 else "c2",
                "measured_mib": cell["measured"],
                "measured_stage": cell["stage"],
                "warm_s": cell["warm_s"],
                "hot_lookup_s": cell["hot_lookup_s"],
            }
            require(
                len(cell["warm_s"]) == 3 and sorted(cell["warm_s"]) == cell["warm_s"],
                "Warm schema",
            )
            if method == "fake":
                require(len(set(cell["warm_s"])) == 1, "Fake timing must be one trace")
            for mode in ("raw", "cal"):
                stages = cell[mode]
                peak = max(stages.values())
                winner = max(stages, key=stages.get)
                row[mode] = {
                    "peak_mib": peak,
                    "winner": winner,
                    "stages_mib": stages,
                    "hit": winner == cell["stage"],
                    "signed_error_mib": peak - cell["measured"],
                    "absolute_error_mib": abs(peak - cell["measured"]),
                }
            require(
                row["cal"]["hit"] == cell["hit"]
                and same(row["cal"]["absolute_error_mib"], cell["abs_error_mib"]),
                "CPU score",
            )
            require(
                all(
                    same(cell["cal"][s], v + report["offsets"][s])
                    for s, v in cell["raw"].items()
                ),
                "CPU calibration",
            )
            rows.append(row)
        groups = {
            "all": rows,
            "sweep_extra": rows[:30],
            "sweep": rows[:16],
            "extra": rows[16:30],
            "c2": rows[30:],
        }
        output["methods"][method] = {
            "offsets_mib": report["offsets"],
            "offset_sha256": report["offset_sha256"],
            "cold_process_s": report["cold_process_s"],
            "batch_wall_s": report["batch_wall_s"],
            "warm_repeats": report["warm_repeats"],
            "warm_s": distribution(r["warm_s"][1] for r in rows),
            "warm_min_s": min(r["warm_s"][0] for r in rows),
            "warm_max_s": max(r["warm_s"][2] for r in rows),
            "hot_lookup_s": distribution(r["hot_lookup_s"] for r in rows),
            "metrics": {
                k: {
                    mode: accuracy([r[mode] for r in subset]) for mode in ("raw", "cal")
                }
                for k, subset in groups.items()
            },
            "rows": rows,
            "worst_calibrated_errors": sorted(
                rows, key=lambda r: -r["cal"]["absolute_error_mib"]
            )[:10],
            "stage_misses": [r for r in rows if not r["cal"]["hit"]],
        }
    a, f = (output["methods"][m] for m in ("analytical", "fake"))
    require(
        all(
            x["measured_mib"] == y["measured_mib"]
            and x["measured_stage"] == y["measured_stage"]
            for x, y in zip(a["rows"], f["rows"], strict=True)
        ),
        "CPU matched references",
    )
    output["fake_over_analytical_time_ratio"] = {
        "cold": f["cold_process_s"] / a["cold_process_s"],
        "batch": f["batch_wall_s"] / a["batch_wall_s"],
        "warm_median": f["warm_s"]["median"] / a["warm_s"]["median"],
        "hot_median": f["hot_lookup_s"]["median"] / a["hot_lookup_s"]["median"],
    }
    output["timing_note"] = (
        "Commit 18d: analytical 3 uncached repeats; fake single batch observation repeated in the min/median/max schema. Five calibration anchors excluded; cold includes interpreter/imports."
    )
    return output


def measured_stages(result):
    return {stage: v["peak_allocated_MiB"] for stage, v in result["stages"].items()}


def g1_summary(plan, receipts):
    rows = {}
    for job in plan["jobs"]["g1"]:
        ident = job["id"]
        receipt = receipts[ident]
        r = receipt["result"]
        row = {
            "id": ident,
            "sample": job["sample"],
            "schedule": job["schedule"],
            "status": r["status"],
            "elapsed_s": receipt["elapsed_s"],
            "raw": job["raw"],
            "cal": job["cal"],
        }
        if r["status"] == "ok":
            stages = measured_stages(r)
            require(
                same(max(stages.values()), r["peak_allocated_MiB"]),
                f"G1 stage peak: {ident}",
            )
            require(
                max(stages, key=stages.get) == r["winner"], f"G1 stage winner: {ident}"
            )
            require(
                same(
                    stages["chunk_prefill"] - stages["vision_tower"], r["cp_minus_vt"]
                ),
                f"G1 gap: {ident}",
            )
            row.update(
                peak_mib=r["peak_allocated_MiB"],
                reserved_mib=r["peak_reserved_MiB"],
                winner=r["winner"],
                cp_minus_vt=r["cp_minus_vt"],
                stages_mib=stages,
                residual_mib=r["peak_allocated_MiB"] - job["cal"]["peak"],
                gap_residual_mib=r["cp_minus_vt"] - job["cal"]["cp_minus_vt"],
                first_eos=[a["first_eos"] for a in r["answers"]],
            )
        else:
            row["trace"] = r["trace"]
        rows[ident] = row

    def contrast(left, right, field, clips, null=False):
        pairs = []
        for clip in clips:
            a, b = (rows[f"{clip}-{suffix}"] for suffix in (left, right))
            pair = {
                "sample": clip,
                "left": a["id"],
                "right": b["id"],
                "left_status": a["status"],
                "right_status": b["status"],
            }
            if a["status"] == b["status"] == "ok":
                pred_field = "peak" if field == "peak_mib" else field
                delta = a[field] - b[field]
                predicted = a["cal"][pred_field] - b["cal"][pred_field]
                pair.update(
                    delta_mib=delta,
                    predicted_delta_mib=predicted,
                    delta_residual_mib=delta - predicted,
                    peak_delta_mib=a["peak_mib"] - b["peak_mib"],
                    elapsed_delta_s=a["elapsed_s"] - b["elapsed_s"],
                    winners=[a["winner"], b["winner"]],
                    predicted_winners=[a["cal"]["winner"], b["cal"]["winner"]],
                    observed_flip=a["winner"] != b["winner"],
                    predicted_flip=a["cal"]["winner"] != b["cal"]["winner"],
                )
                if null:
                    pair["null_pass"] = abs(delta) <= 1 and a["winner"] == b["winner"]
            pairs.append(pair)
        valid = [p for p in pairs if "delta_mib" in p]
        return {
            "planned_pairs": len(pairs),
            "complete_pairs": len(valid),
            "pairs": pairs,
            "tests": paired_tests([p["delta_mib"] for p in valid]),
            "elapsed_delta_s": distribution(p["elapsed_delta_s"] for p in valid),
            "peak_delta_mib": distribution(p["peak_delta_mib"] for p in valid),
            "predicted_delta_mib": distribution(
                p["predicted_delta_mib"] for p in valid
            ),
            "delta_residual_mib": distribution(p["delta_residual_mib"] for p in valid),
            "observed_flips": sum(p["observed_flip"] for p in valid),
            "predicted_flips": sum(p["predicted_flip"] for p in valid),
            "null_passes": sum(p.get("null_pass", False) for p in valid)
            if null
            else None,
        }

    primary = {
        "prompt_order": contrast("order20", "order140", "peak_mib", plan["g1"]),
        "constant_q_timing": contrast(
            "time322-344", "time326-344", "cp_minus_vt", plan["g1"]
        ),
    }
    for c in primary.values():
        c["passes_bonferroni_0_025"] = (
            c["complete_pairs"] == len(plan["g1"])
            and c["tests"]["sign_p_two_sided"] <= 0.025
        )
    return {
        "statuses": dict(Counter(r["status"] for r in rows.values())),
        "rows": list(rows.values()),
        "primary": primary,
        "nulls": {
            "saturated": contrast(
                "saturated20", "saturated140", "peak_mib", plan["g1"], True
            ),
            "constant_q": contrast(
                "time324-346", "time326-346", "cp_minus_vt", plan["g1"], True
            ),
        },
        "factorial_descriptive": {
            f"{a}_vs_{b}": contrast(a, b, "peak_mib", [245, 408])
            for a, b in (
                ("late-11", "early-11"),
                ("late-161", "early-161"),
                ("early-161", "early-11"),
                ("late-161", "late-11"),
            )
        },
        "boundary_residual_mib": distribution(
            r["gap_residual_mib"] for r in rows.values() if r["status"] == "ok"
        ),
        "note": "Elapsed seconds include worker setup and replay; clip-level sign/permutation tests use complete pairs. Significance of a tiny same-stage gap does not establish a handoff.",
    }


def segment_summary(event):
    segments = event["segments"]
    s = event["stats"]
    return {
        "reason": event["reason"],
        "stage": event["stage"],
        "operator": event["operator"],
        "segments": len(segments),
        "expandable_segments": sum(bool(x["is_expandable"]) for x in segments),
        "segment_total_mib": sum(x["total_size"] for x in segments) / MIB,
        "segment_active_mib": sum(x["active_size"] for x in segments) / MIB,
        "segment_allocated_mib": sum(x["allocated_size"] for x in segments) / MIB,
        "inactive_blocks_mib": sum(
            b["size"] for x in segments for b in x["blocks"] if b["state"] == "inactive"
        )
        / MIB,
        "largest_eligible_inactive_mib": event["largest_inactive_same_stream_pool"]
        / MIB,
        "failed_request_mib": None
        if event["failed_bytes"] is None
        else event["failed_bytes"] / MIB,
        "num_alloc_retries": s["num_alloc_retries"],
        "stats_mib": {
            k: s[k] / MIB
            for k in (
                "requested_bytes.all.current",
                "allocated_bytes.all.current",
                "allocated_bytes.all.peak",
                "active_bytes.all.current",
                "active_bytes.all.peak",
                "reserved_bytes.all.current",
                "reserved_bytes.all.peak",
                "inactive_split_bytes.all.current",
                "inactive_split_bytes.all.peak",
            )
        },
    }


def g2_summary(plan, receipts):
    rows, guards = {}, []
    for job in plan["jobs"]["g2"]:
        ident = job["id"]
        receipt = receipts[ident]
        r = receipt["result"]
        if ident.startswith("guard-"):
            events = [
                {
                    "when": e["when"],
                    "ready": e["ready"],
                    "synchronized": e["synchronized"],
                    "cos_max_ulp": max(e["cos_cached"]["max_ulp"]),
                    "sin_max_ulp": max(e["sin_cached"]["max_ulp"]),
                    "cos_hash_count": len(set(e["cos_cached"]["sha256"])),
                    "sin_hash_count": len(set(e["sin_cached"]["sha256"])),
                }
                for e in r["events"]
            ]
            guards.append(
                {
                    "id": ident,
                    "status": r["status"],
                    "candidate_status": r["candidate"]["status"],
                    "parity": r["parity"],
                    "events": events,
                    "elapsed_s": receipt["elapsed_s"],
                    "error": r["candidate"].get("error"),
                }
            )
            continue
        events = [segment_summary(e) for e in r["events"]]
        rows[ident] = {
            "id": ident,
            "budget": job["budget"],
            "cap_gib": job["cap"],
            "allocator": job["allocator"],
            "hooks": job["hooks"],
            "status": r["status"],
            "elapsed_s": receipt["elapsed_s"],
            "peak_allocated_mib": r["peak_allocated_MiB"],
            "peak_reserved_mib": r.get("peak_reserved_MiB"),
            "stage": r.get("stage"),
            "trace": r.get("trace"),
            "info": r["info"],
            "event_count": len(events),
            "events": events,
        }
    instrumentation = []
    for ident, traced in rows.items():
        if not traced["hooks"]:
            continue
        lean = rows[ident[:-1] + "0"]
        both_ok = traced["status"] == lean["status"] == "ok"
        instrumentation.append(
            {
                "traced": ident,
                "lean": lean["id"],
                "status_same": traced["status"] == lean["status"],
                "allocated_delta_mib": traced["peak_allocated_mib"]
                - lean["peak_allocated_mib"],
                "reserved_delta_mib": traced["peak_reserved_mib"]
                - lean["peak_reserved_mib"]
                if both_ok
                else None,
                "elapsed_delta_s": traced["elapsed_s"] - lean["elapsed_s"],
            }
        )
    allocator = []
    for ident, d in rows.items():
        if d["allocator"] != "default":
            continue
        e = rows[ident.replace("-default-", "-expandable-")]
        allocator.append(
            {
                "default": ident,
                "expandable": e["id"],
                "budget": d["budget"],
                "cap_gib": d["cap_gib"],
                "hooks": d["hooks"],
                "default_status": d["status"],
                "expandable_status": e["status"],
                "allocated_default_minus_expandable_mib": d["peak_allocated_mib"]
                - e["peak_allocated_mib"],
                "reserved_default_minus_expandable_mib": None
                if d["status"] != "ok" or e["status"] != "ok"
                else d["peak_reserved_mib"] - e["peak_reserved_mib"],
            }
        )
    # Successful 32K controls isolate the observed allocator-dependent span.
    span = [x for x in allocator if x["budget"] == 32000]
    return {
        "statuses": dict(Counter(r["result"]["status"] for r in receipts.values())),
        "allocator_rows": list(rows.values()),
        "guard_rows": guards,
        "instrumentation_pairs": instrumentation,
        "instrumentation": {
            "pairs": len(instrumentation),
            "status_parity": sum(r["status_same"] for r in instrumentation),
            "allocated_parity": sum(
                r["allocated_delta_mib"] == 0 for r in instrumentation
            ),
            "reserved_observed": sum(
                r["reserved_delta_mib"] is not None for r in instrumentation
            ),
            "reserved_parity": sum(
                r["reserved_delta_mib"] == 0 for r in instrumentation
            ),
        },
        "allocator_pairs": allocator,
        "rescues": sum(
            r["default_status"] == "oom" and r["expandable_status"] == "ok"
            for r in allocator
        ),
        "default_oom_pairs": sum(r["default_status"] == "oom" for r in allocator),
        "both_oom_pairs": sum(
            r["default_status"] == r["expandable_status"] == "oom" for r in allocator
        ),
        "32k_span": {
            "allocated_mib": distribution(
                r["allocated_default_minus_expandable_mib"] for r in span
            ),
            "reserved_mib": distribution(
                r["reserved_default_minus_expandable_mib"] for r in span
            ),
        },
        "guard_probe": {
            "launches": len(guards),
            "candidate_ok": sum(r["candidate_status"] == "ok" for r in guards),
            "output_parity": sum(r["parity"] for r in guards),
            "max_cos_ulp": max(e["cos_max_ulp"] for r in guards for e in r["events"]),
            "max_sin_ulp": max(e["sin_max_ulp"] for r in guards for e in r["events"]),
        },
        "note": "Twenty allocator receipts form 10 hook pairs and 10 allocator pairs; 15 independent guard launches. OOM lean receipts do not expose reserved peaks. OOM values are censored; the 32K span is measured on passing controls.",
    }


def g3_summary(plan, receipts):
    rows = []
    for j in plan["jobs"]["g3"]:
        r = receipts[j["id"]]["result"]
        row = {
            "id": j["id"],
            "status": r["status"],
            "predicted_raw_mib": j["raw"]["peak"],
            "predicted_cal_mib": j["cal"]["peak"],
            "stage": "N/A",
        }
        if r["status"] == "ok":
            require(
                r["stage"] == "N/A"
                and same(abs(r["peak_mib"] - r["measured_mib"]), r["abs_error_mib"]),
                "G3 score",
            )
            row.update(
                peak_mib=r["peak_mib"],
                measured_mib=r["measured_mib"],
                gpu_wall_s=r["gpu_wall_s"],
                probe_absolute_error_mib=r["abs_error_mib"],
                probe_signed_error_mib=r["peak_mib"] - r["measured_mib"],
                analytical_raw_error_mib=abs(j["raw"]["peak"] - r["measured_mib"]),
                analytical_cal_error_mib=abs(j["cal"]["peak"] - r["measured_mib"]),
                analytical_vs_probe_mib=abs(j["cal"]["peak"] - r["peak_mib"]),
            )
        else:
            row["trace"] = r["trace"]
        rows.append(row)
    ok = [r for r in rows if r["status"] == "ok"]
    return {
        "statuses": dict(Counter(r["status"] for r in rows)),
        "rows": rows,
        "gpu_wall_s": distribution(r["gpu_wall_s"] for r in ok),
        "errors_mib": {
            k: distribution(r[k] for r in ok)
            for k in (
                "probe_absolute_error_mib",
                "analytical_raw_error_mib",
                "analytical_cal_error_mib",
                "analytical_vs_probe_mib",
            )
        },
        "schedule_dependent_misses": sorted(
            [r for r in ok if r["probe_absolute_error_mib"] >= 99],
            key=lambda r: r["probe_absolute_error_mib"],
            reverse=True,
        ),
        "note": "Single synthetic max-shape peak comparator; stage N/A. Both probe and analytical errors use the same prior lean measured peak over the 15 successes.",
    }


def g4_summary(plan, receipts, archive):
    dev, rows = [], []
    for j in plan["jobs"]["g4"]:
        r = receipts[j["id"]]["result"]
        require(r["status"] == "ok", f"G4 status: {j['id']}")
        if j["mode"] == "dev_trace":
            resident = r["events"][0][3]
            active = r["peak_live_blocks"]["active"]
            blocks = [v[0] for ptr, v in active.items() if ptr not in resident]
            a = r["expected_a"]
            expected = Counter([a] * 5 + [4 * a] * 2 + [MIB, int(8.125 * MIB)])
            require(
                Counter(blocks) == expected, f"G4 live-block decomposition: {j['id']}"
            )
            require(sum(blocks) == 13 * a + int(9.125 * MIB), f"G4 total: {j['id']}")
            dev.append(
                {
                    "id": j["id"],
                    "model": j["model"],
                    "frames": j["frames"],
                    "arm": j["arm"],
                    "requested_hidden_states": r["requested_hidden_states"],
                    "hidden_states": r["hidden_states"],
                    "revision": r["revision"],
                    "config_sha256": r["config_sha256"],
                    "a_bytes": a,
                    "nonresident_blocks_bytes": sorted(blocks),
                    "nonresident_mib": sum(blocks) / MIB,
                    "constant_mib": (sum(blocks) - 13 * a) / MIB,
                    "peak_event": r["peak_live_blocks"]["event"],
                }
            )
            continue
        stages = measured_stages(r)
        measured = max(stages.values())
        winner = max(stages, key=stages.get)
        require(same(measured, r["peak_allocated_MiB"]), "G4 stage peak")
        row = {
            "id": j["id"],
            "sample": j["sample"],
            "model": j["model"],
            "arm": j["arm"],
            "budget": j["budget"],
            "family": "OneVision" if j["model"] in ("0.5b", "7b") else "InternVL3",
            "measured_peak_mib": measured,
            "measured_stages_mib": stages,
            "measured_winner": winner,
            "revision": r["revision"],
            "config_sha256": r["config_sha256"],
            "scores": {},
        }
        for variant in VARIANTS:
            row["scores"][variant] = {}
            for mode in ("raw", "cal"):
                p = j["components"][variant][mode]
                score = {
                    "absolute_error_mib": abs(p["peak"] - measured),
                    "hit": p["winner"] == winner,
                }
                require(
                    same(
                        score["absolute_error_mib"],
                        r["scores"][variant][mode]["absolute_error_mib"],
                    )
                    and score["hit"] == r["scores"][variant][mode]["hit"],
                    f"G4 score: {j['id']}/{variant}/{mode}",
                )
                row["scores"][variant][mode] = dict(
                    score,
                    predicted_peak_mib=p["peak"],
                    predicted_winner=p["winner"],
                    signed_error_mib=p["peak"] - measured,
                )
        full = j["components"]["full_4571"]["cal"]
        row["full_cal_stage_residual_mib"] = {
            s: full["stages"][s] - v for s, v in stages.items()
        }
        location = r["stages"]["chunk_prefill"]["location"]
        matches = [c for c in r["chunks"] if c[:3] == location]
        require(len(matches) == 1, f"G4 prefill peak location: {j['id']}")
        row["prefill_peak_k_slots"] = max(matches[0][3])
        rows.append(row)
    require(len(dev) == 12 and len(rows) == 128, "G4 counts")
    digest = sha(encoded([archive["dev_receipt_sha256"][d["id"]] for d in dev]))
    strata = {"all": rows}
    for field in ("family", "model", "arm"):
        for value in sorted({r[field] for r in rows}):
            subset = [r for r in rows if r[field] == value]
            strata[f"{field}:{value}"] = subset
            if field != "arm":
                for arm in ("native", "all"):
                    strata[f"{field}:{value}/{arm}"] = [
                        r for r in subset if r["arm"] == arm
                    ]
    metrics = {}
    paired = {}
    for label, subset in strata.items():
        metrics[label] = {
            v: {
                m: accuracy([r["scores"][v][m] for r in subset]) for m in ("raw", "cal")
            }
            for v in VARIANTS
        }
        paired[label] = {}
        for mode in ("raw", "cal"):
            pairs = [
                (r["scores"]["legacy_445"][mode], r["scores"]["full_4571"][mode])
                for r in subset
            ]
            deltas = [
                a["absolute_error_mib"] - b["absolute_error_mib"] for a, b in pairs
            ]
            paired[label][mode] = {
                "error_reduction_mib": distribution(deltas),
                "improved": sum(d > 0 for d in deltas),
                "worse": sum(d < 0 for d in deltas),
                "ties": sum(d == 0 for d in deltas),
                "fixed_stage": sum(not a["hit"] and b["hit"] for a, b in pairs),
                "lost_stage": sum(a["hit"] and not b["hit"] for a, b in pairs),
            }
    misses = [r for r in rows if not r["scores"]["full_4571"]["cal"]["hit"]]
    residuals = {}
    for model in ("0.5b", "1b", "7b", "8b"):
        subset = [r for r in rows if r["model"] == model and r["arm"] == "all"]
        residuals[model] = {}
        for budget in (784, 16000, 50000):
            group = [r for r in subset if r["budget"] == budget]
            residuals[model][str(budget)] = {
                "prefill_k_slots": distribution(
                    r["prefill_peak_k_slots"] for r in group
                ),
                "signed_prefill_residual_mib": distribution(
                    r["full_cal_stage_residual_mib"]["chunk_prefill"] for r in group
                ),
            }
        if model in ("7b", "8b"):
            points = [
                (
                    r["prefill_peak_k_slots"],
                    -r["full_cal_stage_residual_mib"]["chunk_prefill"],
                )
                for r in subset
                if r["budget"] == 50000
            ]
            fit = stats.linear_regression(*zip(*points))
            residuals[model]["50k_descriptive_fit"] = {
                "slope_mib_per_slot": fit.slope,
                "intercept_mib": fit.intercept,
                "r_squared": stats.correlation(*zip(*points)) ** 2,
                "points": [
                    {"k": k, "measured_minus_predicted_mib": v} for k, v in points
                ],
            }
    return {
        "development": {
            "rows": dev,
            "ok": len(dev),
            "decomposition": "5a + 2(4a) + 1 MiB + 8.125 MiB = 13a + 9.125 MiB",
            "approval_sha256": digest,
        },
        "prospective": {
            "rows": rows,
            "ok": len(rows),
            "oom": 0,
            "guard": 0,
            "ablation_metrics": metrics,
            "paired_full_vs_legacy": paired,
            "full_cal_stage_misses": misses,
            "prefill_residual_by_model_budget": residuals,
            "note": "Wilson intervals are cell-level descriptive intervals. No dev refit. Prefill residual = predicted minus measured; regression on observed peak k is diagnostic, not a validated correction.",
        },
    }


def build():
    plan, archives, receipts, extras, manifest_sha = ingest()
    g1 = g1_summary(plan, receipts["g1"])
    g2 = g2_summary(plan, receipts["g2"])
    g3 = g3_summary(plan, receipts["g3"])
    g4 = g4_summary(plan, receipts["g4"], archives["g4"])
    hits = []
    for group, items in receipts.items():
        for ident, receipt in items.items():
            r = receipt["result"]
            if r["status"] == "guard" and "cos_cached" in r.get("trace", ""):
                hits.append({"group": group, "id": ident, "trace": r["trace"]})
    historical = len(PATH_C_GUARDS["attempts"])
    return {
        "schema_version": 1,
        "protocol_sha256": CURRENT,
        "outer_manifest_sha256": manifest_sha,
        "archives": archives,
        "receipt_count": 264,
        "bad": 0,
        "cpu_faketensor": cpu_summary(plan, receipts["cpu"]["cpu"], extras),
        "g1_timing_causality": g1,
        "g2_allocator_instrumentation": g2,
        "g3_maxshape_probe": g3,
        "g4_modern_prospective": g4,
        "cos_cached_guard_accounting": {
            "path_c_historical": PATH_C_GUARDS,
            "path_c_count": historical,
            "part3_hits": hits,
            "part3_count": len(hits),
            "combined_count": historical + len(hits),
            "g2_probe": g2["guard_probe"],
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    rendered = encoded(build())
    if args.check:
        require(
            LOCK.read_text(encoding="utf-8") == rendered.decode("utf-8"),
            "Part 3 lock drift",
        )
        print(f"Part 3 numbers lock verified ({LOCK})")
    else:
        LOCK.write_bytes(rendered)
        print(f"Wrote {LOCK} ({len(rendered)} bytes)")


if __name__ == "__main__":
    main()
