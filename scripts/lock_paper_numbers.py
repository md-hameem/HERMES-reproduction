"""Rebuild or verify the manuscript's CPU-only numerical evidence lock."""

import argparse
import ast
import csv
import hashlib
import inspect
import re
import io
import json
from collections import Counter
from math import ceil
from pathlib import Path
from statistics import median
from unittest.mock import patch
from zipfile import ZipFile

import analyze_streamingbench_pairs as benchmark
import run_streaming_memory_completion as continuation
import run_streaming_memory_study as study
import streaming_memory_model as design

ROOT = Path(__file__).resolve().parents[1]
ARCHIVES = ROOT / "evidence/archives"
PARENT = ARCHIVES / "streaming-memory-32g-2026-12-11"
CHILD = ARCHIVES / "streaming-memory-completion-32g-2026-12-11"
OUTPUT = ROOT / "paper/numbers_lock.json"
OUTLINE = ROOT / "paper/OUTLINE.md"
SUMMARIES = {
    "gate0_logits": "fifo784-logits-control-5c50piec.zip",
    "gate0_capture": "siglip-gate0-memory-r05m6y_v.zip",
    "gate1": "streamingbench-gate1-4080-20261206T131226569754Z.zip",
    "latency_tower": "siglip-latency-453-ahz5re_0.zip",
    "latency_host": "siglip-host-453-2rmfqlbt.zip",
}


def checked(condition, description):
    if not condition:
        raise ValueError(description)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def path_hash(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def add_source(sources, key, path, members=()):
    record = dict(path=path.relative_to(ROOT).as_posix(), sha256=path_hash(path))
    if members:
        with ZipFile(path) as bundle:
            checked(bundle.testzip() is None, f"CRC failure: {path}")
            record["member_sha256"] = {name: sha(bundle.read(name)) for name in members}
    sources[key] = record


def benchmark_numbers(sources, geometry):
    archive = ARCHIVES / "HERMES_AutoDL_five_stage_evidence.zip"
    predictions = tuple(f"exports/full_{arm}_4000_predictions.csv" for arm in ("hermes", "fifo"))
    add_source(sources, "prediction_csvs", archive, predictions)
    annotations = ROOT / "data/streamingbench/streamingbench_realtime.json"
    sources["annotations"] = dict(
        path=annotations.relative_to(ROOT).as_posix(),
        sha256=sha(annotations.read_bytes().replace(b"\r\n", b"\n")),
        line_endings="LF")
    rows, _ = benchmark.load_pairs()
    groups = {"all": rows, "episodic_memory": [
        row for row in rows if row["required_ability"].lower() == "episodic memory"]}
    summary = {}
    for name, subset in groups.items():
        n = len(subset)
        count = Counter(row["outcome"] for row in subset)
        h, f = (count["both_correct"] + count[f"{arm}_only"] for arm in ("hermes", "fifo"))
        summary[name] = dict(questions=n, videos=len({row["video_id"] for row in subset}),
                             hermes_correct=h, fifo_correct=f, hermes_pct=100*h/n, fifo_pct=100*f/n,
                             delta_pp=100*(h-f)/n, outcomes=dict(count),
                             mcnemar_p=benchmark.exact_mcnemar(count["hermes_only"], count["fifo_only"]))
    paired = ROOT / "results/five_stage/full_benchmark_paired.csv"
    add_source(sources, "audited_cluster_interval", paired)
    saved, = csv.DictReader(io.StringIO(paired.read_text(encoding="utf-8-sig")))
    headline = summary["all"]
    checked((int(saved["n"]), int(saved["n_videos"]), int(saved["A_only_correct"]),
             int(saved["B_only_correct"])) == (
                 headline["questions"], headline["videos"], headline["outcomes"]["hermes_only"],
                 headline["outcomes"]["fifo_only"])
             and abs(float(saved["difference_A_minus_B_pp"]) - headline["delta_pp"]) < 1e-10,
             "Audited cluster interval input does not match reconstructed paired rows")
    headline["video_cluster_ci95_pp"] = [float(saved[f"video_cluster_CI95_{side}_pp"])
                                         for side in ("low", "high")]
    budget, = {cell.budget for cell in design.PARITY}
    fps = 0.5  # Fixed sampling rate of the archived benchmark.
    prefix = geometry["prefix_slots"]
    cutoff = (budget // geometry["visual_tokens_per_frame"]) / fps
    post = sum(float(r["query_time_s"]) > cutoff for r in rows)
    agree = sum(headline["outcomes"][k] for k in ("both_correct", "both_wrong"))
    headline.update(fps=fps, total_slots=budget + prefix, eviction_cutoff_s=cutoff,
                    post_eviction_questions=post, no_eviction_questions=len(rows)-post,
                    post_eviction_pct=100*post/len(rows), correctness_agreement=agree,
                    correctness_agreement_pct=100*agree/len(rows))
    return summary


def control_numbers(numbers, sources):
    g = numbers["gate0_logits"]
    clips = g["clips"]
    checked(len(clips) == g["valid_clips"] == g["exact_parity_clips"] and all(
        c["exact_choice_parity"] and c["same_cache_and_rope_schedule"] for c in clips),
        "Control parity failed")
    totals = {}
    with ZipFile(ARCHIVES / SUMMARIES["gate0_logits"]) as z:
        for arm in clips[0]["comparison_order"]:
            winners = set()
            for c in clips:
                i = c["sample_id"]
                path = f"{i}/{arm}/{i}/fifo784/stages.csv"
                stages = csv.DictReader(io.StringIO(z.read(path).decode("utf-8-sig")))
                winner = max(stages, key=lambda row: float(row["peak_allocated_mib"]))
                winners.add(winner["stage"])
            stage, = winners
            checked(stage == ("vision_tower" if arm == "logits16" else "chunk_prefill"),
                    "Control peak changed")
            totals[arm] = dict(stage=stage, forwards=sum(c["measured_visual_forwards"][arm] for c in clips),
                               seconds=sum(c["arms"][arm]["total_chunk_prefill_s"] for c in clips))
    g["profile"] = totals
    g["matched_questions"] = sum(c["question_count"] for c in clips)
    g["prefill_reduction_pct"] = 100*(1-totals["logits16"]["seconds"]/totals["baseline16"]["seconds"])
    with ZipFile(ARCHIVES / SUMMARIES["gate1"]) as z:
        raw = z.read("focal_predictions.csv")
    sources["gate1"]["member_sha256"]["focal_predictions.csv"] = sha(raw)
    rows = list(csv.DictReader(io.StringIO(raw.decode("utf-8-sig"))))
    checked(len({r["sample_id"] for r in rows}) == len(rows) == sum(
        v["questions"] for v in numbers["gate1"].values()), "Unexpected focal cohort")
    for ability, stats in numbers["gate1"].items():
        group = [r for r in rows if r["required_ability"] == ability]
        for key in ("fifo784_minus_fifo4k", "hermes784_minus_fifo784"):
            a, b = key.split("_minus_")
            pairs = Counter((int(r[a+"_correct"]), int(r[b+"_correct"])) for r in group)
            comp = stats["comparisons"][key]
            checked((pairs[1,0], pairs[0,1]) == (comp["wins"], comp["losses"]) and
                    benchmark.exact_mcnemar(pairs[1,0], pairs[0,1]) == comp["mcnemar_p"],
                    "Gate 1 discordance changed")
    baseline = median(float(r["fifo4k_peak_allocated_mib"]) for r in rows)
    delta = median(float(r["fifo784_peak_allocated_mib"])-float(r["fifo4k_peak_allocated_mib"]) for r in rows)
    numbers["gate1_focal"] = dict(questions=len(rows), baseline_mib=baseline, reduction_pct=-100*delta/baseline,
        slower=sum(float(r["hermes784_ttft_s"]) > float(r["fifo784_ttft_s"]) for r in rows),
        recovered=sum(r["required_ability"] == "episodic memory" and
            (r["fifo4k_correct"], r["fifo784_correct"], r["hermes784_correct"]) == ("1","0","1") for r in rows))


def probe_numbers(parent, sources):
    archive = PARENT / "run.zip"
    with ZipFile(archive) as bundle:
        rows = json.loads(bundle.read("run/preflight.json"))["rows"]
    probe = []
    for row in rows:
        item = {key: row[key] for key in ("slots", "stage", "entry_MiB", "peak_allocated_MiB",
                                          "peak_reserved_MiB", "kernels")}
        if "score_tensor_shapes" in row:
            sizes = [elements(shape) for group in row["score_tensor_shapes"] for shape in group]
            item["retained_score_tensor_payload_mib"] = 2 * sum(sizes) / design.MIB
        probe.append(item)
    historical = ROOT / "evidence/autodl_2026-10-25/exports/efficiency/autodl_50_efficiency_summary.csv"
    add_source(sources, "historical_50k_summary", historical)
    with historical.open(newline="", encoding="utf-8-sig") as stream:
        history = {int(r["kv_budget"]): float(r["max_reported_peak_allocated_gb"]) * 1024
                   for r in csv.DictReader(stream) if int(r["kv_budget"]) in (4000, 50000)}
    kv_delta = (max(history) - min(history)) * design.MODELS["0.5b"].kv / design.MIB
    return dict(stages=probe, historical_peak_allocated_mib=history,
                historical_saturated_kv_delta_mib=kv_delta,
                historical_residual_mib=history[50000]-history[4000]-kv_delta,
                runtime=parent.hardware)


def elements(shape):
    size = 1
    for dimension in shape:
        size *= dimension
    return size


def merged_numbers(sources):
    parent_zip, child_zip = PARENT / "run.zip", CHILD / "completion_run.zip"
    for key, path, members in (
        ("parent", parent_zip, ("run/preflight.json", "run/calibration.json")),
        ("completion", child_zip, ("run/provenance.json", "run/sweep.json", "run/parity.json",
                                   "run/completion.json"))):
        add_source(sources, key, path, members)
    for key, path in (("prepared", PARENT / "prepared.json"), ("parent_receipt", PARENT / "archive.json"),
                      ("completion_receipt", CHILD / "completion_archive.json")):
        add_source(sources, key, path)
    checked(study.read_json(PARENT / "archive.json")["sha256"] == sources["parent"]["sha256"],
            "Parent archive receipt differs")
    prepared_path = PARENT / "prepared.json"
    expected = study.read_json(prepared_path)["source_sha256"]
    verified = {}
    for name, digest in expected.items():
        raw = (ROOT / name).read_bytes()
        checked(digest in (sha(raw), sha(raw.replace(b"\r\n", b"\n"))),
                f"Pinned source differs beyond checkout line endings: {name}")
        verified[name] = digest
    # Match the archived Linux bytes on Windows checkouts without rewriting any runtime source.
    checked(set(verified) == set(study.source_fingerprint()), "Pinned runtime path set differs")
    with patch.object(study, "source_fingerprint", return_value=verified):
        parent = continuation.Parent(parent_zip, prepared_path)
    offsets = parent.calibration["offsets_MiB"]
    receipt = study.read_json(CHILD / "completion_archive.json")
    checked(receipt["sha256"] == sources["completion"]["sha256"] and receipt["status"] == "complete"
            and receipt["parent_archive_sha256"] == continuation.PARENT_SHA, "Completion receipt differs")
    with ZipFile(child_zip) as bundle:
        def read(name):
            return json.loads(bundle.read(f"run/{name}.json"))
        provenance = read("provenance")
        checked(provenance["parent_archive_sha256"] == continuation.PARENT_SHA
                and provenance["runtime_source_sha256"] == parent.manifest["source_sha256"]
                and provenance["parent_session"] == parent.session
                and bundle.read("run/calibration.json") == parent.members["calibration.json"]
                and provenance["frozen_calibration_sha256"] == sha(parent.members["calibration.json"])
                and bundle.read("run/prepared.json") == parent.prepared_bytes
                and read("hardware") == parent.hardware, "Completion provenance differs")
        for name in bundle.namelist():
            if name.endswith("/receipt.json"):
                raw = bundle.read(name.removesuffix("/receipt.json") + "/worker.json")
                checked(json.loads(bundle.read(name)) == dict(sha256=sha(raw), returncode=0)
                        and json.loads(raw)["hardware"] == parent.hardware, f"Worker receipt differs: {name}")
        sweep = read("sweep")
        score = study.score_sweep(sweep["rows"])
        checked(all(sweep[key] == value for key, value in score.items()),
                "Frozen sweep scoring differs")
        checked(score["error_gate_pass"] and score["beats_naive"], "Frozen sweep did not pass")
        results = []
        for cell, row in zip(design.SWEEP, sweep["rows"], strict=True):
            forecast = parent.prediction(cell)
            checked(row["cell"] == cell.key and row["prediction"] == forecast, "Forecast or matrix differs")
            base = f"cells/{cell.key}"
            lean = (read(f"{base}/lean/worker") if cell == continuation.NATIVE
                    else parent.replay(cell, "lean"))
            attr = (read(f"{base}/attribution/worker") if cell.capacity_boundary
                    else parent.replay(cell, "attribution"))
            study.assert_parity(lean, attr)
            peaks = continuation.stage_peaks(attr)
            peak, reserved = (lean[k] for k in ("peak_allocated_MiB", "peak_reserved_MiB"))
            error = abs(peak - forecast["predicted_peak_MiB"])
            item = dict(cell=cell.key, sample=cell.sample, model=cell.model, frames=cell.frames,
                        kv_budget=cell.budget, arm=cell.arm, allocated_mib=peak, reserved_mib=reserved,
                        observed_stage=max(peaks, key=peaks.get), observed_stages_mib=peaks,
                        error_mib=error, error_pct=100*error/peak,
                        signed_error_mib=forecast["predicted_peak_MiB"] - peak,
                        reserved_to_allocated=reserved / peak,
                        peak_spread_mib=reserved - peak,
                        naive_error_mib=abs(peak-forecast["naive_baseline_MiB"]),
                        scored=cell != continuation.NATIVE, capacity_boundary=cell.capacity_boundary,
                        within_limits=row.get("within_limits"), **forecast)
            checked((row["peak_allocated_MiB"], row["peak_reserved_MiB"], row["observed_stage"])
                    == (peak, reserved, item["observed_stage"]), "Merged row differs from workers")
            results.append(item)
        parity = {}
        for left, right in zip(design.PARITY[::2], design.PARITY[1::2], strict=True):
            a, b = (parent.parity[cell.key] if cell.sample == 245 else read(f"cells/{cell.key}/lean/worker")
                    for cell in (left, right))
            study.assert_parity(a, b)
            counts = parity.setdefault(left.model, dict(pairs=0, greedy=0, choices=0))
            for x, y in zip(a["answers"], b["answers"], strict=True):
                counts["pairs"] += 1
                counts["greedy"] += x["tokens"] == y["tokens"]
                counts["choices"] += x["choice"] == y["choice"]
        totals = {key: sum(row[key] for row in parity.values()) for key in ("pairs", "greedy", "choices")}
        checked(totals == dict(pairs=100, greedy=100, choices=100) and read("completion")["status"] == "complete",
                "Completion or exact parity gate differs")
        anchor = [parent.read(f"cells/{cell.key}/result.json") for cell in design.ANCHOR]
        reference = anchor[0]["peak_allocated_MiB"]
        capacity = []
        for cell in results:
            if cell["model"] == "7b" and cell["kv_budget"] in (784, 50000):
                capacity.append(dict(cell=cell["cell"], allocated_mib=cell["allocated_mib"],
                                     reserved_mib=cell["reserved_mib"], thresholds=[
                    dict(mib=limit, allocated_below=cell["allocated_mib"] < limit,
                         reserved_below=cell["reserved_mib"] < limit) for limit in (16384, 24576)]))
        return dict(
            runtime=parent.hardware,
            dtype=parent.replay(design.ANCHOR[0], "lean")["dtype"],
            calibration_sample=design.ANCHOR[0].sample,
            calibration_frames=design.ANCHOR[0].frames, calibration_budget=design.ANCHOR[0].budget,
            calibration_offsets_mib=offsets,
            anchors=[dict(arm=cell.arm, allocated_mib=row["peak_allocated_MiB"],
                          reserved_mib=row["peak_reserved_MiB"], stage=row["observed_stage"],
                          rope_rows=row["peak_rope"]["rope_rows_at_peak"],
                          allocated_reduction_pct=100*(reference-row["peak_allocated_MiB"])/reference)
                     for cell, row in zip(design.ANCHOR, anchor, strict=True)],
            sweep=results, sweep_diagnostics=sweep_diagnostics(results, offsets["naive"]),
            capacity_boundaries=capacity, numeric_gate=score,
            calibration_sha256=provenance["frozen_calibration_sha256"],
            guard_log_member=f"run/cells/{continuation.FULL.key}/attribution/worker.log",
            all_summary=sweep_metrics(results),
            scored_summary=sweep_metrics([row for row in results if row["scored"]]),
            parity=dict(clips=list(design.HOLDOUT), distinct_questions=read("parity")["questions"],
                        budget=design.PARITY[0].budget,
                        per_backbone=parity, total=totals, trace_pairs=len(design.PARITY) // 2),
            continuation_elapsed_before_archive_s=read("completion")["elapsed_s"],
            probe=probe_numbers(parent, sources))


def sweep_metrics(rows):
    return dict(cells=len(rows), stages_correct=sum(r["predicted_winning_stage"] == r["observed_stage"]
                                                   for r in rows),
                median_error_mib=median(r["error_mib"] for r in rows),
                max_error_mib=max(r["error_mib"] for r in rows),
                max_error_pct=max(r["error_pct"] for r in rows),
                naive_median_error_mib=median(r["naive_error_mib"] for r in rows),
                naive_max_error_mib=max(r["naive_error_mib"] for r in rows))


def sweep_diagnostics(rows, naive_offset):
    def signed(subset):
        errors = [row["signed_error_mib"] for row in subset]
        return dict(cells=len(errors), underestimates=sum(error < 0 for error in errors),
                    min_mib=min(errors), max_mib=max(errors), median_mib=median(errors))

    scales = {row["model"] for row in rows}
    large_scale = max(scales, key=lambda name: float(name.rstrip("b")))
    large_rows = [row for row in rows if row["model"] == large_scale]
    low_ratio, high_ratio = (extreme(rows, key=lambda row: row["reserved_to_allocated"])
                             for extreme in (min, max))
    exception, = (row for row in rows if row["naive_error_mib"] < row["error_mib"])
    handoff, = (row for row in large_rows if row["arm"] == "all"
                and row["scored"] and not row["capacity_boundary"]
                and row["observed_stage"] == "qa_decode")
    gaps = {}
    for row in rows:
        first, second, *_ = sorted(row["observed_stages_mib"].values(), reverse=True)
        gaps[row["cell"]] = first - second
    tightest = min(gaps, key=gaps.get)
    return dict(
        overall_signed=signed(rows),
        signed_by_scale={scale: signed([row for row in rows if row["model"] == scale])
                         for scale in sorted(scales)},
        large_signed_by_stage={stage: signed([row for row in large_rows if row["observed_stage"] == stage])
                               for stage in sorted({row["observed_stage"] for row in large_rows})},
        stage_counts=dict(Counter(row["observed_stage"] for row in rows)),
        smallest_absolute_mib=min(row["error_mib"] for row in rows),
        minimum_stage_gap_mib=gaps[tightest], minimum_stage_gap_cell=tightest,
        ratio_min_cell=low_ratio["cell"], ratio_max_cell=high_ratio["cell"],
        maximum_peak_spread_mib=max(row["peak_spread_mib"] for row in rows),
        handoff_cell=handoff["cell"],
        handoff_short_decode_gap_mib=exception["observed_stages_mib"]["chunk_prefill"]
        - exception["observed_stages_mib"]["qa_decode"],
        handoff_long_decode_gap_mib=handoff["observed_stages_mib"]["qa_decode"]
        - handoff["observed_stages_mib"]["chunk_prefill"],
        naive_exception_measured_nonbase_mib=exception["allocated_mib"]
        - (exception["naive_baseline_MiB"] - naive_offset),
    )


def gate_limits():
    tree = ast.parse(inspect.getsource(study.score_sweep))
    assignment, = (node for node in ast.walk(tree) if isinstance(node, ast.Assign)
                   and ast.unparse(node.targets[0]) == "row['within_limits']")
    absolute, relative = assignment.value.values
    return {"absolute_mib": ast.literal_eval(absolute.comparators[0]),
            "relative_pct": 100 * ast.literal_eval(relative.comparators[0].left)}


def rope_preregistration(sources):
    path = ROOT / "docs/research_log.md"
    entry = path.read_text(encoding="utf-8").split("## 108.", 1)[1].split("\n## ", 1)[0]
    line, = (line for line in entry.splitlines() if line.startswith("**Task A execution status"))
    sharing, combined = (list(map(int, bounds)) for bounds in re.findall(r"(\d+)–(\d+) MiB", line))
    sources["rope_preregistration"] = dict(path=path.relative_to(ROOT).as_posix(),
                                           section=108, sha256=sha(line.encode("utf-8")))
    return {"sharing_mib": sharing, "combined_mib": combined}


def intervention_evidence(numbers, sources):
    report = ROOT / "docs/reports/2026-12-08 gate1 episodic regression forensics.md"
    report_text = report.read_text(encoding="utf-8")
    sources["episodic_forensics"] = dict(path=report.relative_to(ROOT).as_posix(),
                                        sha256=sha(report_text.encode("utf-8")), line_endings="LF")
    findings = report_text.split("## Visual findings", 1)[1].split("## Vision tower audit", 1)[0]
    cases = [line.split("|")[1:-1] for line in findings.splitlines()
             if line.startswith("|") and line.split("|")[1].strip().isdigit()]
    assessed = [row[2].strip() for row in cases]
    losses = numbers["gate1"]["episodic memory"]["comparisons"]["fifo784_minus_fifo4k"]["losses"]
    checked(len(assessed) == losses and set(assessed) <= {"Yes", "No"},
            "Complete-eviction audit differs from the archived discordances")

    clip = design.ANCHOR[0].sample
    gate_key = f"{clip}/tensor_gate.json"
    capture_path = ARCHIVES / SUMMARIES["gate0_capture"]
    with ZipFile(capture_path) as bundle:
        raw_gate = bundle.read(gate_key)
    sources["gate0_capture"]["member_sha256"][gate_key] = sha(raw_gate)
    gate = json.loads(raw_gate)
    checked(gate["status"] == "BIT_EXACT", "Vision tensor gate did not pass")
    native, capture = (gate["checks"][arm] for arm in ("logits16", "encoder_capture"))
    for field in ("shape", "dtype", "input_sha256", "tensor_sha256", "pooled_sha256"):
        checked(native[field] == capture[field], f"Vision gate {field} differs")

    trace_key = "423/fifo784.json"
    with ZipFile(ARCHIVES / SUMMARIES["gate1"]) as bundle:
        raw_trace = bundle.read(trace_key)
    sources["gate1"]["member_sha256"][trace_key] = sha(raw_trace)
    trace = json.loads(raw_trace)
    chunks = trace["chunks"]
    widths = trace["visual_token_widths"]
    physical = logical = chunks[0]["slots"][0] - widths[0]
    tokens_per_frame = {width // (chunk["stop"] - chunk["start"])
                        for chunk, width in zip(chunks, widths, strict=True)}
    tokens_per_frame, = tokens_per_frame
    threshold = numbers["gate0_capture"]["clips"][0]["arms"]["logits16"]["provenance"]["rope_threshold"]
    precompaction_lengths = []
    for chunk, width in zip(chunks, widths, strict=True):
        retained, = set(chunk["slots"])
        logical += width
        if physical + width > retained and logical - 1 > threshold:
            precompaction_lengths.append(logical)
            logical = retained
        physical = retained
    stage_ast = ast.parse(inspect.getsource(design.stage_bytes)).body[0]
    initial_rows, = (ast.literal_eval(node.value) for node in stage_ast.body
                     if isinstance(node, ast.Assign) and ast.unparse(node.targets[0]) == "capacity")
    return dict(complete_eviction_cases=assessed.count("Yes"), reviewed_regressions=len(assessed),
                vision_state_count=native["states_returned"], vision_gate_shape=native["shape"],
                vision_dtype=native["dtype"], vision_tensor_gate=gate["status"],
                prefix_slots=chunks[0]["slots"][0] - widths[0], visual_tokens_per_frame=tokens_per_frame, rope_initial_rows=initial_rows,
                rope_compaction_threshold=threshold, rope_trace_sample=trace["sample_id"],
                rope_precompaction_rows=max(precompaction_lengths),
                decoder_layer_counts={key: cfg.layers for key, cfg in design.MODELS.items()},
                calibration_model=design.ANCHOR[0].model)


def session_a(numbers, sources):
    """Replay the registered CPU validator against the immutable worker receipts."""
    from pathlib import PurePosixPath
    from tempfile import TemporaryDirectory
    from types import SimpleNamespace
    import path_b_common as common
    import run_path_b_study as runner
    import validate_path_b_evidence as validator
    import fetch_path_b_assets as assets

    protocol = ROOT / "docs/reports/2026-12-13 Path B CPU preregistration.md"
    raw = protocol.read_bytes().replace(b"\r\n", b"\n")
    sources["session_protocol"] = dict(path=protocol.relative_to(ROOT).as_posix(),
                                       sha256=sha(raw), line_endings="LF")
    confidence = int(re.search(rb"percentile (\d+)% intervals", raw)[1])
    folder = ARCHIVES / "path-b-32g-2026-12-13"
    archive = folder / "path_b_32g_run.zip"
    receipt = archive.with_suffix(".json")
    meta = common.read(receipt)
    checked(path_hash(archive) == meta["sha256"] ==
            "1dee2f08bfb2ba783f6c571ecab01e5915f9b78fcd42ec39048a46212fd42956"
            and archive.stat().st_size == meta["bytes"] and not meta["dry"]
            and meta["calibration"] == numbers["merged"]["calibration_sha256"], "Session A identity")
    add_source(sources, "session_a", archive, ("manifest.json", "summary.json"))
    add_source(sources, "session_a_receipt", receipt)
    with TemporaryDirectory() as tmp, ZipFile(archive) as z:
        root = Path(tmp)
        z.extractall(root)
        manifest = common.read(root/"manifest.json")
        hw = manifest["hardware"]
        checked(all(hw[k] == numbers["merged"]["runtime"][k]
                    for k in ("gpu", "torch", "cuda", "transformers", "source_sha256")), "Runtime drift")
        prepared = manifest["prepared"]
        checked({k: v[:2] for k, v in prepared["assets"].items()} == assets.expected()
                and prepared["packages"] == assets.PIN, "Session A inputs")
        # Reconstruct Linux job identifiers on Windows without modifying archived jobs.
        spec = runner.spec
        with patch.object(common, "frozen", return_value=common.frozen()), patch.object(
                runner, "output", return_value=root), patch.object(
                runner, "spec", lambda r, m, _: spec(r, m, PurePosixPath("/root/autodl-tmp"))):
            result = validator.validate(SimpleNamespace(root=root, mode=common.MODES[0], dry_run=False))
        checked(result == common.read(root/"summary.json"), "Session A summary differs")
        retries = sum(len(common.read(p)["attempts"])-1 for p in root.glob("*/receipt.json"))
        memory = {r["cell"]: r for r in result["memory"]}
        rows = []
        for plan in manifest["plan"]["B1"]:
            k = plan["cell"]
            r = memory[k]
            stages = common.read(root/(k+"-attribution")/"attempt1.json")["stages"]
            peaks = sorted(v["peak_allocated_MiB"] for v in stages.values())
            pred_sorted = sorted(plan["stages_MiB"].values(), reverse=True)
            stage_errs = {st: plan["stages_MiB"][st] - stages[st]["peak_allocated_MiB"] for st in stages}
            rows.append(dict(plan | r, signed_error_mib=r["predicted"]-r["allocated"],
                             margin=peaks[-1]-peaks[-2], pred_margin=pred_sorted[0]-pred_sorted[1],
                             stage_errors_mib=stage_errs,
                             error_mib=r["abs_error"], error_pct=r["pct"],
                             observed_stage=r["observed"], naive_error_mib=abs(plan["naive_baseline_MiB"]-r["allocated"])))
        brackets = list(zip(rows[:-2:2], rows[1:-2:2], strict=True))
        checked(all(a["sample"] == b["sample"] and a["observed"] != b["observed"] and
                    a["budget"] < b["budget"] for a,b in brackets), "Bracket change")
        a,b = rows[-2:]
        checked(all(a[k] == b[k] for k in ("model","frames","budget","arm"))
                and a["observed"] != b["observed"], "Schedule contrast")
        checked(not retries and all(r["stage_match"] and r["within_limits"] for r in rows), "B1 gates")
        latency = result["latency"]
        plan = manifest["plan"]["B2a"]
        answers = [common.read(p)["answers"] for p in root.glob("*-pair*-native/attempt1.json")]
        cached = sum(a["frames"] == 0 for group in answers for a in group)
        checked(not cached and len({len(g) for g in answers}) == 1, "Latency strata")
        # Reconstruct all 12 repeat pairs per scale for exact pooled Wilcoxon signed-rank tests.
        lat_pairs = {}
        for job in common.jobs(common.MODES[0]):
            if job["mode"] == "latency":
                lat_pairs.setdefault((job["model"], job["pair"]), {})[job["arm"]] = common.read(root / job["id"] / "attempt1.json")
        pooled = {}
        for m_name in plan["models"]:
            pooled[m_name] = {}
            for metric in ("stream_ttft_ms", "qa_ttft_ms", "answer_ms", "decode_tps", "frames_s", "answers_s"):
                diffs = []
                for idx in range(1, plan["pairs"] + 1):
                    pair = lat_pairs[m_name, idx]
                    if metric in ("frames_s", "answers_s"):
                        diffs.append(pair["all"][metric] - pair["native"][metric])
                    else:
                        diffs.append(median(a[metric] - n[metric]
                                            for n, a in zip(pair["native"]["answers"], pair["all"]["answers"], strict=True)))
                pooled[m_name][metric] = dict(n=len(diffs), median=median(diffs),
                                              wilcoxon_p=exact_wilcoxon_p(diffs))
        orders = latency["orders"]
        model = plan["models"][-1]
        rates = [orders[f"{model}/{o}-first/replay"]["frames_s"] for o in ("native","all")]
        ttft = [orders[f"{model}/{o}-first/visual"]["stream_ttft_ms"]["delta_ci"][0] for o in ("native","all")]
        latency.update(plan=plan, confidence=confidence, cached=cached, questions=len(answers[0]),
                       approx_ms=round(-median(ttft), -2),
                       fps_pct=[100*r["delta_ci"][0]/r["native"] for r in rates],
                       pooled=pooled)
        parent = common.read(PARENT/"prepared.json")
        old = numbers["merged"]["sweep"]
        clips = sorted({r["sample"] for r in rows})
        times = {str(i): parent["models"][model][str(i)]["schedule"][-1][0]
                 for i in set(clips) | {r["sample"] for r in old}}
        return dict(hardware=hw, retries=retries, workers=result["workers"], latency=latency,
                    clips=clips, last_questions=times, rows=rows, brackets=len(brackets),
                    summary=sweep_metrics(rows), combined_correct=sweep_metrics(rows+old)["stages_correct"],
                    combined_cells=len(rows+old))


def exact_wilcoxon_p(diffs):
    """Two-sided exact Wilcoxon signed-rank p-value without SciPy."""
    nonzero = sorted((abs(d), d > 0) for d in diffs if d != 0)
    m = len(nonzero)
    if not m:
        return 1.0
    ranks = []
    i = 0
    while i < m:
        j = i + 1
        while j < m and nonzero[j][0] == nonzero[i][0]:
            j += 1
        mid = (i + 1 + j) / 2.0
        ranks.extend((mid, nonzero[k][1]) for k in range(i, j))
        i = j
    total = sum(r for r, _ in ranks)
    w_pos = sum(r for r, pos in ranks if pos)
    target = min(w_pos, total - w_pos)
    r_vals = [r for r, _ in ranks]
    extreme = 0
    for mask in range(1 << m):
        s = sum(r_vals[k] for k in range(m) if (mask >> k) & 1)
        if min(s, total - s) <= target + 1e-12:
            extreme += 1
    return min(1.0, extreme / (1 << m))


def diagnostics(numbers):
    """Retrospective comparisons. Never update the frozen forecast or fit on test cells."""
    merged = numbers["merged"]
    src = numbers["sources"]
    prep = json.loads((ROOT / src["prepared"]["path"]).read_bytes())["models"]
    geometry = numbers["intervention_evidence"]
    tokens = geometry["visual_tokens_per_frame"]
    cutoff = numbers["session_a"]["rows"][-1]["budget"]  # fixed-configuration test budget
    small = geometry["calibration_model"]

    with ZipFile(PARENT / "run.zip") as bundle:
        stage_arm_residuals = []
        for cell in design.ANCHOR:
            attr = json.loads(bundle.read(f"run/cells/{cell.key}/attribution/worker.json"))
            spec = prep[cell.model][str(cell.sample)]
            raw = design.prediction(cell, spec["schedule"], spec["prefix"], design.ZERO)
            for st in design.STAGES:
                stage_arm_residuals.append(attr["stages"][st]["peak_allocated_MiB"] - raw["stages_MiB"][st])
    global_offset = median(stage_arm_residuals)
    global_offsets = {st: global_offset for st in design.STAGES} | {"naive": 0.0}

    def scalar(cell):
        model = design.MODELS[cell.model]
        r = tokens * cell.frames if cell.arm == "native" else 1
        return (model.weights + model.kv * (geometry["prefix_slots"] + cell.budget)
                + 6 * model.vocab * r) / design.MIB

    anchor = {r["arm"]: r["allocated_mib"] for r in merged["anchors"]}
    intercept = median(anchor[c.arm] - scalar(c) for c in design.ANCHOR)
    ft_path = ROOT / "results/faketensor_baseline.json"
    add_source(src, "faketensor_baseline", ft_path)
    ft = json.loads(ft_path.read_bytes())
    ft_sweep = {r["cell"]: r for r in ft["sweep"]["cells"]}
    ft_extra = {r["cell"]: r for r in ft["extra"]["cells"]}
    checked(
        len(ft_sweep) == len(merged["sweep"])
        and all(
            ft_sweep[r["cell"]]["measured_allocated_mib"] == round(r["allocated_mib"], 2)
            for r in merged["sweep"]
        )
        and len(ft_extra) == len(numbers["session_a"]["rows"])
        and all(
            ft_extra[r["cell"]]["measured_allocated_mib"] == round(r["allocated"], 2)
            for r in numbers["session_a"]["rows"]
        ),
        "FakeTensor baseline summary disagrees with locked sweep/schedule cells",
    )
    out = dict(logit_offset_mib=intercept, global_offset_mib=global_offset,
               rule_cutoff=cutoff, margins={}, flips=[], slopes={},
               faketensor=dict(method=ft["method"], configs=ft["configs"],
                               elapsed_s=ft["elapsed_s"],
                               sweep=ft["sweep"]["summary"], extra=ft["extra"]["summary"]))
    for name, rows in (("sweep", merged["sweep"]), ("extra", numbers["session_a"]["rows"])):
        errors = {k: [] for k in ("naive", "logits", "adjusted", "raw", "global", "frozen")}
        hits = Counter()
        for row in rows:
            key = row["cell"]
            cell = design.Cell(int(key.split("-")[0]), row["model"], row["frames"],
                               row.get("kv_budget", row.get("budget")), row["arm"])
            spec = prep[cell.model][str(cell.sample)]
            checked(cell.key == key and spec["prefix"] == geometry["prefix_slots"], key)
            inputs = cell, spec["schedule"], spec["prefix"]
            raw = design.prediction(*inputs, design.ZERO)
            glob = design.prediction(*inputs, global_offsets)
            frozen = design.prediction(*inputs, merged["calibration_offsets_mib"])
            checked(frozen["stages_MiB"] == row["stages_MiB"], "Replay drift " + key)
            peak = row.get("allocated_mib", row.get("allocated"))
            errors["naive"].append(row["naive_error_mib"])
            errors["logits"].append(abs(scalar(cell) - peak))
            errors["adjusted"].append(abs(scalar(cell) + intercept - peak))
            errors["raw"].append(abs(raw["predicted_peak_MiB"] - peak))
            errors["global"].append(abs(glob["predicted_peak_MiB"] - peak))
            errors["frozen"].append(row["error_mib"])
            rule = ("chunk_prefill" if cell.arm == "native" else "qa_decode" if cell.budget >= cutoff
                    else "vision_tower" if cell.model == small else "chunk_prefill")
            winner = row["observed_stage"]
            hits["rule"] += rule == winner
            for label, result in (("raw", raw), ("global", glob), ("frozen", frozen)):
                hits[label] += result["predicted_winning_stage"] == winner
            if name == "sweep":
                stages = row["observed_stages_mib"]
                first, second = sorted(stages, key=stages.get, reverse=True)[:2]
                checked(first == winner, key)
                out["margins"][key] = dict(runner=second, mib=stages[first] - stages[second])
            if raw["predicted_winning_stage"] != winner:
                stages = raw["stages_MiB"]
                first, second = sorted(stages, key=stages.get, reverse=True)[:2]
                out["flips"].append(dict(cell=key, winner=first, runner=second,
                                         gap=stages[first]-stages[second], observed=winner,
                                         measured_margin=row["margin"]))
        ft_map = ft_sweep if name == "sweep" else ft_extra
        ft_summary = ft["sweep"]["summary"] if name == "sweep" else ft["extra"]["summary"]
        err_dict = {k: [median(v), max(v)] for k, v in errors.items()}
        err_dict["faketensor"] = [ft_summary["median_abs_err_mib"], ft_summary["max_abs_err_mib"]]
        checked(all(r["cell"] in ft_map for r in rows), "Missing FakeTensor cell")
        out[name] = dict(n=len(rows), hits=dict(hits), errors=err_dict)
    extra_stage_errs = {}
    for scale_key in sorted(design.MODELS):
        subset = [r for r in numbers["session_a"]["rows"] if r["model"] == scale_key]
        all_errs = [v for r in subset for v in r["stage_errors_mib"].values()]
        comp_errs = []
        for r in subset:
            top2 = sorted(r["stages_MiB"], key=r["stages_MiB"].get, reverse=True)[:2]
            comp_errs.extend(r["stage_errors_mib"][st] for st in top2)
        extra_stage_errs[scale_key] = dict(
            all_min_mib=min(all_errs), all_max_mib=max(all_errs),
            top2_min_mib=min(comp_errs), top2_max_mib=max(comp_errs),
        )
    out["extra_stage_errors"] = extra_stage_errs

    for name, model in design.MODELS.items():
        q = max(n for _, n in prep[name][str(design.HOLDOUT[0])]["schedule"])
        k, d, l = model.kv, model.hidden, model.layers
        qp = 2*k + 8*l + max(4*d + 2*q, 4*q)
        reset = 2*k + 32*l + 2*(d + 12*model.dim + 3*model.kv_heads*model.dim)
        decode = 3*k + 8*l + 4*d
        checked(decode > max(qp, reset, k + 8*l), "Dominance condition failed")
        out["slopes"][name] = dict(Q=q, projector=k+8*l, reset=reset, qa_bound=qp, decode=decode)

    records = json.loads((ROOT / src["annotations"]["path"]).read_bytes())
    ids = {int(re.search(r"sample_(\d+)", r["video_path"])[1]) for r in records}
    out["missing"] = sorted(set(range(min(ids), max(ids)+1)) - ids)
    out["multiplicity"] = dict(Counter(str(len(r["conversations"])) for r in records))
    out["models"] = {name: [study.REPO.format(name), study.REVISIONS[name]] for name in design.MODELS}
    worker = (ROOT / "scripts/streaming_memory_worker.py").read_text(encoding="utf8")
    out["decode_cap"] = int(re.search(r"max_new_tokens=(\d+)", worker)[1])
    log = (ROOT / "docs/research_log.md").read_text(encoding="utf8")
    out["cpu_ms"] = list(map(float, re.search(r"per-call medians of ([\d.]+)–([\d.]+) ms", log).groups()))
    return out


def abstract(numbers):
    m, session, diag = numbers["merged"], numbers["session_a"], numbers["diagnostics"]
    a, b = diag["sweep"], diag["extra"]
    parity, anchor = m["parity"], m["anchors"]
    fixed = session["rows"][-2:]
    small, large = [k.upper() for k in sorted(diag["models"])]
    frames, = {r["frames"] for r in m["sweep"] if r["model"].upper() == large}
    tier = ceil(m["runtime"]["total_MiB"]/1024)
    logits_share = 100 * (anchor[0]["allocated_mib"] - anchor[1]["allocated_mib"]) / (
        anchor[0]["allocated_mib"] - anchor[-1]["allocated_mib"])

    def errors(group, key):
        return " and ".join(f"{v:,.2f}" for v in group["errors"][key])

    large_signed = m["sweep_diagnostics"]["signed_by_scale"]["7b"]
    under_low = f"{-large_signed['max_mib']:,.2f}"
    under_high = f"{-large_signed['min_mib']:,.2f}"
    flip, = diag["flips"]
    small_gaps = sum(
        row["margin"] < abs(row["pred_margin"] - row["margin"])
        for row in session["rows"] if row["model"] == "0.5b"
    )
    checked(small_gaps == 3, f"Expected 3 small-gap 0.5B cells, got {small_gaps}")

    return (
        f"Cache budgets alone cannot isolate memory bottlenecks in streaming LLaVA-OneVision ({small}/{large}) "
        f"inference under FIFO eviction and pinned Transformers {m['runtime']['transformers']} on a "
        f"{tier}-gibibyte (GiB) GPU tier. Our schedule-aware tensor-lifetime model predicts peak allocated "
        "GPU memory and the bottleneck stage before replay for stage targeting and conservative capacity-exceedance screening. "
        f"On {a['n']} selected configurations of held-out clip {design.HOLDOUT[0]} ({large} at {frames} frames per chunk only), "
        f"raw zero-offset equations identified {a['hits']['raw']}/{a['n']} stages with median and maximum absolute errors of "
        f"{errors(a,'raw')} mebibytes (MiB). Optional {small} single-clip offsets preserved all winners and lowered error to "
        f"{errors(a,'frozen')} MiB while underestimating {large} allocation by {under_low} to {under_high} MiB, "
        f"versus {errors(a,'naive')} MiB for weights plus cache and an offset and {errors(a,'faketensor')} MiB for a FakeTensor dry run. "
        f"Across {b['n']} transition-targeted configurations on {len(session['clips'])} additional schedules, raw equations matched "
        f"{b['hits']['raw']}/{b['n']} stages ({b['errors']['raw'][0]:,.2f} MiB median error) and frozen offsets resolved one "
        f"{flip['measured_margin']:,.2f} MiB near-tie to reach {b['hits']['frozen']}/{b['n']} ({errors(b,'frozen')} MiB, vs. "
        f"{b['hits']['rule']}/{b['n']} for a heuristic), capturing a fixed-configuration switch between clips "
        f"{fixed[0]['sample']} and {fixed[1]['sample']} despite {small_gaps} cells with smaller leads than worst-case residuals. "
        f"Three guarded controls reduced anchor allocation from {anchor[0]['allocated_mib']:,.2f} to {anchor[-1]['allocated_mib']:,.2f} MiB "
        f"({logits_share:.1f}% from an existing last-row logits API) and matched greedy tokens and choices in "
        f"{parity['total']['greedy']}/{parity['total']['pairs']} {parity['budget']//1000}K comparisons across "
        f"{len(parity['clips'])} clips ({parity['distinct_questions']} questions per backbone). "
        "Reserved memory crossed 16 and 24 GiB thresholds that allocated peaks did not, leaving safe-fit certification unvalidated."
    )


def handoff_scan(job):
    """Enumerate every feasible integer visual budget, including mask-residue switches."""
    model, frames, sample, spec, offsets, width = job
    m = design.MODELS[model]
    q = width * frames
    slope = 3*m.kv + 8*m.layers + 4*m.hidden
    margin = slope - (2*m.kv + 8*m.layers + max(4*m.hidden + 2*q, 4*q))
    checked(margin == min(m.kv - 2*q, m.kv + 4*m.hidden - 4*q) and margin > 0,
            "Decode slope condition failed")
    schedule, prefix = spec["schedule"], spec["prefix"]
    end = ceil(schedule[-1][0] / 2) * width
    def forecast(budget, arm):
        return design.prediction(design.Cell(sample, model, frames, budget, arm),
                                 schedule, prefix, offsets)
    runs = []
    for budget in range(1, end + 1):
        winner = forecast(budget, "all")["predicted_winning_stage"]
        if not runs or runs[-1][1] != winner:
            runs.append([budget, winner])
    checked(runs[-1][1] == "qa_decode", "No sustained decode crossover")
    short = {}
    for budget in sorted({c.budget for c in design.SWEEP})[:2]:
        short[budget] = {}
        for arm in ("logits16", "all"):
            pred = forecast(budget, arm)
            stages = pred["stages_MiB"]
            short[budget][arm] = dict(winner=pred["predicted_winning_stage"],
                vision_minus_chunk_mib=stages["vision_tower"] - stages["chunk_prefill"])
    return dict(model=model, frames=frames, sample=sample, q=q, slope_margin=margin,
                last_budget=end, transitions=runs, sustained_decode=runs[-1][0], short=short)


def handoff_numbers(numbers):
    from concurrent.futures import ProcessPoolExecutor
    specs = study.read_json(PARENT / "prepared.json")["models"]
    sample, = {c.sample for c in design.SWEEP}
    jobs = [(model, frames, sample, specs[model][str(sample)],
             numbers["merged"]["calibration_offsets_mib"],
             numbers["intervention_evidence"]["visual_tokens_per_frame"])
            for model in design.MODELS for frames in sorted({c.frames for c in design.SWEEP})]
    with ProcessPoolExecutor(max_workers=len(jobs)) as pool:
        return list(pool.map(handoff_scan, jobs))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Verify the JSON and blueprint abstract without writing")
    args = parser.parse_args()
    sources = {}
    numbers = dict(schema_version=1, sources=sources,
                   merged=merged_numbers(sources))
    for key, filename in SUMMARIES.items():
        path = ARCHIVES / filename
        add_source(sources, key, path, ("summary.json",))
        with ZipFile(path) as bundle:
            numbers[key] = json.loads(bundle.read("summary.json"))
    numbers["gate_limits"] = gate_limits()
    numbers["rope_preregistration"] = rope_preregistration(sources)
    numbers["intervention_evidence"] = intervention_evidence(numbers, sources)
    numbers["streamingbench"] = benchmark_numbers(sources, numbers["intervention_evidence"])
    control_numbers(numbers, sources)
    numbers["handoffs"] = handoff_numbers(numbers)
    numbers["session_a"] = session_a(numbers, sources)
    numbers["diagnostics"] = diagnostics(numbers)
    numbers["abstract"] = abstract(numbers)
    checked(len(numbers["abstract"].split()) <= 250, "Abstract exceeds 250 words")
    encoded = (json.dumps(numbers, indent=2, sort_keys=True, allow_nan=False) + "\n").encode()
    if args.check:
        checked(OUTPUT.read_text(encoding="utf-8").encode() == encoded, "numbers_lock.json is stale")
        text = OUTLINE.read_text(encoding="utf-8")
        saved = text.split("<!-- numbers-lock:abstract:start -->")[1].split(
            "<!-- numbers-lock:abstract:end -->")[0].strip()
        checked(saved == numbers["abstract"], "Blueprint abstract does not match the numbers lock")
        print("Numbers lock and blueprint abstract verified")
    else:
        OUTPUT.write_bytes(encoded)
        start, end = "<!-- numbers-lock:abstract:start -->", "<!-- numbers-lock:abstract:end -->"
        outline = OUTLINE.read_text(encoding="utf8")
        before, after = outline.split(start)
        OUTLINE.write_text(before + start + "\n" + numbers["abstract"] + "\n" + end +
                           after.split(end)[1], encoding="utf8", newline="\n")
        print(OUTPUT)


if __name__ == "__main__":
    main()
