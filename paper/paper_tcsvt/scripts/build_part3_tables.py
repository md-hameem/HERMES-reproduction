"""Editable IEEE booktabs tables from the Part 3 archive and audit locks."""

import json
import re
from pathlib import Path
from statistics import mean, median, stdev
from zipfile import ZipFile

VARIANTS = ("legacy_445", "rotary_only", "vision_only", "cast_only", "cache_only", "full_4571")
VARIANT_LABELS = dict(zip(VARIANTS, ("Legacy (4.45)", "+ Rotary only", "+ Vision only", "+ Cast only", "+ Cache only", "Full (4.57.1)"), strict=True))


def esc(value):
    text = str(value)
    for before, after in (("\\", r"\textbackslash{}"), ("_", r"\_"), ("&", r"\&"),
                          ("%", r"\%"), ("#", r"\#"), ("$", r"\$"), ("{", r"\{"),
                          ("}", r"\}"), ("^", r"\textasciicircum{}"), ("~", r"\textasciitilde{}")):
        if before == "\\":
            continue
        text = text.replace(before, after)
    return text


def num(value, places=2, signed=False):
    if value is None:
        return "--"
    formatted = f"{value:,.{places}f}"
    if value < 0 or signed:
        return "$" + (f"+{formatted}" if signed and value > 0 else formatted) + "$"
    return formatted


def hits(metric):
    return f"{metric['hits']}/{metric['n']}"


def score(metric):
    return [hits(metric), num(metric["medae_mib"]), num(metric["maxae_mib"]), num(metric["meanae_mib"])]


def table(label, caption, cols, headers, rows, note="", small="scriptsize", spacing=3, anchored=False):
    """Generate a booktabs table, optionally anchored in the one-column supplement."""
    environment = "table" if anchored else "table*"
    placement = "H" if anchored else "!t"
    lines = [
        rf"\begin{{{environment}}}[{placement}]", r"\centering", rf"\caption{{{caption}}}",
        rf"\label{{{label}}}", rf"\{small}", rf"\setlength{{\tabcolsep}}{{{spacing}pt}}",
        rf"\begin{{tabular}}{{@{{}}{cols}@{{}}}}", r"\toprule",
        " & ".join(headers) + r" \\", r"\midrule",
    ]
    lines.extend(" & ".join(map(str, row)) + r" \\" for row in rows)
    lines += [r"\bottomrule", r"\end{tabular}"]
    if note:
        lines.extend([r"\par\smallskip", r"\begin{minipage}{0.98\textwidth}",
                      r"\footnotesize " + note, r"\end{minipage}"])
    lines.append(rf"\end{{{environment}}}")
    return "\n".join(lines) + "\n"


def trace_table(label, caption, receipt, handling):
    trace = receipt["trace"].rstrip().splitlines()
    exception, message = trace[-1].split(": ", 1)
    module, function = re.findall(r'File "[^"]*/([^/]+)", line \d+, in (\w+)', receipt["trace"])[-1]
    return table(label, caption, "lp{4.8in}", ["Field", "Receipt evidence"], [
        ["Receipt ID", esc(receipt["id"])], ["Exception", esc(exception)],
        ["Message", esc(message)], ["Module/function", esc(module + " / " + function)],
        ["Retry/handling status", handling],
    ], anchored=True)


def cpu_reference_peaks(audit, methods):
    """Resolve historical rounded oracle values to the original lean receipts."""
    original = {r["cell"]: r["measured_mib"] for r in audit["ledgers"]["sweep_raw_and_offsets"]}
    archives = Path(__file__).resolve().parents[3] / "evidence/archives"
    sources = {
        "extra": (archives / "path-b-32g-2026-12-13/path_b_32g_run.zip", ""),
        "c2": (archives / "path-c-v3-2026-12-18/path_c2_untargeted.zip", "c2/c2-"),
    }
    for cohort, (path, prefix) in sources.items():
        with ZipFile(path) as archive:
            for r in methods["analytical"]["rows"]:
                if r["cohort"] != cohort:
                    continue
                directory = prefix + r["cell"] + "-lean"
                receipt = json.loads(archive.read(directory + "/receipt.json"))
                result = json.loads(archive.read(directory + f"/attempt{len(receipt['attempts'])}.json"))
                assert result["status"] == "ok"
                original[r["cell"]] = result["peak_allocated_MiB"]
    assert len(original) == 102
    return original


def write_part3_tables(lock: dict, tab_dir: Path, supp_dir: Path, audit: dict | None = None, gpu: dict | None = None) -> list[Path]:
    if audit is None:
        audit = json.loads((Path(__file__).resolve().parent.parent / "audit_closure_lock.json").read_text(encoding="utf-8"))
    if gpu is None:
        gpu = json.loads((Path(__file__).resolve().parent.parent / "gpu_closure_lock.json").read_text(encoding="utf-8"))
    ledgers = audit["ledgers"]
    cpu_audit = ledgers["cpu"]
    g4_audit = audit["g4"]
    cpu = lock["cpu_faketensor"]
    original_peaks = cpu_reference_peaks(audit, cpu["methods"])
    g1 = lock["g1_timing_causality"]
    g2 = lock["g2_allocator_instrumentation"]
    g3 = lock["g3_maxshape_probe"]
    g4 = lock["g4_modern_prospective"]
    prospective = g4["prospective"]
    paths = []

    def save(directory, filename, body):
        path = directory / filename
        header = "% Generated from part3_numbers_lock.json; do not edit.\n" if directory == tab_dir else "% Generated from Part 3 and audit closure locks; do not edit.\n"
        path.write_text(header + body, encoding="utf-8")
        paths.append(path)

    rows = []
    for method in ("analytical", "fake"):
        for mode in ("raw", "cal"):
            m = cpu["methods"][method]["metrics"]["all"][mode]
            # Use the original lean references for the calibrated analytical maximum, as in Table XXII.
            maxae = m["maxae_mib"]
            if method == "analytical" and mode == "cal":
                maxae = max(abs(row[mode]["peak_mib"] - original_peaks[row["cell"]])
                            for row in cpu["methods"][method]["rows"])
            rows.append(["Pinned CPU", ("Analytical" if method == "analytical" else "FakeTensor") + " " + mode, hits(m),
                         f"{num(m['medae_mib'])} / {num(maxae)}",
                         "102 matched evaluation cells"])
    for label, c in (("Prompt length at saturation", g1["primary"]["prompt_order"]),
                     ("Constant-$Q$ timing", g1["primary"]["constant_q_timing"]),
                     ("Saturated null", g1["nulls"]["saturated"]),
                     ("Constant-$Q$ null", g1["nulls"]["constant_q"])):
        if c["null_passes"] is None:
            outcome = f"{c['observed_flips']}/{c['complete_pairs']} handoffs"
        else:
            outcome = f"{c['null_passes']}/{c['complete_pairs']} observed nulls pass"
        rows.append(["Schedule causality", label, f"{c['complete_pairs']}/{c['planned_pairs']} pairs",
                     num(c["tests"]["delta"]["median"], signed=True), outcome])
    parity = g2["instrumentation"]
    configs = {(r["budget"], r["cap_gib"]) for r in g2["allocator_pairs"]}
    rescues = {(r["budget"], r["cap_gib"]) for r in g2["allocator_pairs"]
               if r["default_status"] == "oom" and r["expandable_status"] == "ok"}
    rows.extend([
        ["Allocator / RoPE", "Trace parity (alloc./res.)", f"{parity['allocated_parity']}/{parity['pairs']}; {parity['reserved_parity']}/{parity['reserved_observed']}",
         "0.00 / 0.00", "Zero perturbation"],
        ["Allocator / RoPE", "32K default vs. expandable", f"{len(rescues)}/{len(configs)} rescues",
         f"57.80 / {num(g2['32k_span']['reserved_mib']['median'], 0)}", "Alloc./res. spans; 784/50K rescues"],
        ["Allocator / RoPE", "RoPE follow-up", f"{g2['guard_probe']['candidate_ok']}/{g2['guard_probe']['launches']}", "0 ULP", "No mismatch reproduced"],
        ["Peak probe", "Max-shape probe", f"{g3['statuses']['ok']}/{len(g3['rows'])}",
         f"{num(g3['errors_mib']['probe_absolute_error_mib']['median'])} / {num(g3['errors_mib']['probe_absolute_error_mib']['max'])}",
         "Stage N/A; 1 guard"],
    ])
    speed = cpu["fake_over_analytical_time_ratio"]
    save(tab_dir, "tab_part3_cpu_g1_g3.tex", table(
        "tab:part3-cpu-g1-g3", "Pinned-Runtime CPU and Causal Diagnostics.", "llrrl",
        ["Study", "Method / contrast", "Count", "Error / delta (MiB)", "Outcome"], rows,
        f"CPU and peak-probe errors are MedAE / MaxAE. Analytical CPU speedups over FakeTensor: "
        f"{speed['cold']:,.1f}$\\times$ cold, {speed['batch']:,.0f}$\\times$ batch and "
        f"{speed['warm_median']:,.0f}$\\times$ median warm. Prompt-length and timestamp contrasts replicate one configuration across eight clips. "
        "One saturated pair was guarded. Null tolerance is 1 MiB. Follow-up retries complete 8/8 saturated nulls and 16/16 probes (Supplementary Table~XLV).", small="scriptsize", spacing=2,
    ))
    variants = prospective["ablation_metrics"]["all"]
    rows = []
    for variant in VARIANTS:
        raw, cal = (variants[variant][mode] for mode in ("raw", "cal"))
        rows.append([VARIANT_LABELS[variant], hits(raw), num(raw["medae_mib"]), num(raw["maxae_mib"]),
                     hits(cal), num(cal["medae_mib"]), num(cal["maxae_mib"])])
    for variant, label in (("full_minus_vision", "Full $-$ Vision"), ("full_minus_rotary", "Full $-$ Rotary")):
        m = g4_audit["factorial_metrics"]["all"][variant]
        raw, cal = m["raw"], m["cal"]
        rows.append([label, hits(raw), num(raw["median_ae_mib"]), num(raw["max_ae_mib"]),
                     hits(cal), num(cal["median_ae_mib"]), num(cal["max_ae_mib"])])
    p1 = gpu["p1"]["rescore"]["g4"]["metrics"]["p1"]
    raw, cal = p1["raw"], p1["cal"]
    rows.append(["+ P1 3-mask (post-hoc)", hits(raw), num(raw["medae_mib"]), num(raw["maxae_mib"]),
                 hits(cal), num(cal["medae_mib"]), num(cal["maxae_mib"])])
    strat = prospective["ablation_metrics"]
    groups = []
    for caption, key in (("OneVision", "family:OneVision"), ("InternVL3", "family:InternVL3"),
                         ("Native", "arm:native"), ("All", "arm:all")):
        m = strat[key]["full_4571"]["cal"]
        groups.append(f"{caption} {hits(m)}, {num(m['medae_mib'])} MiB")
    baselines = g4_audit["simple_baselines"]["all"]
    save(tab_dir, "tab_part3_g4_ablation.tex", table(
        "tab:part3-g4-ablation", "Prospective Runtime-Transfer Ablation on 128 Held-Out Cells.", "lrrrrrr",
        ["Component", "Raw hits", "Raw MedAE", "Raw MaxAE", "Cal. hits", "Cal. MedAE", "Cal. MaxAE"], rows,
        "Errors in MiB; 128/128 replay cells completed. Full calibrated strata: "
        + "; ".join(groups) + ". All eight misses are InternVL3-1B/16K/all. Distinct configurations: full 15/16, cache-only 16/16. "
        + rf"Simple baseline MedAE: $W+\kappa B$, {num(baselines['w_kb']['median_ae_mib'])}; "
        + rf"$W+\kappa B+\mathrm{{vis}}$, {num(baselines['w_kb_vis']['median_ae_mib'])} (Supplementary Tables~XXXVII--XXXVIII, XLII--XLIII). P1 is post-hoc with zero fitted parameters.",
        small="scriptsize",
    ).replace("\n+ P1 3-mask", "\n\\midrule\n+ P1 3-mask"))

    rows = []
    for group, a in sorted(lock["archives"].items()):
        digest = a["sha256"]
        rows.append([r"\texttt{" + esc(a["file"]) + "}",
                     r"\texttt{" + digest[:32] + "}" + r"\newline\texttt{" + digest[32:] + "}",
                     a["receipts"], a["crc_verified_files"], a["sha_verified_files"], a["bad"]])
    protocols = {a["receipt_protocol_sha256"] for a in lock["archives"].values()}
    labels = [
        ("18b/18c FP16 (G1--G3)", lock["archives"]["g1"]["receipt_protocol_sha256"]),
        ("18c G4", lock["archives"]["g4"]["receipt_protocol_sha256"]),
        ("18d CPU and embedded manifests", lock["protocol_sha256"]),
    ]
    assert protocols == {p for _, p in labels}
    note = "Receipt protocols (full SHA-256): " + r"\par ".join(
        esc(label) + r"\par\texttt{" + digest[:32] + r"}\allowbreak\texttt{" + digest[32:] + "}"
        for label, digest in labels)
    note += r"\par 276 member CRCs and 271 payload SHA-256 hashes; each archive has one \texttt{sha256.json} manifest (five manifests); the five \texttt{protocol.json} and two CPU \texttt{*-offsets.json} payloads leave 264 receipts. The outer SHA-256 manifest covers all five ZIP files. All checks passed."
    env, versions = cpu_audit["environment"], cpu_audit["versions"]
    note += r"\par Pinned CPU: " + esc(env["cpu"].split(": ", 1)[-1]) + f", {env['threads']} threads, " + esc(env["attention"]) + "/" + esc(env["dtype"]) + r"; \texttt{gate0\_venv} (runbook Python 3.12.3; interpreter version not recorded in CPU receipt), " + "; ".join(esc(k)+" "+esc(v) for k,v in versions.items() if k != "revision") + "."
    note += r"\par Transformers revision: \texttt{" + versions["revision"] + "}."
    note += r"\par \texttt{fake-offsets.json} (MiB): " + "; ".join(esc(k)+" "+num(v,6,True) for k,v in cpu_audit["fake_offsets"].items()) + "."
    note += r"\par Pinned timing (s; six decimals): " + "; ".join(
        label + " analytical " + cpu_audit["timing"]["analytical"]["six_decimal_seconds"][key]
        + ", FakeTensor " + cpu_audit["timing"]["fake"]["six_decimal_seconds"][key]
        + f", ratio {cpu_audit['speedups'][key]:,.1f}$\\times$" for key,label in (("cold","cold"),("batch","batch"),("warm","median warm"))) + ". Ratios use the full-precision timings. Commit 18d records three analytical warm repeats and one FakeTensor batch observation (repeated in the min/median/max schema)."
    save(supp_dir, "supp_tab_part3_provenance.tex", table(
        "tab:supp-part3-provenance", "Part 3 archive and execution provenance.", "lp{2.65in}rrrr",
        ["Archive", "Outer SHA-256", "Receipts", "CRC", "Payload SHA", "Bad"], rows, note, spacing=2, anchored=True
    ))

    cpu_rows = []
    for method in ("analytical", "fake"):
        for cohort, metrics in cpu["methods"][method]["metrics"].items():
            for mode, m in metrics.items():
                lo, hi = (100*x for x in m["wilson95"])
                cohorts = {"sweep", "extra", "c2"} if cohort == "all" else {"sweep", "extra"} if cohort == "sweep_extra" else {cohort}
                errors = [abs(r[mode]["peak_mib"] - original_peaks[r["cell"]]) for r in cpu["methods"][method]["rows"] if r["cohort"] in cohorts]
                assert len(errors) == m["n"]
                canonical = dict(m, medae_mib=median(errors), maxae_mib=max(errors), meanae_mib=mean(errors))
                cpu_rows.append([method, esc(cohort), mode, *score(canonical), rf"\mbox{{[{lo:.2f}, {hi:.2f}]}}"] )
    chunks = [cpu_rows[i:i+24] for i in range(0, len(cpu_rows), 24)]
    fragments = [table(f"tab:supp-part3-cpu-{i+1}", "Pinned CPU stratified results.",
                       "lllrrrrr", ["Method", "Cohort", "Mode", "Hits", "MedAE", "MaxAE", "MeanAE", r"Wilson 95\%"],
                       subset, "Errors in MiB, evaluated against original full-precision lean peaks before reduction and display rounding. Stage hits and cell-level Wilson intervals (percent) retain the historical Part 3 receipts, which used rounded historical peak references.", anchored=True)
                 for i, subset in enumerate(chunks)]
    paired = []
    for label, c in (g1["primary"] | g1["nulls"]).items():
        for pair in c["pairs"]:
            paired.append([esc(label), pair["sample"], pair["left_status"] + "/" + pair["right_status"],
                           num(pair.get("delta_mib"), 5, True), num(pair.get("predicted_delta_mib"), 5, True),
                           num(pair.get("elapsed_delta_s"), 4, True),
                           "/".join(esc(w) for w in pair.get("winners", [])) or "--"])
    for index, (title, note) in enumerate((
        ("G1 primary paired interventions by clip.", "Peak or CP--VT gap difference in MiB. Positive order delta means order20 minus order140. Both primary measured effects have SD 0; they are deterministic repetitions. Order effect: +26.40 measured versus +36.01 predicted (error $-9.61$ MiB); timing: +0.042 measured versus +15.89 predicted (error $-15.84$ MiB). Timing measured difference corresponds to 174 table rows, versus a 369-row capacity increment; exact attribution remains unsupported."),
        ("G1 paired null controls by clip.", "Peak or CP--VT gap differences in MiB; the preregistered null passes when the absolute delta is at most 1 MiB and the stage is unchanged. Maximum observed passing delta was +0.342 MiB (saturated). The incomplete guarded pair is excluded from observed-pair statistics."))):
        fragments.append(table(f"tab:supp-part3-g1-{index+1}", title, "lllrrrl",
                               ["Contrast", "Clip", "Status", "Meas. delta", "Pred. delta", "Wall delta (s)", "Winners"],
                               paired[index*16:(index+1)*16], note, spacing=3, anchored=True))
    factorial = [[esc(name), pair["sample"], num(pair["delta_mib"], 5, True),
                  num(pair["elapsed_delta_s"], 4, True), "/".join(esc(w) for w in pair["winners"])]
                 for name, c in g1["factorial_descriptive"].items() for pair in c["pairs"]]
    fragments.append(table("tab:supp-part3-g1-factorial", "G1 factorial descriptive contrasts.", "llrrl",
                           ["Contrast", "Clip", "Peak delta (MiB)", "Wall delta (s)", "Winners"], factorial, anchored=True))
    definitions = ledgers["definitions"]
    schedule_rows = []
    for clip in (84, 245, 408):
        for r in g1["rows"]:
            if r["sample"] != clip:
                continue
            arm = r["id"].split("-", 1)[1]
            schedule = "$" + ", ".join(f"({t:g},{q})" for t, q in r["schedule"]) + "$"
            schedule_rows.append([clip if clip != 84 else "G1 eight", esc(arm), schedule, esc(r["cal"]["winner"])])
    selection = ("Fixed G1 replay schedules; time in seconds; $Q_k$ is prompt length. "
                 + "G1 eight: " + ", ".join(map(str, definitions["g1_ids"])) + ". "
                 + "G4 eight: " + ", ".join(map(str, definitions["g4_ids"])) + ". "
                 + r"Exclude parent, parity, Path B, C2 and prior 50. Last annotated cutoff $\geq350$ s; sort eligible IDs, seed 20261219 and shuffle, retain first clip per $\lceil t/2\rceil$, order by duration, draw one clip per 16 equal-size rank bins, alternating draws into G1 and G4.")
    fragments.append(table("tab:supp-part3-g1-schedules", "G1 fixed arm schedules and calibrated predicted winners.", "lllr",
                           ["Clip", "Arm", r"$(t_k,Q_k)$ pairs", "Predicted winner"], schedule_rows, selection, spacing=4, anchored=True))
    wall_rows = []
    for family in ("primary", "nulls", "factorial_descriptive"):
        for label, contrast in g1[family].items():
            values = [p["elapsed_delta_s"] for p in contrast["pairs"] if "elapsed_delta_s" in p]
            wall_rows.append([esc(label), len(values), num(min(values), 4, True), num(median(values), 4, True),
                              num(mean(values), 4, True), num(stdev(values), 4), num(max(values), 4, True)])
    fragments.append(table("tab:supp-part3-g1-wall", "G1 complete-pair wall-clock delta summaries.", "lrrrrrr",
                           ["Contrast", "Pairs", "Min", "Median", "Mean", "SD", "Max"], wall_rows,
                           "Seconds; left minus right, including worker setup and replay. SD is sample standard deviation.", spacing=7, anchored=True))
    fragments.append(trace_table("tab:supp-part3-g1-guard", "G1 saturated placement guard receipt.",
                                 next(r for r in g1["rows"] if r["status"] == "guard"), "No paired retry in the locked G1 receipts; excluded from complete pairs."))
    g2_rows = {r["id"]: r for r in g2["allocator_rows"]}
    rows = []
    for pair in g2["instrumentation_pairs"]:
        traced = g2_rows[pair["traced"]]
        lean = g2_rows[pair["lean"]]
        rows.append([traced["budget"], traced["cap_gib"], esc(traced["allocator"]), traced["status"],
                     num(lean["peak_allocated_mib"]), num(traced["peak_allocated_mib"]),
                     num(pair["reserved_delta_mib"]), num(pair["elapsed_delta_s"], 3, True)])
    fragments.append(table("tab:supp-part3-g2-pairs", "G2 instrumentation parity (10 matched pairs).", "rrllrrrr",
                           ["Budget", "Cap", "Allocator", "Status", "Lean alloc.", "Trace alloc.", "Res. delta", "Wall delta (s)"], rows,
                           "Memory in MiB; reserved delta unavailable on OOM pairs. The 32K default--expandable spans are 57.80 MiB allocated (difference of displayed endpoints 21,157.52 and 21,099.72; exact archived span 57.805664 MiB) and 1,510 MiB reserved.", anchored=True))
    rows = [[r"\mbox{" + esc(r["id"]) + "}", r["status"], r["candidate_status"], "yes" if r["parity"] else "no",
             max(e["cos_max_ulp"] for e in r["events"]), max(e["sin_max_ulp"] for e in r["events"])] for r in g2["guard_rows"]]
    fragments.append(table("tab:supp-part3-g2-guard", "G2 targeted shared-RoPE follow-up (15 launches).", "lllcrr",
                           ["Run", "Status", "Candidate", "Parity", "Cos max ULP", "Sin max ULP"], rows, spacing=6, anchored=True))
    original_g3 = {row["cell"]: row for row in ledgers["rounding"]["Table XXIV"]}
    rows = []
    for r in g3["rows"]:
        canonical = original_g3.get(r["id"], {})
        rows.append([r"\mbox{" + esc(r["id"]) + "}", r["status"], num(canonical.get("original_lean_mib")), num(r.get("peak_mib")),
                     num(canonical.get("original_probe_ae")), num(canonical.get("original_analytical_ae")), num(r.get("gpu_wall_s"), 3)])
    fragments.append(table("tab:supp-part3-g3", "G3 max-shape peak-only probe results.", "llrrrrr",
                           ["Cell", "Status", "Lean peak", "Probe peak", "Probe AE", "Analytical AE", "GPU (s)"], rows,
                           "Memory in MiB; original full-precision lean peaks and differences are used for display. Historical rounded-reference errors remain in the Part 3 lock. Stage N/A for all probes.", spacing=5, anchored=True))
    fragments.append(trace_table("tab:supp-part3-g3-guard", "G3 probe guard receipt.",
                                 next(r for r in g3["rows"] if r["status"] == "guard"), "No completed probe retry in the locked G3 receipts; peak and stage unavailable."))
    save(supp_dir, "supp_tab_part3_30_g1_g2_g3.tex", "\n".join(fragments))

    fragments = [table("tab:supp-part3-g4-dev", "G4 development trace ledger (Clip 453).", "llrllllrr",
                       ["Run", "Model", "Frames", "Arm", "Requested", "Returned", "Nonresident", "$a$ MiB", "MiB"],
                       [[esc(r["id"]), esc(r["model"]), r["frames"], r["arm"],
                         "yes" if r["requested_hidden_states"] else "no", "yes" if r["hidden_states"] else "no",
                         r"\mbox{$13a+9.125$}", num(r["a_bytes"]/2**20, 5), num(r["nonresident_mib"], 5)]
                        for r in g4["development"]["rows"]],
                       r"12/12 traces. Requested records native-arm intent for \texttt{output\_hidden\_states}; the keyword is passed only if supported by the forward signature. Returned records whether the output actually contains hidden states. Measured nonresident blocks: five $a$, two $4a$, 1 MiB and 8.125 MiB. Prospective predictor used the preregistered $13a+18.90$ MiB. No prospective refit.", spacing=4, anchored=True)]
    strata = list(prospective["ablation_metrics"].items())
    groups = (("G4 ablation: overall, arm, and family strata.", strata[:9]),
              ("G4 ablation: 0.5B and 1B model strata.", strata[9:15]),
              ("G4 ablation: 7B and 8B model strata.", strata[15:]))
    for i, (title, group) in enumerate(groups, 1):
        rows = []
        for label, variants in group:
            for variant in VARIANTS:
                r, c = (variants[variant][m] for m in ("raw", "cal"))
                rows.append([esc(label), VARIANT_LABELS[variant], hits(r), num(r["medae_mib"]), num(r["maxae_mib"]),
                             hits(c), num(c["medae_mib"]), num(c["maxae_mib"])])
        fragments.append(table(f"tab:supp-part3-g4-strata-{i}", title, "llrrrrrr",
                               ["Stratum", "Variant", "Raw hits", "Raw MedAE", "Raw MaxAE", "Cal. hits", "Cal. MedAE", "Cal. MaxAE"], rows,
                               r"Errors in MiB. All 62 of 126 equal raw/cal. MaxAEs arise from InternVL3 maxima with zero applied calibration ($\delta_s=0$). Full precision, MeanAE and Wilson 95\% intervals are in the Part 3 lock.", spacing=4, anchored=True))
    variants = [("full_minus_vision", "Full $-$ Vision"), ("full_minus_rotary", "Full $-$ Rotary"),
                ("full_minus_cast", "Full $-$ Cast"), ("full_minus_cache", "Full $-$ Cache"),
                ("cast_cache", "+ Cast + Cache"), ("cast_rotary", "+ Cast + Rotary"),
                ("cache_rotary", "+ Cache + Rotary"), ("full_4571", "Full (4.57.1)"),
                ("cache_only", "+ Cache only")]
    rows = []
    for key, label in variants:
        variants_m = g4_audit["factorial_metrics"]["all"][key]
        raw, cal = variants_m["raw"], variants_m["cal"]
        config = g4_audit["distinct_configuration_accuracy"][key]["cal"]
        rows.append([label, hits(raw), num(raw["median_ae_mib"]), num(raw["max_ae_mib"]),
                     hits(cal), num(cal["median_ae_mib"]), num(cal["max_ae_mib"]),
                     f"{config['all_cells_correct_configs']}/{config['n_configs']}"])
    fragments.append(table("tab:supp-part3-g4-factorial", "G4 component leave-one-out and pairwise factorial ablations.", "lrrrrrrr",
                           ["Components", "Raw hits", "Raw MedAE", "Raw MaxAE", "Cal. hits", "Cal. MedAE", "Cal. MaxAE", "Cal. configs"], rows,
                           "Errors in MiB. Distinct configurations require all eight clip replicates in each model/arm/budget combination to be hits; full model 15/16, cache-only 16/16. Frozen predictor components and offsets; no refit.", spacing=3, anchored=True))
    rows = []
    for key, label in (("w_kb", r"$W+\kappa B$"), ("w_kb_vis", r"$W+\kappa B+\mathrm{vis}$"),
                       ("w_kp0b", r"$W+\kappa(p_0+B)$"), ("w_kp0b_vis", r"$W+\kappa(p_0+B)+\mathrm{vis}$")):
        for cohort in ("all", "arm:all", "arm:native"):
            m = g4_audit["simple_baselines"][cohort][key]
            rows.append([label, esc(cohort), m["n"], num(m["median_ae_mib"]), num(m["max_ae_mib"]), num(m["mean_ae_mib"])])
    fragments.append(table("tab:supp-part3-g4-baselines", "G4 simple peak-only memory baselines (4.57.1).", "llrrrr",
                           ["Model", "Stratum", "Cells", "MedAE", "MaxAE", "MeanAE"], rows,
                           r"Errors in MiB. Frozen $W$ and $\kappa$; modern visual logits $\mathrm{vis}=2Vn$, with $n=F\,\mathrm{tokens/frame}$ for native and $n=1$ for all. Stage N/A. Prefix-inclusive sensitivity uses the historical scalar definition; no inherited intercept.", spacing=5, anchored=True))
    rows = []
    for r in g4_audit["full_cal_stage_misses"]:
        rows.append([esc(r["id"]), num(r["measured_vt_mib"]), num(r["predicted_vt_mib"]), num(r["vt_residual_pred_minus_meas_mib"], signed=True),
                     num(r["measured_cp_mib"]), num(r["predicted_cp_mib"]), num(r["cp_residual_pred_minus_meas_mib"], signed=True),
                     num(r["measured_cp_minus_vt_mib"], signed=True), num(r["predicted_cp_minus_vt_mib"], signed=True)])
    fragments.append(table("tab:supp-part3-g4-misses", "G4 full-model stage misses and stage residual decomposition (all eight 1B/16K/all cells).", "lrrrrrrrr",
                           ["Cell", "Meas. VT", "Pred. VT", "VT residual", "Meas. CP", "Pred. CP", "CP residual", "Meas. gap", "Pred. gap"], rows,
                           "Measured winner CP and predicted winner VT for all eight. Residual = prediction minus measurement; gap = CP minus VT (MiB).", spacing=4.5, anchored=True))
    rows = []
    for model, data in prospective["prefill_residual_by_model_budget"].items():
        for budget in ("784", "16000", "50000"):
            k = data[budget]["prefill_k_slots"]
            errors = data[budget]["signed_prefill_residual_mib"]
            rows.append([model, budget, f"{k['min']}--{k['max']}", num(errors["min"], signed=True),
                         num(errors["median"], signed=True), num(errors["max"], signed=True)])
    fragments.append(table("tab:supp-part3-g4-residual", "G4 full-model prefill residuals (all arm).", "llrrrr",
                           ["Model", "Budget", "Peak $k$ range", "Min", "Median", "Max"], rows,
                           "Signed residuals are prediction minus measurement (MiB), opposite to Table XIV. At 50K, worst 7B and 8B underprediction is 505.44 and 696.41 MiB.", spacing=9, anchored=True))
    mask_rows = []
    for model, m in g4_audit["mask_term_hypothesis"].items():
        mask_rows.append([model, m["q"][0], m["k"][0], num(m["cp_residual_pred_minus_meas_mib"], signed=True),
                          num(m["mask_2q_kplus1_mib"]), num(m["mask_16q_aligned_mib"]), num(m["cp_residual_plus_mask_mib"], signed=True)])
    fragments.append(table("tab:supp-part3-g4-mask", "G4 quantitative 16K mask-term comparison (all arm).", "lrrrrrr",
                           ["Model", "$q$", "$k$", "CP residual", "$2q(k+1)$", "16-aligned", "Residual + mask"], mask_rows,
                           "Memory in MiB; median CP residual (prediction minus measurement), candidate FP16 mask $2q(k+1)$ bytes and 16-aligned version. The final column adds the aligned mask to the observed residual. This diagnostic is a post-hoc hypothesis, not a validated correction.", spacing=5, anchored=True))
    save(supp_dir, "supp_tab_part3_g4_full.tex", "\n".join(fragments))
    return paths
