"""Editable IEEE booktabs tables derived only from the Part 3 numbers lock."""

from pathlib import Path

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


def trace_table(label, caption, receipt):
    # The lock preserves the original multiline traceback. Allow breaks in
    # long paths/identifiers while keeping the diagnostic text verbatim.
    trace = receipt["trace"]
    rendered = []
    for line in trace.rstrip().splitlines():
        words = []
        for word in line.strip().split():
            words.append(esc(word).replace("/", r"/\allowbreak{}").replace(r"\_", r"\_\allowbreak{}"))
        rendered.append(" ".join(words) + r"\par")
    return "\n".join([
        r"\begin{table*}[!t]", r"\centering", rf"\caption{{{caption}}}", rf"\label{{{label}}}",
        r"\begin{minipage}{0.98\textwidth}\scriptsize\ttfamily\raggedright",
        r"\textnormal{Receipt: }" + esc(receipt["id"]) + r"\par\smallskip",
        *rendered, r"\end{minipage}", r"\end{table*}", ""
    ])


def write_part3_tables(lock: dict, tab_dir: Path, supp_dir: Path) -> list[Path]:
    cpu = lock["cpu_faketensor"]
    g1 = lock["g1_timing_causality"]
    g2 = lock["g2_allocator_instrumentation"]
    g3 = lock["g3_maxshape_probe"]
    g4 = lock["g4_modern_prospective"]
    prospective = g4["prospective"]
    paths = []

    def save(directory, filename, body):
        path = directory / filename
        path.write_text("% Generated from part3_numbers_lock.json; do not edit.\n" + body, encoding="utf-8")
        paths.append(path)

    rows = []
    for method in ("analytical", "fake"):
        for mode in ("raw", "cal"):
            m = cpu["methods"][method]["metrics"]["all"][mode]
            rows.append(["3.0", method.title() + " " + mode, hits(m),
                         f"{num(m['medae_mib'])} / {num(m['maxae_mib'])}",
                         "102 matched evaluation cells"])
    for label, c in (("Prompt order", g1["primary"]["prompt_order"]),
                     ("Constant-$Q$ timing", g1["primary"]["constant_q_timing"]),
                     ("Saturated null", g1["nulls"]["saturated"]),
                     ("Constant-$Q$ null", g1["nulls"]["constant_q"])):
        if c["null_passes"] is None:
            outcome = f"{c['observed_flips']}/{c['complete_pairs']} handoffs"
        else:
            outcome = f"{c['null_passes']}/{c['complete_pairs']} observed nulls pass"
        rows.append(["G1", label, f"{c['complete_pairs']}/{c['planned_pairs']}",
                     num(c["tests"]["delta"]["median"], signed=True), outcome])
    parity = g2["instrumentation"]
    configs = {(r["budget"], r["cap_gib"]) for r in g2["allocator_pairs"]}
    rescues = {(r["budget"], r["cap_gib"]) for r in g2["allocator_pairs"]
               if r["default_status"] == "oom" and r["expandable_status"] == "ok"}
    rows.extend([
        ["G2", "Trace parity (alloc./res.)", f"{parity['allocated_parity']}/{parity['pairs']}; {parity['reserved_parity']}/{parity['reserved_observed']}",
         "0.00 / 0.00", "Zero perturbation"],
        ["G2", "32K default vs. expandable", f"{len(rescues)}/{len(configs)} rescues",
         f"{num(g2['32k_span']['allocated_mib']['median'])} / {num(g2['32k_span']['reserved_mib']['median'], 0)}", "Alloc./res. spans; 784/50K rescues"],
        ["G2", "RoPE follow-up", f"{g2['guard_probe']['candidate_ok']}/{g2['guard_probe']['launches']}", "0 ULP", "No mismatch reproduced"],
        ["G3", "Max-shape probe", f"{g3['statuses']['ok']}/{len(g3['rows'])}",
         f"{num(g3['errors_mib']['probe_absolute_error_mib']['median'])} / {num(g3['errors_mib']['probe_absolute_error_mib']['max'])}",
         "Stage N/A; 1 guard"],
    ])
    primary_p = "; ".join(f"{label}: sign/permutation $p={g1['primary'][key]['tests']['sign_p_two_sided']:.7f}/{g1['primary'][key]['tests']['permutation_p_two_sided']:.7f}$"
                          for label, key in (("Order", "prompt_order"), ("Timing", "constant_q_timing")))
    speed = cpu["fake_over_analytical_time_ratio"]
    save(tab_dir, "tab_part3_cpu_g1_g3.tex", table(
        "tab:part3-cpu-g1-g3", "Part 3 CPU and GPU validation summary.", "llrrl",
        ["Gate", "Method / contrast", "Count", "Error / delta (MiB)", "Outcome"], rows,
        f"3.0 and G3 errors are MedAE / MaxAE. Analytical CPU speedups over FakeTensor: "
        f"{speed['cold']:,.0f}$\\times$ cold, {speed['batch']:,.0f}$\\times$ batch and "
        f"{speed['warm_median']:,.0f}$\\times$ median warm. G1 order and timing are primary paired tests; "
        "the measured constant-$Q$ timing effect did not cause a handoff. One saturated pair is guarded. " + primary_p + r"; Bonferroni $\alpha=0.025$."
    ))
    variants = prospective["ablation_metrics"]["all"]
    rows = []
    for variant in VARIANTS:
        raw, cal = (variants[variant][mode] for mode in ("raw", "cal"))
        rows.append([VARIANT_LABELS[variant], hits(raw), num(raw["medae_mib"]), num(raw["maxae_mib"]),
                     hits(cal), num(cal["medae_mib"]), num(cal["maxae_mib"])])
    strat = prospective["ablation_metrics"]
    groups = []
    for caption, key in (("OneVision", "family:OneVision"), ("InternVL3", "family:InternVL3"),
                         ("Native", "arm:native"), ("All", "arm:all")):
        m = strat[key]["full_4571"]["cal"]
        groups.append(f"{caption} {hits(m)}, {num(m['medae_mib'])} MiB")
    save(tab_dir, "tab_part3_g4_ablation.tex", table(
        "tab:part3-g4-ablation", "Prospective G4 ablation on 128 held-out cells.", "lrrrrrr",
        ["Component", "Raw hits", "Raw MedAE", "Raw MaxAE", "Cal. hits", "Cal. MedAE", "Cal. MaxAE"], rows,
        "Errors in MiB; 128/128 replay cells completed, no OOM or guards. Full calibrated strata: "
        + "; ".join(groups) + ". All eight full-model stage misses are InternVL3-1B/16K/all."
    ))

    rows = []
    for group, a in sorted(lock["archives"].items()):
        digest = a["sha256"]
        rows.append([r"\texttt{" + esc(a["file"]) + "}",
                     r"\texttt{" + digest[:32] + "}" + r"\newline\texttt{" + digest[32:] + "}",
                     a["receipts"], a["internal_files"], a["bad"]])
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
    note += r"\par 264 receipts; CRC 276/276, internal payload SHA-256 271/271. Commit 18d records three analytical warm repeats and one FakeTensor batch observation (repeated in the min/median/max schema)."
    save(supp_dir, "supp_tab_part3_provenance.tex", table(
        "tab:supp-part3-provenance", "Part 3 archive and execution provenance.", "lp{2.75in}rrr",
        ["Archive", "Outer SHA-256", "Receipts", "Members", "Bad"], rows, note, anchored=True
    ))

    audit = []
    for method in ("analytical", "fake"):
        for cohort, metrics in cpu["methods"][method]["metrics"].items():
            for mode, m in metrics.items():
                lo, hi = (100*x for x in m["wilson95"])
                audit.append([method, esc(cohort), mode, *score(m), rf"\mbox{{[{lo:.2f}, {hi:.2f}]}}"])
    chunks = [audit[i:i+24] for i in range(0, len(audit), 24)]
    fragments = [table(f"tab:supp-part3-cpu-{i+1}", "Pinned CPU stratified results.",
                       "lllrrrrr", ["Method", "Cohort", "Mode", "Hits", "MedAE", "MaxAE", "MeanAE", r"Wilson 95\%"],
                       subset, "Errors in MiB; cell-level Wilson interval in percent.", anchored=True)
                 for i, subset in enumerate(chunks)]
    paired = []
    for label, c in (g1["primary"] | g1["nulls"]).items():
        for pair in c["pairs"]:
            paired.append([esc(label), pair["sample"], pair["left_status"] + "/" + pair["right_status"],
                           num(pair.get("delta_mib"), 5, True), num(pair.get("predicted_delta_mib"), 5, True),
                           num(pair.get("elapsed_delta_s"), 4, True),
                           "/".join(esc(w) for w in pair.get("winners", [])) or "--"])
    for index, (title, note) in enumerate((
        ("G1 primary paired interventions by clip.", "Peak or CP--VT gap difference in MiB. Positive order delta means order20 minus order140. Exact two-sided " + primary_p + r"; Bonferroni $\alpha=0.025$."),
        ("G1 paired null controls by clip.", "Peak or CP--VT gap differences in MiB; the incomplete guarded pair is excluded from the observed-pair statistics."))):
        fragments.append(table(f"tab:supp-part3-g1-{index+1}", title, "lllrrrl",
                               ["Contrast", "Clip", "Status", "Meas. delta", "Pred. delta", "Wall delta (s)", "Winners"],
                               paired[index*16:(index+1)*16], note, spacing=4))
    factorial = [[esc(name), pair["sample"], num(pair["delta_mib"], 5, True),
                  num(pair["elapsed_delta_s"], 4, True), "/".join(esc(w) for w in pair["winners"])]
                 for name, c in g1["factorial_descriptive"].items() for pair in c["pairs"]]
    fragments.append(table("tab:supp-part3-g1-factorial", "G1 factorial descriptive contrasts.", "llrrl",
                           ["Contrast", "Clip", "Peak delta (MiB)", "Wall delta (s)", "Winners"], factorial))
    fragments.append(trace_table("tab:supp-part3-g1-guard", "G1 saturated placement guard traceback.",
                                 next(r for r in g1["rows"] if r["status"] == "guard")))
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
                           "Memory in MiB; reserved delta unavailable on OOM pairs. The 32K default--expandable spans are 57.81 MiB allocated and 1,510 MiB reserved."))
    rows = [[r"\mbox{" + esc(r["id"]) + "}", r["status"], r["candidate_status"], "yes" if r["parity"] else "no",
             max(e["cos_max_ulp"] for e in r["events"]), max(e["sin_max_ulp"] for e in r["events"])] for r in g2["guard_rows"]]
    fragments.append(table("tab:supp-part3-g2-guard", "G2 targeted shared-RoPE follow-up (15 launches).", "lllcrr",
                           ["Run", "Status", "Candidate", "Parity", "Cos max ULP", "Sin max ULP"], rows, spacing=6))
    rows = [[r"\mbox{" + esc(r["id"]) + "}", r["status"], num(r.get("measured_mib")), num(r.get("peak_mib")),
             num(r.get("probe_absolute_error_mib")), num(r.get("analytical_cal_error_mib")), num(r.get("gpu_wall_s"), 3)]
            for r in g3["rows"]]
    fragments.append(table("tab:supp-part3-g3", "G3 max-shape peak-only probe results.", "llrrrrr",
                           ["Cell", "Status", "Lean peak", "Probe peak", "Probe AE", "Analytical AE", "GPU (s)"], rows,
                           "Memory in MiB; stage N/A for all probes.", spacing=5))
    fragments.append(trace_table("tab:supp-part3-g3-guard", "G3 probe guard traceback.",
                                 next(r for r in g3["rows"] if r["status"] == "guard")))
    save(supp_dir, "supp_tab_part3_30_g1_g2_g3.tex", "\n".join(fragments))

    fragments = [table("tab:supp-part3-g4-dev", "G4 development trace ledger (Clip 453).", "llrllllrr",
                       ["Run", "Model", "Frames", "Arm", "Requested", "Returned", "Nonresident", "$a$ MiB", "MiB"],
                       [[esc(r["id"]), esc(r["model"]), r["frames"], r["arm"],
                         "yes" if r["requested_hidden_states"] else "no", "yes" if r["hidden_states"] else "no",
                         r"\mbox{$13a+9.125$}", num(r["a_bytes"]/2**20, 5), num(r["nonresident_mib"], 5)]
                        for r in g4["development"]["rows"]],
                       "12/12 traces. Nonresident blocks: five $a$, two $4a$, 1 MiB and 8.125 MiB. No prospective refit.", spacing=5)]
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
                               r"Errors in MiB. Full precision, MeanAE and Wilson 95\% intervals are in the Part 3 lock.", spacing=5))
    rows = []
    for r in prospective["full_cal_stage_misses"]:
        s = r["measured_stages_mib"]
        residual = r["full_cal_stage_residual_mib"]
        rows.append([esc(r["id"]), esc(r["measured_winner"]), esc(r["scores"]["full_4571"]["cal"]["predicted_winner"]),
                     num(s["chunk_prefill"] - s["vision_tower"], signed=True),
                     num(s["chunk_prefill"] - s["vision_tower"] + residual["chunk_prefill"] - residual["vision_tower"], signed=True),
                     num(residual["chunk_prefill"], signed=True)])
    fragments.append(table("tab:supp-part3-g4-misses", "G4 full-model stage misses (all eight 1B/16K/all cells).", "lllrrr",
                           ["Cell", "Observed", "Predicted", "Meas. CP--VT", "Pred. CP--VT", "CP residual"], rows, "CP residual = Pred. minus Meas. (MiB); Table XIV uses the opposite measured-minus-predicted convention.", spacing=7))
    rows = []
    for model, data in prospective["prefill_residual_by_model_budget"].items():
        for budget in ("784", "16000", "50000"):
            k = data[budget]["prefill_k_slots"]
            errors = data[budget]["signed_prefill_residual_mib"]
            rows.append([model, budget, f"{k['min']}--{k['max']}", num(errors["min"], signed=True),
                         num(errors["median"], signed=True), num(errors["max"], signed=True)])
    fragments.append(table("tab:supp-part3-g4-residual", "G4 full-model prefill residuals (all arm).", "llrrrr",
                           ["Model", "Budget", "Peak $k$ range", "Min", "Median", "Max"], rows,
                           "Signed residuals are prediction minus measurement (MiB), opposite to Table XIV. At 50K, worst 7B and 8B underprediction is 505.44 and 696.41 MiB.", spacing=9))
    save(supp_dir, "supp_tab_part3_g4_full.tex", "\n".join(fragments))
    return paths
