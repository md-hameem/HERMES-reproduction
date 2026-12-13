"""Build the manuscript figures, tables and abstract from the verified numbers lock."""

import argparse
import json
import re
from itertools import combinations
from math import ceil
from pathlib import Path
from shutil import copyfile
from statistics import median
from tempfile import TemporaryDirectory

import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch, Patch
from matplotlib.text import Text
from matplotlib.ticker import FuncFormatter, LogLocator

PAPER = Path(__file__).resolve().parents[1]
FIGURES = ("fig1", "fig2", "fig3", "fig4", "fig5")
TABLES = ("tab1_streamingbench", "tab2_calibration", "tab3_sweep", "tab4_capacity_parity",
          "tab5_capture_latency", "tab6_schedules", "tab7_stack")
BLUE, ORANGE, GREEN, GRAY, BLACK = "#0072B2", "#E69F00", "#009E73", "#E5E5E5", "#232323"
STAGES = {
    "vision_tower": "Vision tower", "projector_pool": "Projector / pool",
    "chunk_prefill": "Chunk prefill", "compression": "Compression",
    "qa_prefill": "QA prefill", "qa_decode": "QA decode", "naive": "Naive baseline",
}
STAGE_COLORS = {"chunk_prefill": BLUE, "vision_tower": GREEN, "qa_decode": ORANGE}
ARMS = {"native": "Native", "logits16": "Logits", "capture": "Logits + capture",
        "share_rope": "Logits + shared RoPE", "all": "Full stack"}
DPI = 400


def budget_label(budget):
    return f"{budget // 1000}K" if budget % 1000 == 0 else str(budget)


def scale(model):
    return model.upper()


def configuration(row):
    return f"{scale(row['model'])} / {row['frames']} / {budget_label(row['kv_budget'])}"


def short_mib(value, _position):
    return f"{value:,.0f}"


def panel(ax, label, title):
    ax.set_title(f"{label}  {title}", loc="left", fontweight="bold")


def pipeline(merged):
    stages = tuple(key for key in STAGES if key != "naive")
    assert set(stages) == set(merged["sweep"][0]["observed_stages_mib"])
    fig, ax = plt.subplots(figsize=(7.1, 2.55), layout="constrained")
    ax.set_axis_off()
    ax.set_xlim(-0.15, len(stages))
    ax.set_ylim(0, 4.5)
    for index, key in enumerate(stages):
        name = STAGES[key].replace(" / ", " /\n").replace(" ", "\n", 1) if key != "projector_pool" else "Projector /\npool"
        ax.add_patch(FancyBboxPatch((index + .01, 3.55), .76, .68,
                                   boxstyle="round,pad=.02,rounding_size=.05",
                                   ec="#AAAAAA", fc="#F4F4F4"))
        ax.text(index + .39, 3.89, name, ha="center", va="center",
                fontsize=8.3, fontweight="bold")
        if index < len(stages) - 1:
            ax.annotate("", (index + 0.92, 3.89), (index + 0.79, 3.89),
                        arrowprops={"arrowstyle": "->", "color": BLACK, "lw": 0.75})
    bands = [
        (2.66, 0, len(stages) - 0.20, "#D4EAF3", "Model weights, KV state and RoPE tables"),
        (1.87, 0, 1.66, "#C9E9E1", "Vision hidden states\nand projected features"),
        (1.87, 2, .84, "#F8E5B4", "Visual logits"),
        (1.87, 4.36, 1.43, "#F8E5B4", "Live stream KV +\nQA K/V expansion"),
    ]
    for y, x, length, color, label in bands:
        ax.barh(y, length, left=x, height=.56, color=color, edgecolor="none")
        ax.text(x + .06, y, label, va="center", fontsize=8.3)
    edits = [
        (.34, 1.48, .20, "Capture the final pre-norm state\nRelease the hidden-state stack", GREEN),
        (2.44, 1.48, 2.28, "Keep the last\nvisual logit row", BLUE),
        (3.83, 2.29, 3.52, "Share RoPE tables\nacross layers", BLACK),
    ]
    for x, y, tx, label, color in edits:
        ax.annotate("", (x, y + .08), (x, .98), arrowprops={"arrowstyle": "->", "color": color})
        ax.text(tx, .84, label, color=color, va="top", fontweight="bold", fontsize=8.3)
    return fig


def preflight(merged):
    probe = merged["probe"]["stages"]
    slots = sorted({r["slots"] for r in probe})
    stages = ("visual_prefill", "hermes_scoring", "hermes_pruning")
    fig, ax = plt.subplots(figsize=(5.1, 3.15), layout="constrained")
    for delta, count, color in zip((-.19, .19), slots, (BLUE, ORANGE), strict=True):
        rows = [next(r for r in probe if r["slots"] == count and r["stage"] == stage)
                for stage in stages]
        bars = ax.bar([i + delta for i in range(len(rows))],
                      [r["peak_allocated_MiB"] for r in rows], .34, color=color,
                      label=f"{budget_label(round(count, -3))} budget")
        scorer = rows[stages.index("hermes_scoring")]
        ax.bar_label(bars, fmt=short_mib_value, padding=3, fontsize=8.3)
        payload = scorer["retained_score_tensor_payload_mib"]
        ax.bar(stages.index("hermes_scoring") + delta, payload, .34, facecolor="none",
               edgecolor=BLACK, linewidth=.4, hatch="///")
        if count == slots[-1]:
            ax.annotate(f"Retained scorer\n{payload:,.1f} MiB",
                        (1 + delta, payload * .59), (1.72, payload * .78),
                        ha="center", va="center", fontsize=8.3,
                        bbox={"boxstyle": "round,pad=.24", "fc": "white", "ec": "none"},
                        arrowprops={"arrowstyle": "-", "color": BLACK, "linewidth": .65})
    ax.set_xticks(range(len(stages)), ["Visual\nprefill", "HERMES\nscoring", "HERMES\npruning"])
    ax.set_ylabel("Peak allocated (MiB)")
    ax.set_ylim(0, ax.get_ylim()[1]*1.15)
    delta_kv = merged["probe"]["historical_saturated_kv_delta_mib"]
    ax.text(.02, .89, f"KV payload increase\n{delta_kv:,.1f} MiB",
            transform=ax.transAxes, va="top", fontsize=8.3)
    handles, labels = ax.get_legend_handles_labels()
    ax.legend(handles + [Patch(facecolor="white", edgecolor=BLACK, hatch="///")],
              labels + ["Retained scorer payload"], loc="lower center", bbox_to_anchor=(.5, 1.03),
              ncols=2, fontsize=8.3, columnspacing=1.0)
    return fig


def anchor(merged):
    rows = merged["anchors"]
    fig, ax = plt.subplots(figsize=(7.1, 3.10), layout="constrained")
    x = range(len(rows))
    peak_labels = []
    for delta, field, color, label in ((-.20, "allocated_mib", BLUE, "Allocated"),
                                        (.20, "reserved_mib", GRAY, "Reserved")):
        bars = ax.bar([i + delta for i in x], [r[field] for r in rows], .33, color=color,
                      edgecolor=BLUE if field == "allocated_mib" else "#707070", linewidth=.55, label=label)
        peak_labels.extend(ax.bar_label(
            bars, fmt=short_mib_value if field == "allocated_mib" else "{:,.0f}",
            padding=2, fontsize=8.3))
    labels = [
        f"{ARMS[r['arm']]}\n{STAGES[r['stage']]}\n"
        f"{len(r['rope_rows'])} table {'pair' if len(r['rope_rows']) == 1 else 'pairs'}"
        for r in rows
    ]
    ax.set_xticks(list(x), labels)
    ax.set_ylabel("Peak GPU memory (MiB)")
    ax.set_ylim(0, ax.get_ylim()[1]*1.14)
    full = next(r for r in rows if r["arm"] == "all")
    native = next(r for r in rows if r["arm"] == "native")
    alloc = 100 * (1 - full["allocated_mib"] / native["allocated_mib"])
    reserve = 100 * (1 - full["reserved_mib"] / native["reserved_mib"])
    savings = ax.annotate(f"−{alloc:.1f}% allocated\n−{reserve:.1f}% reserved",
                          (rows.index(full), full["reserved_mib"]), xytext=(0, 43),
                          textcoords="offset points", ha="center", va="bottom",
                          fontsize=8.3, fontweight="bold")
    ax.legend(loc="upper right", ncols=2)
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    if any(savings.get_window_extent(renderer).overlaps(label.get_window_extent(renderer))
           for label in peak_labels):
        raise ValueError("Anchor savings label overlaps a peak label")
    return fig


def short_mib_value(value):
    return f"{value:,.2f}"


def validation(merged, tolerance):
    rows = merged["sweep"]
    fig = plt.figure(figsize=(7.1, 5.85), layout="constrained")
    grid_spec = fig.add_gridspec(2, 2, height_ratios=[17, 2])
    left = grid_spec[0, 0].subgridspec(2, 1, height_ratios=[3, 1.6])
    ax = fig.add_subplot(left[0])
    zoom = fig.add_subplot(left[1])
    detail = zoom.inset_axes([.62, .07, .35, .46])
    errors = fig.add_subplot(grid_spec[0, 1])
    legend = fig.add_subplot(grid_spec[1, :])
    legend.set_axis_off()
    peak_max = max(max(r["allocated_mib"], r["predicted_peak_MiB"]) for r in rows)
    small, large = sorted({r["model"] for r in rows}, key=lambda model: float(model.rstrip("b")))
    ax.plot([0, peak_max*1.08], [0, peak_max*1.08], "--", color="#777777", lw=.8, zorder=0)
    for i, r in enumerate(rows):
        color = STAGE_COLORS[r["observed_stage"]]
        marker = "o" if r["model"] == small else "^"
        control = not r["scored"]
        face = "white" if control or r["model"] == small else color
        ax.scatter(r["allocated_mib"], r["predicted_peak_MiB"], marker=marker,
                   facecolors=face, edgecolors=color, s=30, linewidth=1.05)
        errors.hlines(i, r["error_mib"], r["naive_error_mib"], color="#909090", lw=.75)
        errors.scatter(r["error_mib"], i, marker=marker, s=20, edgecolors=color,
                       facecolors=face, linewidth=1.05)
        errors.scatter(r["naive_error_mib"], i, marker="x", color="#707070", s=19, linewidth=.85)
    panel(ax, "a", "Predicted vs. measured")
    ax.set(xlabel="Measured allocated peak (MiB)", ylabel="Predicted allocated peak (MiB)",
           xlim=(0, peak_max*1.08), ylim=(0, peak_max*1.08), aspect="equal")
    ax.set_anchor("N")
    stages = [Line2D([0], [0], marker="s", color=c, linestyle="none", markersize=5, label=STAGES[k])
              for k, c in STAGE_COLORS.items()]
    ax.legend(handles=stages, loc="upper left", fontsize=8.3)
    # Two nested views use identical coordinates, with no point displacement.
    zoom.set_title(f"{scale(small)} detail (MiB)", loc="left", fontsize=8.4)
    for view, low, high in ((zoom, 1500, 5200), (detail, 2020, 2130)):
        view.plot([low, high], [low, high], "--", color="#777777", lw=.75)
        for row in rows:
            x, y = row["allocated_mib"], row["predicted_peak_MiB"]
            if row["model"] == small and low <= min(x, y) and max(x, y) <= high:
                view.scatter(x, y, s=16, facecolors="white", edgecolors=STAGE_COLORS[row["observed_stage"]])
                if view is detail:
                    view.annotate(budget_label(row["kv_budget"]), (x, y), xytext=(-3, 8),
                                  textcoords="offset points", ha="right", fontsize=8.3,
                                  bbox=dict(facecolor="white", edgecolor="none", pad=.3))
        view.set(xlim=(low, high), ylim=(low, high))
    zoom.set_xticks([2000, 3000, 4000, 5000])
    zoom.set_yticks([2000, 3000, 4000, 5000])
    zoom.xaxis.set_major_formatter(FuncFormatter(short_mib))
    zoom.yaxis.set_major_formatter(FuncFormatter(short_mib))
    detail.set(xticks=[], yticks=[])
    for spine in detail.spines.values():
        spine.set_visible(True)
        spine.set_color("#888888")
    panel(errors, "b", "Error vs. naive baseline")
    errors.set_xscale("log")
    errors.xaxis.set_major_locator(LogLocator(base=100))
    errors.xaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:,g}"))
    errors.set_xlabel("Absolute allocated-peak error (MiB)")
    errors.set_yticks(range(len(rows)), [
        f"{configuration(r)} / {'N' if r['arm'] == 'native' else 'S'}{'*' if not r['scored'] else ''}"
        for r in rows], fontsize=8.3)
    errors.invert_yaxis()
    section_break = sum(r["model"] == small for r in rows) - .5
    errors.axhline(section_break, lw=.65, color="#BFBFBF", zorder=0)
    errors.axvline(tolerance, linestyle="--", color="#696969", lw=.75, zorder=0)
    errors.annotate(f"{tolerance:g} MiB", (tolerance, 1), xycoords=errors.get_xaxis_transform(),
                    xytext=(-4, -3), textcoords="offset points",
                    ha="right", va="top", fontsize=8.3, color="#555555")
    symbols = [
        Line2D([], [], ls="none", marker="o", mfc="white", color=BLACK, label=scale(small)),
        Line2D([], [], ls="none", marker="^", color=BLACK, label=scale(large)),
        Line2D([], [], ls="none", marker="^", mfc="white", color=BLACK,
               label=f"{scale(large)} capacity control (N*)"),
        Line2D([], [], ls="none", marker="x", color="#707070", label="Naive baseline"),
        Line2D([], [], ls="none", color="none", label="N = Native"),
        Line2D([], [], ls="none", color="none", label="S = Full stack"),
    ]
    legend.legend(handles=symbols, loc="center", ncols=3, fontsize=8.3, handlelength=1.1,
                  columnspacing=1.5, labelspacing=.42)
    return fig


def tex(text):
    return (str(text).replace("&", r"\&").replace("%", r"\%").replace("_", r"\_")
            .replace("#", r"\#"))


def fmt(value):
    return f"{value:,.2f}"


def whole_mib(value):
    if int(value) != value:
        raise ValueError(f"Expected exact integer reserved memory in MiB, got {value}")
    return f"{int(value):,}"


def interval(values):
    return f"$[{fmt(values[0])}, {fmt(values[1])}]$"


def ratio(numerator, denominator):
    return f"{numerator}/{denominator}"


def row(values):
    return " & ".join(map(str, values)) + r" \\"


def grid(columns, headers, rows, groups=""):
    # A fixed width keeps the panel edges aligned even with different column counts.
    spec = columns.replace(" S", " Z")
    return "\n".join([rf"\begin{{tabular*}}{{\linewidth}}{{@{{\extracolsep{{\fill}}}}{spec}@{{}}}}",
                      r"\toprule", *([groups] if groups else []),
                      row(headers), r"\midrule", *rows, r"\bottomrule", r"\end{tabular*}"])


def table(folder, name, caption, *grids, notes=""):
    titles = {
        TABLES[5]: ("Crossover endpoints", "Fixed configuration, different schedules"),
        TABLES[0]: ("Matched-budget accuracy", "Small-cache diagnostic"),
        TABLES[1]: ("Runtime", "Frozen offsets", "Anchor ablation"),
        TABLES[3]: ("Capacity thresholds", "Exact parity"),
        TABLES[4]: ("Replay peaks", "Paired timing by run order"),
    }
    if name in titles:
        panels = [rf"\noindent\textbf{{({letter}) {title}}}\par\smallskip" + "\n" + grid_text
                  for letter, (title, grid_text) in zip("abc", zip(titles[name], grids, strict=True))]
        body = "\n\\par\\medskip\n".join(panels)
    else:
        body, = grids
    size = r"\footnotesize" if name in (TABLES[2], *TABLES[5:]) else r"\small"
    content = ("%% Generated from paper/numbers_lock.json.\n"
               "\\begin{table}[pos=tbp]\n\\centering\\setlength{\\tabcolsep}{3pt}\n"
               "\\begin{minipage}{\\linewidth}\n\\raggedright\n"
               f"\\caption{{{caption}}}\n\\label{{{name.split('_')[0]}}}\n\\par\\smallskip\n"
               f"{size}\\renewcommand{{\\arraystretch}}{{1.13}}\n{body}\n"
               + (f"\\par\\smallskip\\raggedright\\footnotesize {notes}\n" if notes else "")
               + "\\end{minipage}\n\\end{table}\n")
    (folder / f"{name}.tex").write_text(content, encoding="utf-8", newline="\n")


def streamingbench(folder, lock):
    bench = lock["streamingbench"]
    rows = []
    for name, b in bench.items():
        rows.append(row([name.replace("_", " ").capitalize(), f'{b["questions"]:,}', fmt(b["hermes_pct"]),
                         fmt(b["fifo_pct"]), fmt(b["delta_pp"]), interval(b["video_cluster_ci95_pp"])
                         if "video_cluster_ci95_pp" in b else "---", f"{b['mcnemar_p']:.3f}"]))
    gate = lock["gate1"]
    gate_rows = [row([label.capitalize(), b["questions"], b["correct"]["fifo4k"],
                      b["correct"]["fifo784"], b["correct"]["hermes784"],
                      rf"\StudyValue{{{label.split()[0]}BudgetP}}",
                      "$" + fmt(b["comparisons"]["fifo784_minus_fifo4k"]["median_paired_peak_allocated_mib"]) + "$"])
                 for label, b in gate.items()]
    budgets = sorted({r["kv_budget"] for r in lock["merged"]["sweep"]})
    baseline = budget_label(budgets[1])
    small = budget_label(budgets[0])
    table(folder, TABLES[0], "Matched-budget StreamingBench accuracy (upper panel) and a separate small-cache diagnostic (lower panel).",
          grid("l r S S S c S", ["Subset", "Questions", r"HERMES (\%)", r"FIFO (\%)", r"$\Delta$ pp",
               r"95\% CI (pp)", "$p$"], rows),
          grid("l r r r r S S", ["Diagnostic", "Questions", f"FIFO {baseline}", f"FIFO {small}",
               f"HERMES {small}", "$p$", r"$\Delta$ alloc. (MiB)"], gate_rows),
          notes=rf"The benchmark interval is video-clustered and $p$ is from the exact paired McNemar test. "
                rf"Panel (b) gives correct counts. Its $p$ compares the FIFO budgets and $\Delta$ is the median paired peak change (FIFO {small} minus FIFO {baseline}).")


def calibration(folder, lock):
    m = lock["merged"]
    hardware = m["runtime"]
    runtime = row([tex(hardware["gpu"]), fmt(hardware["total_MiB"]), tex(hardware["torch"]),
                   tex(hardware["cuda"]), tex(hardware["transformers"])])
    offsets = [row([STAGES[k], fmt(v)]) for k, v in m["calibration_offsets_mib"].items()]
    anchor_rows = [row([ARMS[r["arm"]], fmt(r["allocated_mib"]), whole_mib(r["reserved_mib"]),
                        STAGES[r["stage"]], len(r["rope_rows"]), f'{max(r["rope_rows"]):,}']) for r in m["anchors"]]
    table(folder, TABLES[1],
          f"Runtime, frozen offsets, and sample {m['calibration_sample']} anchor ablation.",
          grid("l S l l l", ["GPU", "Visible MiB", "PyTorch", "CUDA", "Transformers"], [runtime]),
          grid("l S", ["Offset", "MiB"], offsets),
          grid("l S r l r r", ["Arm", "Alloc. (MiB)", "Reserved (MiB)", "Peak stage", "Table pairs", "RoPE rows"], anchor_rows),
          notes=f"Anchor frames per chunk: {m['calibration_frames']}. KV budget: {m['calibration_budget']}.")


STAGE_CODES = {"chunk_prefill": "CP", "vision_tower": "VT", "qa_decode": "QD"}
ERROR_HEADERS = (r"$\Delta$", r"$|\Delta|\,\%$")


def sweep(folder, lock):
    m = lock["merged"]
    rows = []
    for index, r in enumerate(m["sweep"], 1):
        flag = r"\textsuperscript{*}" if not r["scored"] else ""
        if flag:
            rows.append(r"\midrule")
        rows.append(row([scale(r["model"]), r["frames"], budget_label(r["kv_budget"]),
                         ("N" if r["arm"] == "native" else "S")+flag,
                         fmt(r["predicted_peak_MiB"]), fmt(r["allocated_mib"]), whole_mib(r["reserved_mib"]),
                         rf"$\StudyValue{{sweepSigned{index}}}$", fmt(r["error_pct"]), fmt(r["naive_error_mib"]),
                         rf"\StudyValue{{sweepRatio{index}}}", STAGE_CODES[r["predicted_winning_stage"]],
                         STAGE_CODES[r["observed_stage"]]]))
    s = m["all_summary"]
    table(folder, TABLES[2], "Held-out peak forecasts and measured bottleneck stages.",
          grid("l r r l S S r S S S S c c", ["Model", "$F$", "KV", "Arm", "Pred.", "Alloc.", "Res.",
               *ERROR_HEADERS, "Naive err.", "Res./Alloc.", "Pred.", "Obs."], rows,
               groups=" & " * 11 + r"\multicolumn{2}{c}{Peak stage} \\" + "\n"
                      + r"\cmidrule(lr){12-13}"),
          notes=(r"$N = \text{native}$; $S = \text{full stack}$. CP = chunk prefill, VT = vision tower, and QD = QA decode. "
                 f"Memory is in MiB. Signed error is predicted minus allocated; naive error is absolute. "
                 f"The numeric gate covers {m['scored_summary']['cells']} "
                 f"of the {s['cells']} cells. "
                 r"\textsuperscript{*}Capacity control outside the numeric gate. "
                 f"Stage agreement {s['stages_correct']}/{s['cells']}. Median absolute errors "
                 f"{fmt(s['median_error_mib'])} MiB (frozen) and {fmt(s['naive_median_error_mib'])} MiB (naive)."))


def capacity(folder, lock):
    m = lock["merged"]
    rows = []
    checks = m["capacity_boundaries"][0]["thresholds"]
    limits = [f"{b['mib']//1024} GiB" for b in checks]
    for r in m["capacity_boundaries"]:
        _, model, _, kv, arm = r["cell"].split("-")
        flags = ["Yes" if b[field] else "No" for b in r["thresholds"]
                 for field in ("allocated_below", "reserved_below")]
        rows.append(row([f"{scale(model)} / {budget_label(int(kv[2:]))} / {ARMS[arm]}",
                         fmt(r["allocated_mib"]), whole_mib(r["reserved_mib"]), *flags]))
    p = m["parity"]
    scores = [row([scale(k) if k != "Total" else k, ratio(r["greedy"], r["pairs"]), ratio(r["choices"], r["pairs"])])
              for k, r in [*p["per_backbone"].items(), ("Total", p["total"])]]
    groups = row(["", "", "", *(rf"\multicolumn{{2}}{{c}}{{Below {limit}}}" for limit in limits)])
    groups += "\n" + r"\cmidrule(lr){4-5}\cmidrule(lr){6-7}"
    table(folder, TABLES[3], "Capacity reference checks and exact held-out parity.",
          grid("l S r c c c c", ["Cell", "Alloc. MiB", "Res. MiB", "Alloc.", "Res.", "Alloc.", "Res."],
               rows, groups=groups),
          grid("l c c", ["Backbone", "Greedy tokens", "Answer choices"], scores),
          notes=f"Capacity comparisons use measured peaks on the study GPU. Parity covers {len(p['clips'])} clips and {p['distinct_questions']} distinct questions.")


CONTROL_ROWS = (("splitBase", "split8", "baseline16"),
                ("logitsBase", "logits16", "baseline16"),
                ("logitsSplit", "logits16", "split8"))


def latency(folder, lock):
    g = lock["gate0_logits"]
    capture = lock["gate0_capture"]["clips"]
    mem = [row([rf"\StudyValue{{{left}Label}} vs. \StudyValue{{{right}Name}}",
                r"\StudyValue{logitsControlClips}", rf"$\StudyValue{{{key}Alloc}}$",
                rf"$\StudyValue{{{key}Res}}$", r"\StudyValue{controlParity}"])
           for key, left, right in CONTROL_ROWS]
    allocated = median(r["candidate_minus_baseline_mib"]["replay_peak_allocated_mib"] for r in capture)
    reserved = median(r["candidate_minus_baseline_mib"]["replay_peak_reserved_mib"] for r in capture)
    mem.append(row(["Capture vs. logits", len(capture), fmt(allocated), whole_mib(reserved),
                    sum(r["exact_answer_and_cache_trace_parity"] for r in capture)]))
    mem = [re.sub(r"(?<= & )(-[0-9.]+)(?= & )", r"$\1$", line) for line in mem]
    timing_rows = []
    tower = lock["latency_tower"]["timing_candidate_minus_baseline_ms"]["vision_tower"]["high_ingestion_q1_q4"]
    lean = lock["latency_host"]["headline_lean_ttft"]
    for order, h in lean.items():
        t = tower[order]
        order_name = order.replace("_", " ").capitalize()
        timing_rows.extend([row(["CUDA tower", order_name, len(t["pairs"]), fmt(t["median"]),
                                  interval(t["bootstrap_95"])]),
                            row(["Lean TTFT", order_name, len(h["pairs_ms"]), fmt(h["median_ms"]),
                                 interval(h["ci95_ms"])])])
    table(folder, TABLES[4], "Replay peaks for the logits and capture controls (upper panel) and paired capture timing by run order (lower panel).",
          grid("l r S r r", ["Comparison", "Clips", r"$\Delta$ alloc. MiB", r"$\Delta$ res. MiB",
               "Parity clips"], mem),
          grid("l l r S c", ["Metric", "Run order", "Pairs", "Median (ms)", r"95\% CI (ms)"], timing_rows),
          notes="Deltas are candidate minus baseline. The CUDA tower summary pools high-ingestion questions within a repeat. Lean TTFT is the headline latency metric.")


def schedules(folder, lock):
    rows = lock["session_a"]["rows"]

    def panel_grid(group):
        return grid("r r r r r r r r r r l",
                    ["Clip", "Scale", "$F$", "KV", "Pred.", "Alloc.", "Res.", *ERROR_HEADERS, "Margin", "Stage"],
                    [row([r["sample"], scale(r["model"]), r["frames"], f'{r["budget"]:,}',
                          f'{r["predicted"]:,.2f}', f'{r["allocated"]:,.2f}', f'{r["reserved"]:,.0f}',
                          "$" + f'{r["signed_error_mib"]:+.2f}$', fmt(r["pct"]), fmt(r["margin"]), STAGE_CODES[r["observed"]]])
                     for r in group])
    table(folder, TABLES[5], "Prospective full-stack forecasts on additional schedules. "
          "Each stage prediction matched the observed winner.",
          panel_grid(rows[:-2]), panel_grid(rows[-2:]),
          notes=r"Memory in MiB. $\Delta$ is predicted minus allocated peak. Absolute percentage error uses the allocated peak as denominator. Margin is the measured "
                "gap between the two largest stage peaks in the attribution replay. "
                "CP, VT, and QD denote chunk prefill, vision tower, and QA decode.")


def stack_latency(folder, lock):
    lat = lock["session_a"]["latency"]
    metrics = {"stream_ttft_ms": "Streaming TTFT (ms)", "qa_ttft_ms": "QA-only TTFT (ms)",
               "answer_ms": "Answer latency (ms)", "decode_tps": "Decode (tokens/s)",
               "frames_s": "Frames/s", "answers_s": "Answers/s"}
    lines = []
    for model in lat["plan"]["models"]:
        for metric, label in metrics.items():
            cells = [scale(model), label]
            for order in ("native", "all"):
                group = "replay" if metric in ("frames_s", "answers_s") else "visual"
                v = lat["orders"][f"{model}/{order}-first/{group}"][metric]
                d, lo, hi = v["delta_ci"]
                p = 2 if abs(v["native"]) > 100 else 3
                cells.extend([f'{v[k]:,.{p}f}' for k in ("native", "all")])
                cells.append("$" + f"{d:+.{p}f}~[{lo:.{p}f}, {hi:.{p}f}]$")
            lines.append(row(cells))
        lines.append(r"\addlinespace")
    body = grid("l l r r r r r r", ["Scale", "Metric", "N", "S", r"$\Delta$ [CI]", "N", "S", r"$\Delta$ [CI]"],
                lines[:-1], r"& & \multicolumn{3}{c}{Native first} & \multicolumn{3}{c}{Stack first}\\"
                r"\cmidrule(lr){3-5}\cmidrule(lr){6-8}")
    table(folder, TABLES[6], f"Alternating-order replay on clip {lat['plan']['sample']}. "
          "Streaming gains at the larger scale persist in both orders.", body,
          notes=r"N and S are native and full-stack medians. $\Delta$ is the median paired difference "
                rf"(S minus N) with a {lat['confidence']}\% percentile bootstrap interval. It can differ from the difference "
                r"of the marginal medians. Replay rates share the same elapsed time.")


def schedule_figure(session):
    fig = plt.figure(figsize=(6.75, 4.1))
    left = fig.add_axes([.355, .17, .16, .72])
    right = fig.add_axes([.68, .31, .29, .53])
    rows = session["rows"]
    left.set_ylim(len(rows)-.5, -1.5)
    left.set_xlim(-75, 18)
    left.axvline(0, color=BLACK, lw=.8, ls="--")
    left.grid(axis="x", color=GRAY)
    left.set_xticks([-60, -30, 0])
    left.set_yticks([])
    left.set_xlabel("Predicted − measured (MiB)")
    trans = left.get_yaxis_transform()
    cols = [-2.02, -1.61, -1.19, -.85, -.08]
    for pos, name in zip(cols, ["Clip", "Scale", "F", "KV", "Peak"]):
        left.text(pos, -1, name, transform=trans, ha="right" if name == "Peak" else "center",
                  va="center", fontweight="bold")
    symbols = {"vision_tower": "s", "qa_decode": "o", "chunk_prefill": "^"}
    for i, r in enumerate(rows):
        if i % 2 == 0:
            left.plot([-2.2, 1], [i-.5]*2, transform=trans, clip_on=False,
                      color=BLACK if i == len(rows)-2 else GRAY, lw=.8)
        for pos, value in zip(cols, [r["sample"], scale(r["model"]), r["frames"], f'{r["budget"]/1000:g}']):
            left.text(pos, i, str(value), transform=trans, ha="center", va="center")
        left.text(cols[-1], i, f'{r["allocated"]:,.0f}', transform=trans, ha="right", va="center")
        left.plot([0, r["signed_error_mib"]], [i]*2, color="#777777", lw=1)
        stage = r["observed"]
        left.plot(r["signed_error_mib"], i, marker=symbols[stage], color=STAGE_COLORS[stage], ms=5)
    fig.text(.015, .948, "(a)   Peak error by schedule", weight="bold")
    fig.text(.56, .948, "(b)   Streaming TTFT", weight="bold")
    fig.legend([Line2D([], [], marker=symbols[k], color=STAGE_COLORS[k], ls="") for k in symbols],
               [STAGES[k] for k in symbols], loc="lower left", ncol=3, handletextpad=.2,
               columnspacing=.8, bbox_to_anchor=(0, 0))
    right.axvline(0, ls="--", lw=.9, color=BLACK)
    right.axhline(1.5, color=GRAY, lw=1)
    labels = []
    for model in session["latency"]["plan"]["models"]:
        for order, marker, color in (("native", "o", BLUE), ("all", "s", BLACK)):
            d, lo, hi = session["latency"]["orders"][f"{model}/{order}-first/visual"]["stream_ttft_ms"]["delta_ci"]
            right.errorbar(d, len(labels), xerr=[[d-lo], [hi-d]], fmt=marker, color=color, capsize=3, ms=5)
            labels.append(scale(model) + "\n" + ("N first" if order == "native" else "S first"))
    right.set_yticks(range(len(labels)), labels)
    right.set_ylim(len(labels)-.5, -.5)
    right.set_xlabel("Stack − native (ms)")
    right.set_xlim(-500, 85)
    right.set_xticks([-400, -200, 0])
    return fig


def abstract_tex(text):
    return "% Generated from paper/numbers_lock.json.\n" + tex(text) + "\n"


def study_values_tex(lock):
    all_pairs = lock["streamingbench"]["all"]
    episodic = lock["streamingbench"]["episodic_memory"]
    gate = lock["gate1"]["episodic memory"]
    small = gate["comparisons"]["fifo784_minus_fifo4k"]
    m = lock["merged"]
    method = lock["intervention_evidence"]
    probe = m["probe"]
    budget_short, budget_long = sorted(probe["historical_peak_allocated_mib"], key=int)
    past_short, past_long = (probe["historical_peak_allocated_mib"][budget]
                             for budget in (budget_short, budget_long))
    visual, scorer = (sorted((row for row in probe["stages"] if row["stage"] == stage),
                             key=lambda row: row["slots"])
                      for stage in ("visual_prefill", "hermes_scoring"))
    v_short, v_long = (row["peak_allocated_MiB"] for row in visual)
    s_short, s_long = (row["peak_allocated_MiB"] for row in scorer)
    payload_short, payload_long = (row["retained_score_tensor_payload_mib"] for row in scorer)
    ci_low, ci_high = all_pairs["video_cluster_ci95_pp"]
    frames, patches, vision_width = method["vision_gate_shape"]
    values = {
        "pairedQuestions": f"{all_pairs['questions']:,}",
        "pairedVideos": all_pairs["videos"],
        "pairedHermesPct": fmt(all_pairs["hermes_pct"]),
        "pairedFifoPct": fmt(all_pairs["fifo_pct"]),
        "pairedDelta": f"{all_pairs['delta_pp']:+.2f}",
        "pairedCiLow": f"{ci_low:+.2f}", "pairedCiHigh": f"{ci_high:+.2f}",
        "pairedP": f"{all_pairs['mcnemar_p']:.3f}",
        "episodicQuestions": episodic["questions"], "episodicPct": fmt(episodic["fifo_pct"]),
        "episodicP": f"{episodic['mcnemar_p']:.3f}", "gateQuestions": gate["questions"],
        "gateLosses": small["losses"], "gateAllocDelta": fmt(small["median_paired_peak_allocated_mib"]),
        "gateCompleteEviction": method["complete_eviction_cases"], "gateReviewed": method["reviewed_regressions"],
        "historicalShort": f"{past_short/1024:.3f}", "historicalLong": f"{past_long/1024:.3f}",
        "historicalDelta": f"{past_long-past_short:,.2f}",
        "kvPayloadDelta": fmt(probe["historical_saturated_kv_delta_mib"]),
        "visionPrefillShort": f"{v_short:,.2f}", "visionPrefillLong": f"{v_long:,.2f}",
        "visionPrefillDelta": f"{v_long-v_short:,.2f}", "scoreShort": f"{s_short:,.2f}",
        "scoreLong": f"{s_long:,.2f}", "scoreDelta": f"{s_long-s_short:,.2f}",
        "scorePayloadDelta": f"{payload_long-payload_short:,.2f}", "scorePayloadLong": f"{payload_long:,.2f}",
        "shortBudget": budget_label(int(budget_short)), "longBudget": budget_label(int(budget_long)),
        "shortVisualSlots": f"{int(budget_short):,}", "longVisualSlots": f"{int(budget_long):,}",
        "shortTotalSlots": f"{scorer[0]['slots']:,}", "longTotalSlots": f"{scorer[1]['slots']:,}",
        "smallBudget": m["calibration_budget"], "calClip": m["calibration_sample"],
        "calArms": len(m["anchors"]), "calScale": scale(method["calibration_model"]),
        "largeScale": scale(max(method["decoder_layer_counts"], key=lambda key: float(key.rstrip("b")))),
        "visualTokens": method["visual_tokens_per_frame"], "visionStateCount": method["vision_state_count"],
        "guardFrames": frames, "visionPatches": patches, "visionWidth": vision_width,
        "smallLayers": method["decoder_layer_counts"]["0.5b"], "largeLayers": method["decoder_layer_counts"]["7b"],
        "ropeStartRows": f"{method['rope_initial_rows']:,}",
        "ropeExpandedRows": f"{method['rope_precompaction_rows']:,}",
        "ropeWitness": method["rope_trace_sample"],
    }
    anchors = {row["arm"]: row for row in m["anchors"]}
    native, logits, full = (anchors[arm] for arm in ("native", "logits16", "all"))
    sweep = m["sweep"]
    control, = (row for row in sweep if not row["scored"])
    exception_row, = (row for row in sweep if row["naive_error_mib"] < row["error_mib"])
    other_errors = [row["naive_error_mib"] for row in sweep if row != exception_row]
    parity = m["parity"]
    capacities = {row["cell"]: row for row in m["capacity_boundaries"]}
    short_full, long_full, long_native = (
        next(row for key, row in capacities.items() if key.endswith(suffix))
        for suffix in (f"kv{m['calibration_budget']}-all", f"kv{control['kv_budget']}-all",
                       f"kv{control['kv_budget']}-native"))
    cap_small, cap_large = (row["mib"] // 1024 for row in short_full["thresholds"])
    capture = lock["gate0_capture"]["clips"]
    latency = lock["latency_host"]["headline_lean_ttft"]
    logits_controls = lock["gate0_logits"]["clips"]
    values.update({
        "gpuName": tex(m["runtime"]["gpu"]), "gpuVisible": f"{m['runtime']['total_MiB']:,.2f}",
        "gpuClass": ceil(m["runtime"]["total_MiB"] / 1024),
        "studyDtype": {"torch.float16": "FP16"}[m["dtype"]],
        "torchVersion": m["runtime"]["torch"], "cudaVersion": m["runtime"]["cuda"],
        "transformersVersion": m["runtime"]["transformers"],
        "parentShortHash": lock["sources"]["parent"]["sha256"][:8],
        "completionShortHash": lock["sources"]["completion"]["sha256"][:8],
        "parentHash": lock["sources"]["parent"]["sha256"], "completionHash": lock["sources"]["completion"]["sha256"],
        "calFrames": m["calibration_frames"], "offsetCount": len(m["calibration_offsets_mib"]),
        "nativeAllocated": f"{native['allocated_mib']:,.2f}", "stackAllocated": f"{full['allocated_mib']:,.2f}",
        "nativeReserved": f"{native['reserved_mib']:,.0f}", "stackReserved": f"{full['reserved_mib']:,.0f}",
        "anchorAllocatedSavingPct": f"{full['allocated_reduction_pct']:.1f}",
        "anchorReservedSavingPct": f"{100*(1-full['reserved_mib']/native['reserved_mib']):.1f}",
        "sharingSaving": fmt(logits["allocated_mib"] - anchors["share_rope"]["allocated_mib"]),
        "combinedSaving": fmt(logits["allocated_mib"] - full["allocated_mib"]),
        "sharingRange": "--".join(map(str, lock["rope_preregistration"]["sharing_mib"])),
        "combinedRange": "--".join(map(str, lock["rope_preregistration"]["combined_mib"])),
        "sweepClip": control["sample"],
        "sweepFrames": ", ".join(map(str, sorted({row["frames"] for row in sweep}))),
        "sweepBudgets": ", ".join(budget_label(b) for b in sorted({row["kv_budget"] for row in sweep})),
        "sweepCellCount": len(sweep), "stageMatches": m["all_summary"]["stages_correct"],
        "scoredCount": m["numeric_gate"]["fit_cells"], "scoredPass": sum(
            row["scored"] and row["within_limits"] is True for row in sweep),
        "absoluteLimit": f"{lock['gate_limits']['absolute_mib']:g}",
        "relativeLimit": f"{lock['gate_limits']['relative_pct']:g}",
        "controlError": fmt(control["error_mib"]), "controlErrorPct": fmt(control["error_pct"]),
        "exceptionError": fmt(exception_row["naive_error_mib"]), "exceptionPeakError": fmt(exception_row["error_mib"]),
        "exceptionFrames": exception_row["frames"], "exceptionBudget": budget_label(exception_row["kv_budget"]),
        "naiveOffset": fmt(m["calibration_offsets_mib"]["naive"]),
        "otherNaiveErrorRange": f"{min(other_errors):,.0f}--{max(other_errors):,.0f}",
        "parityClips": len(parity["clips"]), "parityQuestions": parity["distinct_questions"],
        "parityPairs": parity["total"]["pairs"], "parityGreedy": parity["total"]["greedy"],
        "parityChoices": parity["total"]["choices"], "parityTracePairs": parity["trace_pairs"],
        "capacitySmall": cap_small, "capacityLarge": cap_large,
        "parityBudget": budget_label(parity["budget"]),
        "logitsControlClips": len(logits_controls), "captureControlClips": len(capture),
        "logitsControlSaving": f"{-median(row['comparisons']['logits16_minus_baseline16']['peak_allocated_change_mib'] for row in logits_controls):,.2f}",
        "captureControlSaving": fmt(-median(row["candidate_minus_baseline_mib"]["replay_peak_allocated_mib"]
                                            for row in capture)),
        "captureControlReservedSaving": f"{-median(row['candidate_minus_baseline_mib']['replay_peak_reserved_mib'] for row in capture):,.0f}",
        "latencyPairs": sum(len(order["pairs_ms"]) for order in latency.values()),
    })
    diagnostics = m["sweep_diagnostics"]
    large_summary = diagnostics["signed_by_scale"]["7b"]
    phase_summary = diagnostics["large_signed_by_stage"]
    cells = {row["cell"]: row for row in sweep}
    values.update({
        "sweepUnder": diagnostics["overall_signed"]["underestimates"],
        "largeUnder": large_summary["underestimates"], "largeCells": large_summary["cells"],
        "largeWorst": fmt(large_summary["min_mib"]), "largeBest": fmt(large_summary["max_mib"]),
        "prefillWorst": fmt(phase_summary["chunk_prefill"]["min_mib"]),
        "prefillBest": fmt(phase_summary["chunk_prefill"]["max_mib"]),
        "decodeWorst": fmt(phase_summary["qa_decode"]["min_mib"]),
        "decodeBest": fmt(phase_summary["qa_decode"]["max_mib"]),
        "minAbsolute": f"{diagnostics['smallest_absolute_mib']:.3f}",
        "stageGap": fmt(diagnostics["minimum_stage_gap_mib"]),
        "chunkWinners": diagnostics["stage_counts"]["chunk_prefill"],
        "visionWinners": diagnostics["stage_counts"]["vision_tower"],
        "decodeWinners": diagnostics["stage_counts"]["qa_decode"],
        "ratioMin": fmt(cells[diagnostics["ratio_min_cell"]]["reserved_to_allocated"]),
        "ratioMax": fmt(cells[diagnostics["ratio_max_cell"]]["reserved_to_allocated"]),
        "peakSpreadMax": f"{diagnostics['maximum_peak_spread_mib']:,.2f}",
        "nonbaseMeasured": fmt(diagnostics["naive_exception_measured_nonbase_mib"]),
        "calibrationShortHash": m["calibration_sha256"][:8],
        "handoffBudget": budget_label(cells[diagnostics["handoff_cell"]]["kv_budget"]),
        "handoffShortGap": fmt(diagnostics["handoff_short_decode_gap_mib"]),
        "handoffLongGap": fmt(diagnostics["handoff_long_decode_gap_mib"]),
    })
    for index, cell in enumerate(sweep, 1):
        values[f"sweepSigned{index}"] = f"{cell['signed_error_mib']:+.2f}"
        values[f"sweepRatio{index}"] = fmt(cell["reserved_to_allocated"])
    for prefix, row in (("shortFull", short_full), ("longFull", long_full), ("longNative", long_native)):
        values[f"{prefix}Allocated"] = f"{row['allocated_mib']:,.2f}"
        values[f"{prefix}Reserved"] = f"{row['reserved_mib']:,.0f}"
    focal = lock["gate1_focal"]
    policy = gate["comparisons"]["hermes784_minus_fifo784"]
    control = lock["gate0_logits"]
    values.update(
        evictionTime=f"{all_pairs['eviction_cutoff_s']:g}",
        evictionCount=f"{all_pairs['post_eviction_questions']:,}",
        evictionPct=fmt(all_pairs["post_eviction_pct"]),
        agreementCount=f"{all_pairs['correctness_agreement']:,}",
        agreementPct=fmt(all_pairs["correctness_agreement_pct"]),
        episodicVideos=episodic["videos"], gateBaseline=f"{focal['baseline_mib']:,.2f}",
        gateShare=fmt(focal["reduction_pct"]), gateSlower=focal["slower"],
        gateTotal=focal["questions"], gateRecovered=focal["recovered"],
        gatePolicyP=f"{policy['mcnemar_p']:.3f}", controlParity=control["exact_parity_clips"],
        matchedChoices=control["matched_questions"], prefillReduction=fmt(control["prefill_reduction_pct"]))
    for k, v in all_pairs["outcomes"].items():
        values[k.replace("_", "")] = f"{v:,}"
    for arm in ("hermes", "fifo"):
        values[arm+"Episodic"] = episodic["outcomes"][arm+"_only"]
    for ability, stats in lock["gate1"].items():
        key = ability.split()[0]
        comparisons = stats["comparisons"]
        values[key+"BudgetP"] = f"{comparisons['fifo784_minus_fifo4k']['mcnemar_p']:.3f}"
        values[key+"Cost"] = f"{comparisons['hermes784_minus_fifo784']['median_paired_ttft_ms']:+.2f}"
    for key, left, right in CONTROL_ROWS:
        comparison = control["comparisons"][left+"_minus_"+right]["median_across_clips"]
        values[key+"Alloc"] = fmt(comparison["peak_allocated_change_mib"]).replace(",", "{,}")
        if key == "splitBase":
            values["splitBaseProse"] = short_mib_value(comparison["peak_allocated_change_mib"]).replace(",", "{,}")
        values[key+"Res"] = whole_mib(comparison["peak_reserved_change_mib"]).replace(",", "{,}")
        values[left+"Label"] = left.capitalize()
        values[right+"Name"] = right
    for arm, stats in control["profile"].items():
        values[arm+"Seconds"] = f"{stats['seconds']:.3f}"
        values[arm+"Forwards"] = stats["forwards"]
    scans = lock["handoffs"]
    for key, row in zip(("smallLow", "smallHigh", "largeLow", "largeHigh"), scans, strict=True):
        values[key+"Cross"] = f"{row['sustained_decode']:,}"
    values["scanLimit"] = f"{scans[0]['last_budget']:,}"
    values["briefCross"] = f"{next(b for b, stage in scans[1]['transitions'] if stage == 'qa_decode'):,}"
    for prefix, summary in (("all", m["all_summary"]), ("scored", m["scored_summary"])):
        for name, key in (
            ("Median", "median_error_mib"), ("Max", "max_error_mib"), ("MaxPct", "max_error_pct"),
            ("NaiveMedian", "naive_median_error_mib"), ("NaiveMax", "naive_max_error_mib"),
        ):
            if prefix == "scored" and name == "MaxPct":
                continue
            values[prefix + name] = f"{summary[key]:,.2f}"
    b = lock["session_a"]
    h, s, lat = b["hardware"], b["summary"], b["latency"]
    times = b["last_questions"].values()
    narrow = min(b["rows"], key=lambda r: r["margin"])
    plan = lat["plan"]
    values.update(bDriver=h["driver"][0], bVisible=f'{h["total_MiB"]:,.2f}', bRetries=b["retries"],
                  bHash=lock["sources"]["session_a"]["sha256"], bWorkers=b["workers"],
                  bClips=len(b["clips"]), bCells=s["cells"], bHits=s["stages_correct"],
                  bMedian=fmt(s["median_error_mib"]), bMax=fmt(s["max_error_mib"]),
                  bNaive=fmt(s["naive_median_error_mib"]), bNaiveMax=fmt(s["naive_max_error_mib"]),
                  bMaxPct=f'{s["max_error_pct"]:.3f}', bBrackets=b["brackets"],
                  jointHits=b["combined_correct"], jointCells=b["combined_cells"],
                  jointClips=len(times), minTime=f"{min(times):,.0f}", maxTime=f"{max(times):,.0f}",
                  narrowClip=narrow["sample"], narrowKV=budget_label(narrow["budget"]),
                  narrowMargin=fmt(narrow["margin"]), flipKV=budget_label(b["rows"][-1]["budget"]),
                  flipF=b["rows"][-1]["frames"], bCI=lat["confidence"], bPairs=plan["pairs"], bQ=lat["questions"],
                  bOrders=len(plan["orders"])//2, bDraws=f'{plan["bootstrap_draws"]:,}',
                  bExact=lat["exact_pairs"], bCached=lat["cached"], bRate=round(min(lat["fps_pct"])),
                  bGain=int(lat["approx_ms"]), bKV=budget_label(plan["budget"]), bF=plan["frames"])
    for name, record in zip(("first", "second"), b["rows"][-2:]):
        values[name+"Clip"] = record["sample"]
        values[name+"Peak"] = f'{record["allocated"]:,.2f}'
        values[name+"Margin"] = fmt(record["margin"])
    return ("% Generated from paper/numbers_lock.json.\n"
            r"\newcommand{\StudyValue}[1]{\csname study@#1\endcsname}" "\n"
            + "".join(rf"\expandafter\def\csname study@{key}\endcsname{{{value}}}" "\n"
                      for key, value in values.items()))


def audit_table_layout(path, study_values):
    content = path.read_text(encoding="utf-8")
    if not (content.index(r"\caption{") < content.index(r"\toprule")
            and content.rindex(r"\bottomrule") < content.rindex(r"\footnotesize")):
        raise ValueError(f"Caption or note order differs in {path.name}")
    if re.search(r"\\(?:hline|vline|cellcolor|rowcolor|columncolor)\b", content):
        raise ValueError(f"Unexpected grid rule or shading in {path.name}")
    panels = re.findall(r"\\begin\{tabular\*\}\{\\linewidth\}\{@\{\\extracolsep\{\\fill\}\}(.+?)@\{\}\}(.*?)\\end\{tabular\*\}", content, re.S)
    if len(panels) != content.count(r"\toprule"):
        raise ValueError(f"Unrecognized table layout in {path.name}")
    for spec, body in panels:
        if "|" in spec:
            raise ValueError(f"Unexpected vertical rule in {path.name}")
        numeric_rows = [line.removesuffix(r"\\").strip().split(" & ")
                        for line in body.split(r"\midrule", 1)[1].splitlines()
                        if line.endswith(r"\\")]
        for position, field in enumerate(spec.split()):
            if field == "Z":
                values = [re.sub(r"\\StudyValue\{([^}]+)\}",
                                 lambda match: study_values[match[1]], row[position].strip().strip("$"))
                          for row in numeric_rows]
                if (not all(re.fullmatch(r"[+-]?\d{1,3}(?:,\d{3})*\.\d+", value.replace("{,}", ",")) for value in values)
                        or len({len(value.split(".")[1]) for value in values}) != 1):
                    raise ValueError(f"Mixed decimal precision in {path.name}")


def audit_figure_labels(fig, name):
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    labels = []
    for ax in fig.axes:
        labels.extend([*ax.texts, ax.title, ax._left_title, ax._right_title])
        if ax.axison:
            for axis in (ax.xaxis, ax.yaxis):
                low, high = sorted(axis.get_view_interval())
                labels.append(axis.label)
                labels.extend(tick.label1 for tick in axis.get_major_ticks()
                              if low <= tick.get_loc() <= high)
        if ax.get_legend():
            labels.extend(ax.get_legend().get_texts())
    boxes = [(label.get_text(), Text.get_window_extent(label, renderer)) for label in labels
             if label.get_visible() and label.get_text().strip()]
    for (left, a), (right, b) in combinations(boxes, 2):
        width = min(a.x1, b.x1) - max(a.x0, b.x0)
        height = min(a.y1, b.y1) - max(a.y0, b.y0)
        if min(width, height) > 1:
            raise ValueError(f"{name}: overlapping labels {left!r} and {right!r}")


def build(root, lock):
    figures = root / "figures"
    submission = root / "submission_figures"
    tables = root / "tables"
    for folder in (figures, submission, tables):
        folder.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "mathtext.fontset": "dejavusans", "axes.unicode_minus": True,
        "font.size": 8.4, "axes.spines.top": False,
        "axes.spines.right": False, "axes.axisbelow": True, "axes.linewidth": .65, "pdf.fonttype": 42,
        "xtick.major.width": .6, "ytick.major.width": .6, "legend.frameon": False,
        "savefig.facecolor": "white",
    })
    paths = []
    for number, (stem, chart) in enumerate(zip(FIGURES, (pipeline, preflight, anchor, validation, schedule_figure), strict=True), 1):
        merged = lock["merged"]
        fig = validation(merged, lock["gate_limits"]["absolute_mib"]) if chart is validation else chart(lock["session_a"] if chart is schedule_figure else merged)
        if chart in (preflight, anchor):
            fig.axes[0].yaxis.set_major_formatter(FuncFormatter(short_mib))
        if chart == validation:
            fig.axes[0].xaxis.set_major_formatter(FuncFormatter(short_mib))
            fig.axes[0].yaxis.set_major_formatter(FuncFormatter(short_mib))
        audit_figure_labels(fig, stem)
        for extension in ("pdf", "png"):
            path = figures / f"{stem}.{extension}"
            info = {"CreationDate": None, "ModDate": None} if extension == "pdf" else {}
            fig.savefig(path, dpi=DPI, metadata=info)
            paths.append(path.relative_to(root))
        exported = submission / f"Figure_{number}.pdf"
        copyfile(figures / f"{stem}.pdf", exported)
        paths.append(exported.relative_to(root))
        plt.close(fig)
    study_text = study_values_tex(lock)
    study_values = dict(re.findall(r"study@(\w+)\\endcsname\{(.+)\}", study_text))
    for name, render in zip(TABLES, (streamingbench, calibration, sweep, capacity, latency, schedules, stack_latency), strict=True):
        render(tables, lock)
        relative = Path("tables") / f"{name}.tex"
        audit_table_layout(root / relative, study_values)
        paths.append(relative)
    (root / "abstract.tex").write_text(abstract_tex(lock["abstract"]), encoding="utf-8", newline="\n")
    (root / "study_values.tex").write_text(study_text, encoding="utf-8", newline="\n")
    return [*paths, Path("abstract.tex"), Path("study_values.tex")]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Rebuild in a temporary directory and compare")
    args = parser.parse_args()
    lock = json.loads((PAPER / "numbers_lock.json").read_bytes())
    if args.check:
        with TemporaryDirectory() as temp:
            root = Path(temp)
            for path in build(root, lock):
                read = (lambda file: file.read_text(encoding="utf-8")) if path.suffix == ".tex" else Path.read_bytes
                if read(root / path) != read(PAPER / path):
                    raise SystemExit(f"Stale generated asset: {path}")
            print("Verified five PDF/PNG pairs, five submission PDFs, seven generated tables and both TeX includes")
    else:
        build(PAPER, lock)


if __name__ == "__main__":
    main()
