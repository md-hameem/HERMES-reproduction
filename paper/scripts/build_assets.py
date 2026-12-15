"""Build the manuscript figures, tables and abstract from the verified numbers lock."""

import argparse
import hashlib
import os
import shutil
import subprocess
import sys
from zipfile import ZipFile
import numpy as np
import pymupdf
from matplotlib.legend_handler import HandlerTuple
from matplotlib.patches import Rectangle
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
from matplotlib.ticker import MaxNLocator, StrMethodFormatter

PAPER = Path(__file__).resolve().parents[1]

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



def budget_label(budget):
    return f"{budget // 1000}K" if budget % 1000 == 0 else str(budget)


def scale(model):
    return model.upper()


def configuration(row):
    return f"{scale(row['model'])} / {row['frames']} / {budget_label(row['kv_budget'])}"


INK = "#1E293B"
MUTED = "#475569"
SLATE = "#64748B"
GRID = "#E2E8F0"
TEAL = "#007972"
WIDTH = 190 * 72 / 25.4
CP, QD, VT = "chunk_prefill", "qa_decode", "vision_tower"
CODES = {CP: "CP", QD: "QD", VT: "VT"}
DASH = dict(color="#586779", lw=1, ls=(0, (4, 3)), zorder=1.7)


def canvas(height):
    return plt.figure(figsize=(WIDTH / 72, height / 72))


def axes(fig, x, y, w, h):
    height = fig.get_figheight() * 72
    ax = fig.add_axes([x / WIDTH, 1 - (y + h) / height, w / WIDTH, h / height])
    ax.set_axisbelow(True)
    ax.spines[["bottom", "left"]].set(color=SLATE, lw=0.7)
    ax.tick_params(length=2.6, width=0.65, pad=3, colors=INK, labelsize=8.1)
    return ax


def note(fig, x, y, v, sz=8.5, b=False, co=INK, ha="left"):
    fig.text(
        x / WIDTH,
        1 - y / (fig.get_figheight() * 72),
        v,
        va="center",
        ha=ha,
        size=sz,
        weight="bold" if b else "normal",
        color=co,
    )


def rule(fig, x, y, w, col=GRID, lw=0.7):
    h = fig.get_figheight() * 72
    fig.add_artist(
        Line2D(
            [x / WIDTH, (x + w) / WIDTH],
            [1 - y / h] * 2,
            transform=fig.transFigure,
            color=col,
            lw=lw,
            zorder=1,
        )
    )


def bar_canvas(width, height, bottom, top, left, right):
    fig, ax = plt.subplots(figsize=(width, height))
    fig.subplots_adjust(left=left, right=right, bottom=bottom, top=top)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color=GRID, lw=0.65, zorder=0)
    ax.spines[["left", "bottom"]].set(color=SLATE, lw=0.7)
    ax.tick_params(length=0, pad=5, colors=INK)
    ax.yaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
    return fig, ax


def card(ax, x, y, w, h, radius):
    ax.add_patch(
        FancyBboxPatch(
            (x, y),
            w,
            h,
            boxstyle=f"round,pad=0.007,rounding_size={radius}",
            transform=ax.transAxes,
            facecolor="#F6F9FC",
            edgecolor="#B9CBD9",
            lw=0.7,
            zorder=4,
        )
    )

    def at(x, y, text, **kwargs):
        ax.text(x, y, text, transform=ax.transAxes, va="center", zorder=6, **kwargs)

    return at


def preflight(lock):
    probe = lock["merged"]["probe"]
    budgets = sorted(map(int, probe["historical_peak_allocated_mib"]))
    slots = sorted(set(x["slots"] for x in probe["stages"]))
    if any(
        s - b != lock["intervention_evidence"]["prefix_slots"] for s, b in zip(slots, budgets, strict=True)
    ):
        raise ValueError("Unexpected probe prefix")
    stages = ["visual_prefill", "hermes_scoring", "hermes_pruning"]
    rows = [
        [next(r for r in probe["stages"] if r["stage"] == st and r["slots"] == slot) for st in stages]
        for slot in slots
    ]
    peaks = np.array([[r["peak_allocated_MiB"] for r in rr] for rr in rows])
    a, b = [rr[1]["retained_score_tensor_payload_mib"] for rr in rows]
    delta = peaks[1] - peaks[0]
    kv = probe["historical_saturated_kv_delta_mib"]
    fig, ax = bar_canvas(6, 3.56, 0.115, 0.871, 0.134, 0.986)
    ax.tick_params(pad=6)
    ax.set_ylabel("Peak allocated memory (MiB)", color=INK, labelpad=6, fontsize=9.5)
    ax.set_xticks(
        range(len(stages)),
        [x.replace("_", " ").capitalize().replace("Hermes", "HERMES") for x in stages],
        fontsize=9.5,
    )
    ax.set_xlim(-0.5, 2.5)
    ax.set_ylim(0, peaks.max() * 1.22)
    ax.yaxis.set_major_locator(MaxNLocator(nbins=8, steps=[1, 2, 5, 10]))
    off = 0.193
    bw = 0.318
    for j, (dx, col) in enumerate(zip([-off, off], [BLUE, ORANGE])):
        bars = ax.bar(np.arange(len(stages)) + dx, peaks[j], bw, color=col, ec=INK, lw=0.7, zorder=2)
        ax.bar(1 + dx, [a, b][j], bw, facecolor="none", edgecolor=INK, lw=0.7, hatch="////", zorder=3)
        ax.bar_label(bars, labels=[f"{v:,.2f}" for v in peaks[j]], color=INK, fontsize=9, padding=3)
    for k, dy in enumerate(delta):
        ax.annotate(
            f"{dy:+,.1f} MiB",
            (k, max(peaks[:, k])),
            xytext=(0, 22),
            textcoords="offset points",
            ha="center",
            va="center",
            color="#425569",
            fontsize=8.8,
            weight="bold",
            bbox=dict(boxstyle="round,pad=.29,rounding_size=.6", fc="#EFF3F7", ec="#CBD5E1", lw=0.55),
        )
    handles = [
        Patch(fc=col, ec=INK, lw=0.7, label=budget_label(v) + " budget")
        for col, v in zip([BLUE, ORANGE], budgets)
    ]
    handles.append(Patch(facecolor="white", ec=INK, lw=0.7, hatch="////", label="Retained scorer payload"))
    fig.legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.987),
        ncol=3,
        frameon=False,
        handlelength=1.7,
        handleheight=1,
        columnspacing=2,
        handletextpad=0.6,
        labelcolor=INK,
        fontsize=9.3,
    )
    at = card(ax, 0.025, 0.70, 0.368, 0.20, 0.014)
    for y, label, v in [(0.845, "KV payload Δ", kv), (0.754, "Scoring peak Δ", delta[1])]:
        at(0.042, y, label, fontsize=8.7, color="#425569")
        at(0.378, y, f"{v:+,.1f} MiB", ha="right", fontsize=8.7, weight="bold", color=INK)
    ax.annotate(
        f"Retained scorer at {budget_label(budgets[-1])}\n{b:,.1f} MiB ({b-a:+,.1f} MiB)",
        xy=(1 + off - bw * 0.44, b * 0.955),
        xytext=(0.224, 0.592),
        textcoords="axes fraction",
        ha="center",
        va="center",
        fontsize=8.8,
        color=INK,
        linespacing=1.35,
        bbox=dict(fc="white", ec="none", pad=1.7),
        arrowprops=dict(arrowstyle="-|>", color=INK, linewidth=0.85, shrinkA=3, shrinkB=0),
        zorder=5,
    )
    return fig


def anchor(lock):
    rows = lock["merged"]["anchors"]
    a, b = rows[0], rows[-1]
    labels = [ARMS[r["arm"]] for r in rows]
    counts = [len(r["rope_rows"]) for r in rows]
    fig, ax = bar_canvas(7.46, 3.4, 0.17, 0.86, 0.105, 0.985)
    ax.set_ylabel("Peak GPU memory (MiB)", fontsize=9.5, labelpad=6)
    ax.set_ylim(0, 7200)
    ax.set_yticks(np.arange(0, 7000, 1000))
    x = np.arange(len(rows))
    ax.set_xlim(-0.5, x[-1] + 0.5)
    ax.set_xticks([])
    at = card(ax, 0.625, 0.565, 0.346, 0.326, 0.024)
    for j, (key, label, fc, prec) in enumerate(
        [("allocated_mib", "Allocated", BLUE, 2), ("reserved_mib", "Reserved", "#DCE3EA", 0)]
    ):
        vals = [r[key] for r in rows]
        bars = ax.bar(
            x + (0.205 if j else -0.205), vals, width=0.34, ec=INK, fc=fc, lw=0.7, zorder=2, label=label
        )
        ax.bar_label(
            bars,
            labels=[f"{v:,.{prec}f}" for v in vals],
            fontsize=9.1,
            padding=3,
            color=INK,
            bbox=dict(fc="white", ec="none", pad=0.35),
        )
        delta = b[key] - a[key]
        pct = delta / a[key] * 100 if j else -b["allocated_reduction_pct"]
        display = f"{pct:.1f}% ({delta:,.{1-j}f} MiB)".replace("-", "−")
        at(0.646, 0.726 - j * 0.098, label + ":", color=MUTED, size=9)
        at(0.951, 0.726 - j * 0.098, display, ha="right", weight="bold", size=9)
    for k, (name, count) in enumerate(zip(labels, counts)):
        ax.text(
            k,
            -0.084,
            name,
            transform=ax.get_xaxis_transform(),
            ha="center",
            va="center",
            size=9,
            weight="bold" if name == labels[-1] else "normal",
        )
        ax.text(
            k,
            -0.168,
            f"{count} RoPE pair" + ("s" if count != 1 else ""),
            transform=ax.get_xaxis_transform(),
            ha="center",
            va="center",
            color=TEAL if count == 1 else MUTED,
            weight="bold" if count == 1 else "normal",
            size=8.7,
        )
    ax.axvline(0.5, ls=(0, (4, 3)), lw=0.95, color="#8597AB", zorder=1)
    for u, v, stage in [(0, 1 / len(rows), a["stage"]), (1 / len(rows), 1, b["stage"])]:
        at(
            (u + v) / 2,
            0.96,
            STAGES[stage] + " peak",
            ha="center",
            weight="bold",
            size=9.1,
            color=MUTED,
            bbox=dict(fc="white", ec="none", pad=1.8),
        )
    ax.plot([0.23, 0.97], [0.96, 0.96], transform=ax.transAxes, lw=0.75, color="#ADBBC9", zorder=3)
    at(0.646, 0.828, labels[-1] + " vs. " + labels[0], color="#005783", size=10.5, weight="bold")
    fig.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, 0.988),
        ncol=2,
        frameon=False,
        handlelength=1.7,
        handleheight=1,
        columnspacing=2,
        handletextpad=0.6,
        labelcolor=INK,
        fontsize=9.5,
    )
    return fig


def short_mib_value(value):
    return f"{value:,.2f}"


def verified_input(record):
    path = PAPER.parent / record["path"]
    if hashlib.sha256(path.read_bytes()).hexdigest() != record["sha256"]:
        raise ValueError(f"Unverified figure input {path}")
    return path


def forecasts(lock):
    # Read only the archived inputs. No estimation or recalibration.
    sys.path.insert(0, str(PAPER.parent / "scripts"))
    try:
        import streaming_memory_model as model
    finally:
        sys.path.pop(0)

    with ZipFile(verified_input(lock["sources"]["parent"])) as z:
        raw = z.read("run/calibration.json")
    offsets = json.loads(raw)["offsets_MiB"]
    if (
        hashlib.sha256(raw).hexdigest() != lock["merged"]["calibration_sha256"]
        or offsets != lock["merged"]["calibration_offsets_mib"]
    ):
        raise ValueError("Frozen calibration mismatch")
    specs = json.loads(verified_input(lock["sources"]["prepared"]).read_bytes())["models"]

    def predict(row, budget):
        sample, name = row["sample"], row["model"]
        spec = specs[name][str(sample)]
        return model.prediction(
            model.Cell(sample, name, row["frames"], int(budget), "all"),
            spec["schedule"],
            spec["prefix"],
            offsets,
        )["stages_MiB"]

    return predict


def handoff(lock, derived):
    predict = forecasts(lock)
    h = next(
        r
        for r in lock["handoffs"]
        if r["model"] == lock["merged"]["sweep"][-1]["model"]
        and r["frames"] == lock["merged"]["sweep"][-1]["frames"]
    )
    rows = [
        r
        for r in lock["merged"]["sweep"]
        if r["model"] == h["model"] and r["frames"] == h["frames"] and r["arm"] == "all"
    ]
    cross = h["sustained_decode"]
    budgets = [r["kv_budget"] for r in rows]
    grid = sorted(set(range(min(budgets), max(budgets) + 1, 40)) | {cross, *budgets})
    curves = [predict(h, i) for i in grid]
    for r in rows:
        assert curves[grid.index(r["kv_budget"])] == r["stages_MiB"]
    session = lock["session_a"]
    pair = session["rows"][session["brackets"] * 2 :]
    fixed = pair[0]["budget"]
    fig = canvas(260.64)
    a, b = [axes(fig, x, 39, 216, 153) for x in (48, 314)]
    for ax, title, sub in [
        (
            a,
            "(a)  Scale-regime stage handoff",
            f"{scale(h['model'])}   ·   F = {h['frames']}   ·   Clip {h['sample']}   ·   Full stack",
        ),
        (
            b,
            "(b)  Schedule-dependent flip",
            f"{scale(pair[0]['model'])}   ·   F = {pair[0]['frames']}   ·   Full stack   ·   B* = sustained flip",
        ),
    ]:
        ax.text(0, 1.137, title, transform=ax.transAxes, va="bottom", weight="bold", size=10.2)
        ax.text(0, 1.047, sub, transform=ax.transAxes, va="bottom", color=MUTED, size=8.8)
        ax.grid(axis="y", color=GRID, lw=0.6)
        ax.set_xlabel("Visual KV budget $B$ (thousands of slots)", labelpad=5)
    a.set(
        xlim=(0, 52),
        ylim=(15000, 25500),
        xticks=range(0, 51, 10),
        yticks=range(16000, 25500, 2000),
        ylabel="Peak allocated memory (MiB)",
    )
    a.yaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
    cool, warm = "#EFF7FD", "#FFFAED"
    a.axvspan(0, cross / 1000, color=cool, zorder=0)
    a.axvspan(cross / 1000, 52, color=warm, zorder=0)
    a.axvspan(8.478, 9.330, color=SLATE, alpha=0.14, lw=0, zorder=1)
    a.axvline(cross / 1000, **DASH)
    a.text(10, 24500, f"Model crossover B* = {cross:,}", size=8.6, weight="bold")
    a.text(cross / 2000, 21700, "CP-dominant", rotation=90, ha="center", va="center", color=MUTED)
    a.text(12, 22150, "QD-dominant", color=MUTED)
    lines = []
    for stage in (CP, QD, VT):
        lines.extend(
            a.plot(
                np.array(grid) / 1000,
                [x[stage] for x in curves],
                color=STAGE_COLORS[stage],
                lw=1.4 if stage == VT else 1.8,
                ls="--" if stage == VT else "-",
            )
        )

    def observed(ax, x, y, color, marker="o"):
        return ax.plot(x, y, marker, mfc="white", mec=color, mew=1.6, ms=6, zorder=4)[0]

    markers = {}
    for r in rows:
        stage = r["observed_stage"]
        markers[stage] = observed(
            a, r["kv_budget"] / 1000, r["allocated_mib"], STAGE_COLORS[stage], "^" if stage == CP else "o"
        )
    leg = dict(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.26),
        frameon=False,
        fontsize=8.3,
        handletextpad=0.55,
        columnspacing=1.1,
        labelspacing=0.55,
        borderaxespad=0,
        handler_map={tuple: HandlerTuple(ndivide=None)},
    )
    a.legend(
        [*lines, tuple(markers.values())],
        [STAGES[s] + " (" + CODES[s] + ")" for s in (CP, QD, VT)] + ["Measured peak (Table 6)"],
        ncol=2,
        handlelength=2,
        **leg,
    )
    b.set(xlim=(10, 21), ylim=(-61, 61), xticks=range(10, 21, 2), yticks=range(-60, 61, 20))
    b.set_ylabel(r"Stage margin $M_{\mathrm{QD}} - M_{\mathrm{CP}}$ (MiB)", fontsize=11.6)
    b.axhspan(0, 61, color=warm, zorder=0)
    b.axhspan(-61, 0, color=cool, zorder=0)
    b.axhspan(-8.27, 8.27, color=SLATE, alpha=0.11, lw=0, zorder=1)
    b.axhline(0, **DASH)
    # Leave the callout box clear of the fixed-budget reference stroke.
    for low, high in ((0.11, 0.21), (0.32, 0.89)):
        b.axvline(fixed / 1000, ymin=low, ymax=high, **DASH)
    b.text(fixed / 1000 + 0.30, -46.5, f"Fixed config B = {budget_label(fixed)}", color=MUTED, size=8.3)
    for y, s in [(53, QD), (-56, CP)]:
        b.text(20.8, y, f"{STAGES[s]} ({CODES[s]}) dominates", size=8.3, ha="right", color=MUTED)
    lines = []
    points = []
    x = np.arange(10000, 21001)
    for i, (r, col) in enumerate(zip(pair, ["#D55E00", "#6D28D9"], strict=True)):
        stages = [predict(r, k) for k in x]
        assert r["budget"] == fixed and stages[fixed - x[0]] == r["stages_MiB"]
        y = np.array([m[QD] - m[CP] for m in stages])
        first = x[y > 0][0]
        sustained = x[y <= 0][-1] + 1
        print(r["sample"], len(x), first, y[first - x[0] - 1 : first - x[0] + 2], sustained)
        if i:
            derived.update(flipClip=str(r["sample"]), flipFirst=f"{first:,}", flipStable=f"{sustained:,}")
        # Partition by the saturated full chunk. A different chunk can set
        # the stage maximum, so retain the original schedule-wide y in both paths.
        geometry = lock["intervention_evidence"]
        k = x + geometry["prefix_slots"] + r["frames"] * geometry["visual_tokens_per_frame"]
        aligned = (k + 1) % 8 == 0
        regular = ~aligned
        if i and not (aligned[first - x[0]] and y[first - x[0] + 1] < 0):
            raise ValueError("Expected an isolated aligned win on the second schedule")
        # Only the polygon needs a common abscissa. Trace the straight edges
        # between adjacent vertices of each polyline over their shared domain.
        domain = x[(x >= x[aligned][0]) & (x <= x[aligned][-1])]
        b.fill_between(
            domain / 1000,
            np.interp(domain, x[regular], y[regular]),
            np.interp(domain, x[aligned], y[aligned]),
            color=col, alpha=0.12, lw=0, zorder=2,
        )
        b.plot(x[aligned] / 1000, y[aligned], color=col, lw=0.9, alpha=0.75,
               ls=(0, (3, 2)), zorder=3, gid=f"aligned-{r['sample']}")
        lines.extend(b.plot(x[regular] / 1000, y[regular], color=col, lw=1.8,
                            zorder=4, gid=f"unaligned-{r['sample']}"))
        b.plot(sustained / 1000, 0, "o", ms=4, color=col, zorder=5)
        b.annotate(
            f"B* = {sustained:,}",
            (sustained / 1000, 0),
            zorder=6,
            xytext=(0, -15 if i else 11),
            textcoords="offset points",
            ha="center",
            color=col,
            weight="bold",
            size=8.3,
            bbox=dict(fc="white", ec="none", pad=1),
        )
        win = r["observed_stage"]
        v = r["margin"] * (1 if win == QD else -1)
        points.append(observed(b, fixed / 1000, v, col))
        b.annotate(
            f"Clip {r['sample']}: {v:+.2f} MiB ({CODES[win]})".replace("-", "−"),
            (fixed / 1000, v),
            xytext=(20.79, -30) if i else (10.27, 34),
            ha="right" if i else "left",
            size=8.4,
            weight="bold",
            color=INK,
            bbox=dict(boxstyle="round,pad=.25", fc="white", ec=col, lw=0.7),
            arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.7, shrinkB=4),
            zorder=5,
        )
    branch_key = (Patch(fc=SLATE, alpha=0.12), Line2D([], [], color=SLATE, lw=0.9, ls=(0, (3, 2))))
    band_key = Patch(fc=SLATE, alpha=0.14)
    fig.legend([branch_key, band_key], ["8-aligned mask envelope", "±8.27 / ±26.56 MiB band"], loc="center",
               bbox_to_anchor=((314 + 108) / WIDTH, 0.034), ncol=2, frameon=False, fontsize=8.1,
               handler_map={tuple: HandlerTuple(ndivide=1)}, handlelength=1.8, handletextpad=0.5, columnspacing=0.9)
    b.legend(
        [*lines, tuple(points)],
        [f"Clip {r['sample']}" for r in pair] + ["Measured (Table 10b)"],
        ncol=3,
        handlelength=1.5,
        **leg,
    )
    return fig


def validation(lock):
    rows = lock["merged"]["sweep"]
    limit = lock["gate_limits"]["absolute_mib"]
    small, large = rows[0]["model"], rows[-1]["model"]
    fig = canvas(424)
    a = axes(fig, 52, 36, 180, 132)
    d = axes(fig, 52, 238, 180, 126)
    z = axes(fig, 330, 49, 195, 296)
    note(fig, 12, 14, "(a) Predicted vs. measured", 10.5, True)
    note(fig, 251, 14, "(b) Error vs. naive baseline", 10.5, True)
    note(fig, 52, 220, scale(small) + " detail (MiB)", 9.5, True)

    def mark(ax, r, x, y):
        c = STAGE_COLORS[r["observed_stage"]]
        little = r["model"] == small
        ax.plot(
            x,
            y,
            "o" if little else "^",
            ms=5.4 if little else 6.4,
            mfc="white" if little or not r["scored"] else c,
            mec=c,
            mew=1.35,
            zorder=4,
        )

    def point(ax, r):
        mark(ax, r, r["allocated_mib"], r["predicted_peak_MiB"])

    for ax, lo, hi, step in [(a, 0, 26500, 5000), (d, 1600, 5200, 1000)]:
        ticks = range(ceil(lo / step) * step, hi + 1, step)
        ax.set(
            xlim=(lo, hi),
            ylim=(lo, hi),
            xticks=ticks,
            yticks=ticks,
            xlabel="Measured allocated peak (MiB)",
            ylabel="Predicted allocated peak (MiB)",
        )
        for axis in (ax.xaxis, ax.yaxis):
            axis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
        ax.grid(color=GRID, lw=0.6)
        ax.plot([lo, hi], [lo, hi], **DASH)
        for r in rows:
            if ax == a or r["model"] == small:
                point(ax, r)
    a.legend(
        handles=[Patch(fc=STAGE_COLORS[s], label=f"{STAGES[s]} ({CODES[s]})") for s in (CP, VT, QD)],
        loc="upper left",
        fontsize=8.1,
        handlelength=1.15,
        framealpha=1,
        edgecolor="none",
    )
    pair = [
        r
        for r in rows
        if r["model"] == small
        and r["arm"] == "all"
        and r["frames"] == rows[-1]["frames"]
        and r["observed_stage"] == VT
    ]
    assert len(pair) == 2
    inset = d.inset_axes([0.04, 0.555, 0.436, 0.404])
    inset.set(facecolor="#F7FAFC", xticks=[], yticks=[], xlim=(2038, 2134), ylim=(2015, 2170))
    inset.spines[:].set(visible=True, lw=0.7, color=SLATE)
    inset.plot([2038, 2134], [2038, 2134], **DASH)
    inset.text(
        0.05,
        0.87,
        f"F = {pair[0]['frames']} · Full stack",
        transform=inset.transAxes,
        va="center",
        size=8.2,
        weight="bold",
        bbox=dict(fc="#F7FAFC", ec="none", pad=0.5),
    )
    for r in pair:
        point(inset, r)
        inset.annotate(
            budget_label(r["kv_budget"]),
            (r["allocated_mib"], r["predicted_peak_MiB"]),
            xytext=(6, -3),
            textcoords="offset points",
            size=8.1,
        )
    d.add_patch(Rectangle((1970, 1900), 230, 315, fill=False, ec=SLATE, lw=0.7))
    d.plot([2085, 2085], [2215, 3610], color=SLATE, ls=":", lw=0.8)

    def code(r):
        return (
            configuration(r) + " / " + ("N" if r["arm"] == "native" else "S") + ("" if r["scored"] else "*")
        )

    z.set_xscale("log")
    z.set(xlim=(0.001, 15000), ylim=(len(rows) - 0.25, -0.75), xlabel="Absolute allocated-peak error (MiB)")
    z.set_xticks(10.0 ** np.arange(-3, 5), ["0.001", "0.01", "0.1", "1", "10", "100", "1,000", "10,000"])
    z.set_yticks(range(len(rows)), [code(r) for r in rows])
    z.tick_params(axis="y", length=0, pad=6)
    z.grid(axis="x", color=GRID, lw=0.6)
    z.axhline(sum(r["model"] == small for r in rows) - 0.5, color="#B6C5D6", lw=0.8)
    z.axvline(limit, **DASH)
    z.annotate(
        f"Pre-replay limit: {limit:g} MiB",
        (limit, 1),
        xycoords=("data", "axes fraction"),
        xytext=(0, 9),
        textcoords="offset points",
        ha="center",
        weight="bold",
        size=8.25,
        color=MUTED,
    )
    note(fig, 323, 35, "Model / F / KV / Arm", 8.1, True, MUTED, "right")
    for j, r in enumerate(rows):
        v, w = r["error_mib"], r["naive_error_mib"]
        z.plot([v, w], [j, j], color="#A9B9C9", lw=1.2)
        mark(z, r, v, j)
        z.plot(w, j, "x", ms=6, mew=1.5, color=SLATE)
    (rev,) = [r for r in rows if r["error_mib"] > r["naive_error_mib"]]
    note(
        fig,
        422,
        388,
        f"{code(rev)}: naive {rev['naive_error_mib']:.2f} vs. model {rev['error_mib']:.2f} MiB",
        8.3,
        False,
        MUTED,
        "center",
    )
    rule(fig, 10, 400, 518)
    fig.legend(
        handles=[
            Line2D(
                [], [], marker=m, color=SLATE if m == "x" else INK, mfc=fc, ls="", ms=6, mew=1.25, label=label
            )
            for m, fc, label in [
                ("o", "white", scale(small)),
                ("^", INK, scale(large)),
                ("^", "white", scale(large) + " capacity control (N*)"),
                ("x", INK, "Naive baseline"),
            ]
        ],
        ncol=4,
        loc="center",
        bbox_to_anchor=(0.34, 0.03),
        fontsize=8.45,
        columnspacing=1.6,
        handlelength=1,
        handletextpad=0.45,
        frameon=False,
    )
    note(fig, 435, 411, "N = Native       S = Full stack", 8.45, False, INK, "center")
    return fig


def schedule_figure(lock):
    session = lock["session_a"]
    rows = session["rows"]
    fig = canvas(312)
    note(fig, 9, 13, "(a) Peak error by schedule", 10.5, True)
    note(fig, 312, 13, "(b) Streaming TTFT", 10.5, True)
    cols = [9, 34, 65, 82, 116]
    for x, s in zip(cols, ["Clip", "Scale", "F", "KV (K)", "Peak (MiB)"]):
        note(fig, x, 33, s, 8.25, True)
    a, b = axes(fig, 165, 44, 132, 205), axes(fig, 377, 44, 150, 205)
    for ax, lo, hi, ticks, label in [
        (a, -70, 15, [-60, -30, 0], "Predicted − measured (MiB)"),
        (b, -500, 50, range(-500, 1, 100), "Stack − native (ms)"),
    ]:
        ax.set(xlim=(lo, hi), xticks=ticks, ylim=(249, 44), yticks=[], xlabel=label)
        ax.spines["left"].set_visible(False)
        ax.patch.set_visible(False)
        ax.grid(axis="x", color=GRID, lw=0.65)
        ax.axvline(0, **DASH)

    def band(x, y, w, col):
        fig.add_artist(
            Rectangle(
                (x / WIDTH, 1 - 249 / 312),
                w / WIDTH,
                (249 - y) / 312,
                transform=fig.transFigure,
                fc=col,
                zorder=-2,
            )
        )
        rule(fig, x, y, w, "#B6C5D6")
        rule(fig, x, 44, w)

    pitch = 205 / len(rows)
    split = 44 + session["brackets"] * 2 * pitch
    band(6, split, 291, "#EEF5FC")
    band(309, 146.5, 218, "#EBF8F5")
    shapes = {VT: "s", QD: "o", CP: "^"}
    for j, r in enumerate(rows):
        y = 44 + (j + 0.5) * pitch
        for x, s in zip(
            cols,
            [r["sample"], scale(r["model"]), r["frames"], f"{r['budget']/1000:g}", f"{r['allocated']:,.2f}"],
        ):
            note(fig, x, y, s, 8.35)
        stage = r["observed_stage"]
        v = r["signed_error_mib"]
        a.plot([0, v], [y, y], color=STAGE_COLORS[stage], lw=1.25)
        a.plot(v, y, shapes[stage], ms=6, color=STAGE_COLORS[stage], zorder=4)
    note(fig, 170, split + pitch * 0.65, "Fixed config", 8.2, True, MUTED)
    note(
        fig,
        170,
        split + pitch * 1.38,
        f"{scale(r['model'])} · F = {r['frames']} · {budget_label(r['budget'])}",
        8.2,
        False,
        MUTED,
    )
    orders = session["latency"]["orders"]
    models = sorted({r["model"] for r in rows})
    for i, model in enumerate(models):
        meds = []
        for j, arm in enumerate(["native", "all"]):
            v, lo, hi = orders[f"{model}/{arm}-first/visual"]["stream_ttft_ms"]["delta_ci"]
            y = 44 + 205 * [0.16, 0.39, 0.627, 0.824][2 * i + j]
            note(fig, 312, y, scale(model) + " · " + ("S" if j else "N") + " first", 8.4)
            b.errorbar(
                v,
                y,
                xerr=[[v - lo], [hi - v]],
                fmt="s" if j else "o",
                color=INK if j else BLUE,
                capsize=4,
                lw=1.6,
                mew=1.6,
                ms=5.2,
                zorder=4,
            )
            b.text(
                -227 if i else -188,
                y - 14,
                f"{v:.2f} [{lo:.2f}, {hi:.2f}]".replace("-", "−"),
                ha="center",
                size=8.45,
                bbox=dict(fc="#EBF8F5" if i else "white", ec="none", pad=1),
            )
            if hi < 0:
                meds.append(f"{v:.0f}".replace("-", "−"))
        if len(meds) == 2 and i:
            b.text(
                -260,
                238,
                "Both orders < 0 (" + " / ".join(meds) + " ms)",
                ha="center",
                size=8.4,
                color=TEAL,
                weight="bold",
            )
    fig.legend(
        handles=[
            Line2D([], [], ls="", marker=m, ms=6, color=STAGE_COLORS[s], label=f"{STAGES[s]} ({CODES[s]})")
            for s, m in shapes.items()
        ],
        loc="center",
        bbox_to_anchor=(152 / WIDTH, 1 - 296 / 312),
        ncol=3,
        frameon=False,
        handlelength=1,
        handletextpad=0.45,
        columnspacing=1.3,
        fontsize=8.3,
    )
    note(fig, 418, 296, "N = Native       S = Full stack", 8.4, False, MUTED, "center")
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
    if name in (TABLES[2], TABLES[5]):
        content = content.replace("{3pt}", "{2pt}").replace(r"\footnotesize\renewcommand", r"\scriptsize\renewcommand")
    elif name == TABLES[6]:
        content = content.replace("{3pt}", "{2pt}")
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
                      rf"\StudyValue{{{label.split()[0]}BudgetP}}"])
                 for label, b in gate.items()]
    budgets = sorted({r["kv_budget"] for r in lock["merged"]["sweep"]})
    baseline = budget_label(budgets[1])
    small = budget_label(budgets[0])
    table(folder, TABLES[0], "Matched-budget StreamingBench accuracy (upper panel) and a separate small-cache diagnostic (lower panel).",
          grid("l r S S S c S", ["Subset", "Questions", r"HERMES (\%)", r"FIFO (\%)", r"$\Delta$ pp",
               r"95\% CI (pp)", "$p$"], rows),
          grid("l r r r r S", ["Diagnostic", "Questions", f"FIFO {baseline}", f"FIFO {small}",
               f"HERMES {small}", "$p$"], gate_rows),
          notes=rf"Exact paired McNemar tests compare HERMES with FIFO at {baseline} in (a) and FIFO {small} with FIFO {baseline} in (b). "
                "The interval clusters by video. Panel (b) reports correct counts; at 784 slots on episodic memory, "
                r"HERMES versus FIFO gives exact McNemar $p=\StudyValue{gatePolicyP}$.")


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
                         rf"\StudyValue{{sweepRatio{index}}}", STAGE_CODES[r["observed_stage"]],
                         STAGE_CODES[lock["diagnostics"]["margins"][r["cell"]]["runner"]],
                         fmt(lock["diagnostics"]["margins"][r["cell"]]["mib"])]))
    s = m["all_summary"]
    table(folder, TABLES[2], "Held-out peak forecasts and measured bottleneck stages.",
          grid("l r r l S S r S S S S c c r", ["Scale", "$F$", "KV", "Arm", "Pred.", "Alloc.", "Res.",
               *ERROR_HEADERS, "Naive", "R/A", "Win", "Next", "Margin"], rows),
          notes=(r"$\mathrm{N}$ = native, $\mathrm{S}$ = full stack. CP = chunk prefill, VT = vision tower, QD = QA decode. "
                 "Memory in MiB. R/A is reserved over allocated. Signed error is predicted minus allocated. "
                 "Naive error is absolute. Win is both predicted and observed. Margin is the measured gap to the runner-up (Next). "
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
        raw_pairs = "$[" + ", ".join(fmt(x) for x in sorted(t["pairs"])) + "]$"
        timing_rows.extend([row(["CUDA tower", order_name, len(t["pairs"]), fmt(t["median"]), raw_pairs]),
                            row(["Lean TTFT", order_name, len(h["pairs_ms"]), fmt(h["median_ms"]),
                                 interval(h["ci95_ms"])])])
    table(folder, TABLES[4], "Replay peaks for the logits and capture controls (upper panel) and paired capture timing by run order (lower panel).",
          grid("l r S r r", ["Comparison", "Clips", r"$\Delta$ alloc. MiB", r"$\Delta$ res. MiB",
               "Parity clips"], mem),
          grid("l l r S c", ["Metric", "Run order", "Pairs", "Median (ms)", "95\\% CI / raw pairs (ms)"], timing_rows),
          notes="Deltas are candidate minus baseline. The CUDA tower summary pools high-ingestion questions within a repeat; "
                r"for $n=3$ repeats, the rightmost column lists all three raw paired differences rather than a bootstrap CI. "
                "Lean TTFT is the headline latency metric. The supporting 16 GiB GPU capacity was operator-reported "
                "(not confirmed via nvidia-smi total memory), and reserved-memory deltas are capacity-sensitive.")


def schedules(folder, lock):
    rows = lock["session_a"]["rows"]

    def panel_grid(group):
        return grid("r r r r r r r r r r r l",
                    ["Clip", "Scale", "$F$", "KV", "Pred.", "Alloc.", "Res.", *ERROR_HEADERS, "Pred. gap", "Obs. gap", "Stage"],
                    [row([r["sample"], scale(r["model"]), r["frames"], f'{r["budget"]:,}',
                          f'{r["predicted"]:,.2f}', f'{r["allocated"]:,.2f}', f'{r["reserved"]:,.0f}',
                          "$" + f'{r["signed_error_mib"]:+.2f}$', fmt(r["pct"]), fmt(r["pred_margin"]), fmt(r["margin"]),
                          STAGE_CODES[r["observed"]]])
                     for r in group])
    table(folder, TABLES[5], "Prospective full-stack forecasts on additional schedules. "
          "Each stage prediction matched the observed winner.",
          panel_grid(rows[:-2]), panel_grid(rows[-2:]),
          notes=r"Memory in MiB. $\Delta$ is predicted minus allocated peak. Absolute percentage error uses the allocated peak as denominator. "
                "Pred. gap and Obs. gap are the predicted and measured top-two stage margins in the attribution replay. "
                "Across all six modeled stages, per-stage signed errors ranged from $-38.34$ to $+30.96$ MiB at 0.5B "
                "($-33.45$ to $+30.96$ MiB among top-two competing stages) and $-61.17$ to $+9.00$ MiB at 7B. "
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
            cells.append(f"{lat['pooled'][model][metric]['wilcoxon_p']:.4f}")
            lines.append(row(cells))
        lines.append(r"\addlinespace")
    body = grid("l l r r r r r r Z", ["Scale", "Metric", "N", "S", r"$\Delta$ [CI]", "N", "S", r"$\Delta$ [CI]", "$p$"],
                lines[:-1], r"& & \multicolumn{3}{c}{Native first} & \multicolumn{3}{c}{Stack first} & \\"
                r"\cmidrule(lr){3-5}\cmidrule(lr){6-8}")
    table(folder, TABLES[6], f"Alternating-order replay on clip {lat['plan']['sample']}. "
          "Streaming gains at the larger scale persist in both orders.", body,
          notes=r"N and S are native and full-stack medians. $\Delta$ is the median paired difference "
                rf"(S minus N) with a {lat['confidence']}\% percentile bootstrap interval over $n={len(lat['plan']['orders'])//2}$ pairs per order. "
                r"$p$ is the exact two-sided Wilcoxon signed-rank test over all $2n=12$ pooled pairs. Replay rates share the same elapsed time.")


def abstract_tex(text):
    return "% Generated from paper/numbers_lock.json.\n" + tex(text) + "\n"


def study_values_tex(lock, derived):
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
    values.update(derived)
    audit = lock["diagnostics"]
    flip, = audit["flips"]
    logits_share = 100 * (native["allocated_mib"] - logits["allocated_mib"]) / (
        native["allocated_mib"] - full["allocated_mib"])
    logits_saving = native["allocated_mib"] - logits["allocated_mib"]
    total_saving = native["allocated_mib"] - full["allocated_mib"]
    extra_errs = audit["extra_stage_errors"]
    values.update(
        cpuLow=audit["cpu_ms"][0], cpuHigh=audit["cpu_ms"][1],
        prefixSlots=method["prefix_slots"], decodeCap=audit["decode_cap"],
        resetSlack=f'{method["rope_initial_rows"]-method["rope_compaction_threshold"]:,}',
        mainDriver=m["runtime"]["driver"][0], logitOffset=fmt(audit["logit_offset_mib"]),
        globalOffset=fmt(audit["global_offset_mib"]),
        logitsShare=f"{logits_share:.1f}", logitsAnchorSaving=fmt(logits_saving),
        totalAnchorSaving=fmt(total_saving),
        extraSmallTopMin=f"{extra_errs['0.5b']['top2_min_mib']:+.2f}",
        extraSmallAllMin=f"{extra_errs['0.5b']['all_min_mib']:+.2f}",
        extraSmallMax=f"{extra_errs['0.5b']['all_max_mib']:+.2f}",
        extraLargeMin=f"{extra_errs['7b']['all_min_mib']:+.2f}",
        extraLargeTopMax=f"{extra_errs['7b']['top2_max_mib']:+.2f}",
        extraLargeAllMax=f"{extra_errs['7b']['all_max_mib']:+.2f}",
        ruleBudget=budget_label(audit["rule_cutoff"]), flipRaw=fmt(flip["gap"]),
        flipMeasured=fmt(flip["measured_margin"]), rawClip=flip["cell"].split("-")[0],
        rawFrames=flip["cell"].split("-")[2][1:], rawBudget=f'{int(flip["cell"].split("-")[3][2:]):,}',
        missingIDs=" and ".join(map(str, audit["missing"])),
        composition="+".join(rf"{n}\times {k}" for k, n in sorted(audit["multiplicity"].items())),
        capturePerOrder=values["latencyPairs"]//2)
    tower = lock["latency_tower"]["timing_candidate_minus_baseline_ms"]["vision_tower"]["high_ingestion_q1_q4"]
    values["towerPerOrder"], = {len(order["pairs"]) for order in tower.values()}
    for kind, gate_row in lock["gate1"].items():
        for arm in ("fifo4k", "fifo784"):
            values[kind.split()[0]+arm] = gate_row["correct"][arm]
    if audit["slopes"]["0.5b"]["Q"] != audit["slopes"]["7b"]["Q"]:
        raise ValueError("Expected shared-tokenizer Q_max across scales")
    for size, model in zip(("small", "large"), sorted(audit["models"]), strict=True):
        values[size+"HF"], values[size+"Rev"] = audit["models"][model]
        for k, v in audit["slopes"][model].items():
            if size == "small" and k == "Q":
                continue
            values[size+k.replace("_", "")] = f"{v:,}"
    for group in ("sweep", "extra"):
        res = audit[group]
        for key, count in res["hits"].items():
            values[group+key+"Hits"] = f"{count}/{res['n']}"
        for key, pair in res["errors"].items():
            for idx, label in enumerate(("Med", "Max")):
                values[group+key+label] = f"{pair[idx]:,.2f}"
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
    labels = list(fig.texts)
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


DRAWIO = (1, 4)
CHARTS = {2: preflight, 3: handoff, 5: anchor, 6: validation, 7: schedule_figure}


def audit_pdf(path):
    with pymupdf.open(path) as doc:
        if len(doc) != 1:
            raise ValueError(path)
        page = doc[0]
        fonts = page.get_fonts()
        if (
            page.get_image_info()
            or not fonts
            or not all(
                f[3].split("+")[-1] in {"ArialMT", "Arial-BoldMT", "Arial-ItalicMT", "Arial-BoldItalicMT"}
                and f[2] != "Type3"
                and doc.extract_font(f[0])[3]
                for f in fonts
            )
        ):
            raise ValueError(f"{path}: expected embedded Arial and vector artwork")
        spans = [
            s
            for b in page.get_text("dict", clip=pymupdf.INFINITE_RECT())["blocks"]
            for l in b.get("lines", [])
            for s in l["spans"]
            if s["text"].strip()
        ]
        size = min(s["size"] for s in spans)
        if size < 7.2 or any(not page.rect.contains(s["bbox"]) for s in spans):
            raise ValueError(f"{path}: small or out-of-bounds text")
        print(
            f"{path.name} {page.rect.width*25.4/72:.2f} x {page.rect.height*25.4/72:.2f} mm, {size:.3f} pt, vector Arial"
        )


def diagrams(rebuild):
    manifest = PAPER / "figure_sources/drawio_sha256.json"
    recorded = json.loads(manifest.read_bytes())
    actual = {}
    for i in DRAWIO:
        source = PAPER / f"figure_sources/Figure_{i}.drawio"
        pdf = PAPER / f"submission_figures/Figure_{i}.pdf"
        if rebuild:
            exe = (
                shutil.which("draw.io")
                or shutil.which("drawio")
                or next(
                    (
                        p
                        for p in (
                            Path(os.getenv("LOCALAPPDATA", "")) / "Programs/draw.io/draw.io.exe",
                            Path(os.getenv("ProgramFiles", "")) / "draw.io/draw.io.exe",
                        )
                        if p.is_file()
                    ),
                    None,
                )
            )
            if not exe:
                raise RuntimeError("Add draw.io Desktop to PATH for --rebuild-drawio")
            with TemporaryDirectory() as tmp:
                new = Path(tmp) / pdf.name
                subprocess.run(
                    [
                        exe,
                        "--disable-gpu",
                        "--export",
                        "--format",
                        "pdf",
                        "--crop",
                        "--border",
                        "4",
                        "--output",
                        new,
                        source,
                    ],
                    check=True,
                    timeout=120,
                )
                audit_pdf(new)

                # Electron timestamps change even for identical exports.
                def pixels(path):
                    with pymupdf.open(path) as doc:
                        return doc[0].get_pixmap(dpi=300).digest

                if not pdf.exists() or pixels(pdf) != pixels(new):
                    copyfile(new, pdf)
        for f in (source, pdf):
            actual[f.name] = hashlib.sha256(f.read_bytes()).hexdigest()
    if rebuild:
        manifest.write_text(
            json.dumps(actual, indent=2, sort_keys=True) + "\n", encoding="utf8", newline="\n"
        )
    elif actual != recorded:
        raise ValueError("Draw.io source/export integrity mismatch")


def build(root, lock):
    figures = root / "figures"
    submission = root / "submission_figures"
    tables = root / "tables"
    sources = root / "figure_sources"
    for folder in (figures, submission, tables, sources):
        folder.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update(
        {
            "font.family": "Arial",
            "font.size": 9,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.labelcolor": INK,
            "text.color": INK,
            "svg.fonttype": "none",
            "svg.hashsalt": "hermes",
            "pdf.fonttype": 42,
            "path.simplify": False,
            "mathtext.fontset": "custom",
            "mathtext.rm": "Arial",
            "mathtext.it": "Arial:italic",
            "mathtext.bf": "Arial:bold",
            "mathtext.cal": "Arial",
            "mathtext.sf": "Arial",
            "mathtext.tt": "Arial",
        }
    )
    paths = []
    derived = {}
    for i in sorted((*DRAWIO, *CHARTS)):
        pdf = submission / f"Figure_{i}.pdf"
        if i in DRAWIO:
            if root != PAPER:
                copyfile(PAPER / "submission_figures" / pdf.name, pdf)
        else:
            fig = handoff(lock, derived) if i == 3 else CHARTS[i](lock)
            audit_figure_labels(fig, pdf.name)
            svg = sources / f"Figure_{i}.svg"
            fig.savefig(pdf, metadata={"CreationDate": None})
            fig.savefig(svg, metadata={"Date": None})
            # Matplotlib emits trailing spaces on path coordinates.
            svg.write_text(re.sub(r"[ \t]+$", "", svg.read_text(encoding="utf8"), flags=re.M),
                           encoding="utf8", newline="\n")
            paths.append(svg.relative_to(root))
            plt.close(fig)
        audit_pdf(pdf)
        mirror = figures / f"fig{i}.pdf"
        copyfile(pdf, mirror)
        paths.extend(f.relative_to(root) for f in (pdf, mirror))
        if i == 1:  # The README overview is the only permanent bitmap.
            png = mirror.with_suffix(".png")
            with pymupdf.open(pdf) as doc:
                doc[0].get_pixmap(dpi=300).save(png)
            paths.append(png.relative_to(root))
    if root == PAPER:
        copyfile(figures / "fig1.png", PAPER.parent / "assets/overview.png")
    study_text = study_values_tex(lock, derived)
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
    parser.add_argument("--rebuild-drawio", action="store_true", help="Refresh diagrams and integrity manifest with draw.io Desktop")
    args = parser.parse_args()
    if args.check and args.rebuild_drawio:
        parser.error("--check is read-only")
    diagrams(args.rebuild_drawio)
    lock = json.loads((PAPER / "numbers_lock.json").read_bytes())
    if args.check:
        with TemporaryDirectory() as temp:
            root = Path(temp)
            for path in build(root, lock):
                read = (lambda file: file.read_text(encoding="utf-8")) if path.suffix in (".tex", ".svg") else Path.read_bytes
                if read(root / path) != read(PAPER / path):
                    raise SystemExit(f"Stale generated asset: {path}")
            print("Verified seven vector figures and README overview, five editable SVGs, two Draw.io pairs and seven submission PDFs, seven generated tables and both TeX includes")
    else:
        build(PAPER, lock)


if __name__ == "__main__":
    main()
