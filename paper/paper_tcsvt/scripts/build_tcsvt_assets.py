"""Generate IEEE TCSVT vector figures, main booktabs tables, and extended supplementary tables."""

from __future__ import annotations

import json
import math
import pathlib
import sys
import zipfile
from types import SimpleNamespace

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np

TCSVT_DIR = pathlib.Path(__file__).resolve().parents[1]
REPO_ROOT = TCSVT_DIR.parents[1]
sys.path.insert(0, str(REPO_ROOT / "scripts"))
import streaming_memory_model as smm
LOCK_PATH = TCSVT_DIR / "path_c_numbers_lock.json"
FIG_DIR = TCSVT_DIR / "figures"
TAB_DIR = TCSVT_DIR / "tables"
SUPP_DIR = TCSVT_DIR / "supp_tables"

# Colorblind-safe Okabe-Ito publication palette
C_BLUE = "#0072B2"
C_ORANGE = "#D55E00"
C_GREEN = "#009E73"
C_PURPLE = "#CC79A7"
C_SKY = "#56B4E9"
C_AMBER = "#E69F00"
C_DARK = "#222222"
C_GRAY = "#666666"
C_LIGHT = "#EAEAEA"

STAGE_COLORS = {
    "vision_tower": C_BLUE,
    "projector_pool": C_AMBER,
    "chunk_prefill": C_ORANGE,
    "compression": C_SKY,
    "qa_prefill": C_PURPLE,
    "qa_decode": C_GREEN,
}
STAGE_MARKERS = {
    "vision_tower": "o",
    "chunk_prefill": "s",
    "qa_decode": "^",
    "projector_pool": "D",
    "compression": "v",
    "qa_prefill": "P",
}
STAGE_SHORT = {
    "vision_tower": "Vision Tower",
    "projector_pool": "Proj./Pool",
    "chunk_prefill": "Chunk Prefill",
    "compression": "KV Compress",
    "qa_prefill": "QA Prefill",
    "qa_decode": "QA Decode",
}


def setup_mpl() -> None:
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "mathtext.fontset": "dejavusans",
        "font.size": 8.0,
        "axes.titlesize": 8.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 8.0,
        "xtick.labelsize": 7.8,
        "ytick.labelsize": 7.8,
        "legend.fontsize": 7.8,
        "axes.linewidth": 0.75,
        "lines.linewidth": 1.35,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "savefig.bbox": "standard",
        "savefig.pad_inches": 0.0,
    })


def tex_escape(s: str) -> str:
    return (
        s.replace("\\", "\\textbackslash{}")
        .replace("_", "\\_")
        .replace("%", "\\%")
        .replace("&", "\\&")
        .replace("#", "\\#")
    )


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------

def build_fig1_lifecycle_overview() -> pathlib.Path:
    """7.16 x 2.55 in double-col 3-band schematic (stages, runtime state, predictor/gate)."""
    fig, ax = plt.subplots(figsize=(7.16, 2.55))
    fig.subplots_adjust(left=0.006, right=0.994, top=0.98, bottom=0.02)
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 48)
    ax.axis("off")

    ax.text(
        50, 46.0,
        "Streaming VLM Tensor-Lifecycle Accounting \u2192 Pre-Replay Bottleneck & Exceedance Screening \u2192 Guarded Interventions",
        ha="center", va="center", fontsize=8.4, fontweight="bold", color=C_DARK
    )

    # Top Band headers
    ax.annotate("", xy=(1.0, 40.3), xytext=(67.3, 40.3),
                arrowprops=dict(arrowstyle="<->", color=C_GRAY, lw=1.0, ls="--"))
    ax.text(34.1, 42.6, "Visual Ingestion Chunk Loop ($f \\leq F$ frames/chunk, $q = t_f f$ tokens, FIFO budget $B$)",
            ha="center", va="center", fontsize=7.6, color=C_DARK, fontweight="bold")
    ax.annotate("", xy=(69.3, 40.3), xytext=(98.8, 40.3),
                arrowprops=dict(arrowstyle="<->", color=C_DARK, lw=1.0, ls="-"))
    ax.text(84.0, 42.6, "Question Answering Path", ha="center", va="center",
            fontsize=7.6, color=C_DARK, fontweight="bold")

    stages = [
        ("1. Vision\nTower", 0.8, 14.3, C_BLUE, "25a history tuple\ncapture: 27a \u2192 2a"),
        ("2. Projector\n& Pool", 16.8, 13.0, C_AMBER, "2x2 pool \u2192 d\ncapture drops 27a"),
        ("3. Chunk\nPrefill", 31.5, 19.3, C_ORANGE, "$n_{\\mathrm{vis}}{=}1$ (logits16)\n4.57 removes 4qV"),
        ("4. KV\nCompress", 52.5, 15.0, C_SKY, "FIFO evict to B\nreset >31,744"),
        ("5. QA\nPrefill", 69.2, 13.3, C_PURPLE, "Q-token fwd\n+ local KV"),
        ("6. QA\nDecode", 84.2, 15.0, C_GREEN, "Legacy 4.45: 3x KV\n4.57.1: DynCache"),
    ]
    for i, (title, x, w, col, desc) in enumerate(stages):
        box = patches.FancyBboxPatch((x, 20.6), w, 17.5, boxstyle="round,pad=0.25",
                                     facecolor="white", edgecolor=col, linewidth=1.3)
        ax.add_patch(box)
        hdr = patches.FancyBboxPatch((x, 32.1), w, 6.0, boxstyle="round,pad=0.20",
                                     facecolor=col, edgecolor=col, linewidth=0.8)
        ax.add_patch(hdr)
        hdr_fg = C_DARK if col in (C_AMBER, C_SKY) else "white"
        ax.text(x + w / 2, 35.1, title, ha="center", va="center", fontsize=7.6, color=hdr_fg, fontweight="bold")
        ax.text(x + w / 2, 26.2, desc, ha="center", va="center", fontsize=7.4, color=C_DARK, linespacing=1.18)
        if i < len(stages) - 1:
            nx = stages[i + 1][1]
            ax.annotate("", xy=(nx - 0.15, 29.2), xytext=(x + w + 0.15, 29.2),
                        arrowprops=dict(arrowstyle="->", color=C_DARK, lw=1.05, shrinkA=1, shrinkB=1))

    # Middle Band: Persistent State & Runtime Diffs
    pers = patches.FancyBboxPatch((0.8, 10.6), 98.4, 8.0, boxstyle="round,pad=0.25",
                                  facecolor="#F4F6F8", edgecolor=C_GRAY, linewidth=0.9)
    ax.add_patch(pers)
    ax.text(50.0, 14.6,
            "Persistent State: Weights $W$ + Physical KV ($\\kappa c$)\n"
            "Legacy 4.45: static RoPE ($J \\in \\{1,L\\}$) + tuple KV  |  "
            "Modern 4.57.1: dynamic RoPE ($J{=}0$) + mutable DynamicCache",
            ha="center", va="center", fontsize=7.4, fontweight="bold", color=C_DARK, linespacing=1.28)

    # Bottom Band: Predictor -> Alg. 1 -> Allocator Guard (3 linked boxes)
    bottom_boxes = [
        (0.8, 30.8, C_BLUE, "0.26-0.67 ms CPU Recurrence",
         "Schedule-aware Eqs. (1)-(8) track stage highs"),
        (33.6, 33.4, C_DARK, "Alg. 1: Stage Target & Exceedance Screen",
         "$\\widehat{M} > C_{\\mathrm{thresh}}$ \u2192 EXCEEDS + stage; else ABSTAIN"),
        (69.0, 30.2, C_GREEN, "Allocator & Runtime Interventions",
         "expandable segments (r/a 1.01x) + 3 controls"),
    ]
    for i, (bx, bw, col, ttl, sub) in enumerate(bottom_boxes):
        bpatch = patches.FancyBboxPatch((bx, 1.5), bw, 7.6, boxstyle="round,pad=0.25",
                                        facecolor="white", edgecolor=col, linewidth=1.15)
        ax.add_patch(bpatch)
        ax.text(bx + bw / 2, 6.5, ttl, ha="center", va="center", fontsize=7.5, fontweight="bold", color=col)
        ax.text(bx + bw / 2, 3.4, sub, ha="center", va="center", fontsize=7.1, color=C_DARK)
        if i < len(bottom_boxes) - 1:
            nx = bottom_boxes[i + 1][0]
            ax.annotate("", xy=(nx - 0.15, 5.3), xytext=(bx + bw + 0.15, 5.3),
                        arrowprops=dict(arrowstyle="->", color=C_DARK, lw=1.05))

    out = FIG_DIR / "fig1_lifecycle_overview.pdf"
    fig.savefig(out, bbox_inches=None)
    plt.close(fig)
    return out


def build_fig2_crossover_mitigations(lock: dict) -> pathlib.Path:
    """7.16 x 2.55 in double-col 2-panel crossover: (a) 7B F=16 Clip 245, (b) Clip 408 vs 227 margin flip."""
    b32 = lock["baseline_32g"]["merged"]
    cal = b32["calibration_offsets_mib"]
    sweep = b32["sweep"]
    rows_7b_nat = sorted([r for r in sweep if r["model"] == "7b" and r["arm"] == "native"], key=lambda x: x["kv_budget"])
    rows_7b_all = sorted([r for r in sweep if r["model"] == "7b" and r["arm"] == "all"], key=lambda x: x["kv_budget"])

    # Load exact clip schedules from archives for smooth theoretical curves
    with zipfile.ZipFile(REPO_ROOT / "evidence/archives/streaming-memory-32g-2026-12-11/run.zip") as zf:
        j245 = json.loads(zf.read("run/cells/245-7b-f16-kv16000-all/attribution/job.json"))
    with zipfile.ZipFile(REPO_ROOT / "evidence/archives/path-b-32g-2026-12-13/path_b_32g_run.zip") as zf:
        j408 = json.loads(zf.read("408-0.5b-f16-kv16000-all-attribution/job.json"))
        a408 = json.loads(zf.read("408-0.5b-f16-kv16000-all-attribution/attempt1.json"))
        j227 = json.loads(zf.read("227-0.5b-f16-kv16000-all-attribution/job.json"))
        a227 = json.loads(zf.read("227-0.5b-f16-kv16000-all-attribution/attempt1.json"))

    s245 = [tuple(x) for x in j245["schedule"]]
    p245 = int(j245["prefix"])
    b_grid_a = np.unique(np.concatenate([
        np.geomspace(784, 50000, 60).astype(int),
        np.array([784, 4000, 8478, 8904, 9330, 16000, 50000])
    ]))
    vt_a, cp_a, qd_a = [], [], []
    for bv in b_grid_a:
        st = smm.stage_bytes(SimpleNamespace(model="7b", frames=16, budget=int(bv), arm="all"), s245, p245)
        vt_a.append((st["vision_tower"] / 2**20 + cal["vision_tower"]) / 1024.0)
        cp_a.append((st["chunk_prefill"] / 2**20 + cal["chunk_prefill"]) / 1024.0)
        qd_a.append((st["qa_decode"] / 2**20 + cal["qa_decode"]) / 1024.0)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.16, 2.65))
    fig.subplots_adjust(left=0.075, right=0.985, top=0.85, bottom=0.175, wspace=0.26)

    # Panel (a): 7B F=16 Clip 245 Crossover + Perturbation Sensitivity Band
    ax1.axvspan(8478, 9330, color=C_SKY, alpha=0.28, label="Perturb. band ($\\pm 26.56$ MiB: 8.48K\u20139.33K)")
    ax1.axvline(8904, color=C_GRAY, ls=":", lw=0.9)
    b_meas = [r["kv_budget"] for r in rows_7b_all]
    ax1.plot(b_meas, [r["allocated_mib"] / 1024.0 for r in rows_7b_nat], color=C_GRAY, ls=":", marker="X", ms=5.0, label="Meas. (Native 4.45)")
    ax1.plot(b_grid_a, vt_a, color=C_BLUE, ls="--", lw=1.25, label="Pred. Vision Tower (All)")
    ax1.plot(b_grid_a, cp_a, color=C_ORANGE, ls="-.", lw=1.25, label="Pred. Chunk Prefill (All)")
    ax1.plot(b_grid_a, qd_a, color=C_GREEN, ls="-", lw=1.35, label="Pred. QA Decode (All)")
    ax1.scatter(b_meas, [r["allocated_mib"] / 1024.0 for r in rows_7b_all], color=C_DARK, marker="*", s=56, zorder=6, label="Meas. Peak (All)")

    ax1.annotate(
        "CP \u2192 QD\n($B^*=8.90$K)",
        xy=(8904, 16.62), xytext=(14500, 14.45),
        arrowprops=dict(arrowstyle="->", color=C_DARK, lw=0.85),
        fontsize=7.3, color=C_DARK,
        bbox=dict(boxstyle="round,pad=0.20", fc="white", ec=C_GRAY, lw=0.6)
    )
    ax1.set_xscale("log")
    ax1.set_xticks([784, 4000, 8904, 16000, 50000])
    ax1.set_xticklabels(["0.78K", "4K", "8.9K", "16K", "50K"])
    ax1.minorticks_off()
    ax1.set_xlim(650, 62000)
    ax1.set_ylim(14.0, 26.2)
    ax1.set_xlabel("FIFO KV Budget $B$ (log scale, slots)")
    ax1.set_ylabel("Peak Allocated Memory (GiB)")
    ax1.set_title("(a) 7B (F=16, Clip 245): Stage Crossover", fontsize=8.4, fontweight="bold")
    ax1.grid(axis="y", linestyle=":", alpha=0.45)
    ax1.legend(loc="upper left", frameon=True, framealpha=0.94, fontsize=7.4, handlelength=1.4, borderpad=0.25, labelspacing=0.22)

    # Panel (b): Schedule-Driven Flip (Clip 408 vs Clip 227, 0.5B F=16 All)
    s408 = [tuple(x) for x in j408["schedule"]]
    s227 = [tuple(x) for x in j227["schedule"]]
    # Sample odd budgets (1 slot away from 8-aligned mask dips) for clean smooth unaligned curve
    b_grid_b = np.arange(4001, 22000, 128, dtype=int)
    m408, m227 = [], []
    for bv in b_grid_b:
        st4 = smm.stage_bytes(SimpleNamespace(model="0.5b", frames=16, budget=int(bv), arm="all"), s408, int(j408["prefix"]))
        st2 = smm.stage_bytes(SimpleNamespace(model="0.5b", frames=16, budget=int(bv), arm="all"), s227, int(j227["prefix"]))
        m408.append((st4["qa_decode"] / 2**20 + cal["qa_decode"]) - (st4["chunk_prefill"] / 2**20 + cal["chunk_prefill"]))
        m227.append((st2["qa_decode"] / 2**20 + cal["qa_decode"]) - (st2["chunk_prefill"] / 2**20 + cal["chunk_prefill"]))

    ax2.axhspan(-8.27, 8.27, color=C_SKY, alpha=0.25, label=r"Perturb. band ($\pm 8.27$ MiB med. err.)")
    ax2.axhline(0.0, color=C_DARK, ls="--", lw=0.85)
    ax2.plot(b_grid_b / 1000.0, m408, color=C_GREEN, lw=1.5, label="Clip 408 model ($\\hat{M}_{\\mathrm{QD}}-\\hat{M}_{\\mathrm{CP}}$)")
    ax2.plot(b_grid_b / 1000.0, m227, color=C_ORANGE, lw=1.5, ls="-.", label="Clip 227 model ($\\hat{M}_{\\mathrm{QD}}-\\hat{M}_{\\mathrm{CP}}$)")

    meas_408 = a408["stages"]["qa_decode"]["peak_allocated_MiB"] - a408["stages"]["chunk_prefill"]["peak_allocated_MiB"]
    meas_227 = a227["stages"]["qa_decode"]["peak_allocated_MiB"] - a227["stages"]["chunk_prefill"]["peak_allocated_MiB"]
    ax2.scatter([16.0, 16.0], [meas_408, meas_227], color=[C_GREEN, C_ORANGE], edgecolors=C_DARK, s=48, zorder=6, label="Measured at $B=16$K")
    ax2.annotate(f"Clip 408: +{meas_408:.2f}\n(QD wins)", xy=(16.0, meas_408), xytext=(5.5, 25.5),
                 arrowprops=dict(arrowstyle="->", color=C_DARK, lw=0.8), fontsize=7.8, color=C_GREEN, fontweight="bold")
    ax2.annotate(f"Clip 227: {meas_227:.2f}\n(CP wins)", xy=(16.0, meas_227), xytext=(11.6, -53.5),
                 arrowprops=dict(arrowstyle="->", color=C_DARK, lw=0.8), fontsize=7.8, color=C_ORANGE, fontweight="bold", ha="center",
                 bbox=dict(boxstyle="round,pad=0.18", fc="white", ec="none", alpha=0.88))
    ax2.axvline(18.908, color=C_GRAY, ls=":", lw=0.8)
    ax2.text(19.2, -17.0, "$B^*_{227}$\n$=18.9$K", fontsize=7.6, color=C_GRAY, ha="left", va="top", linespacing=1.05)

    ax2.set_xlim(4.0, 22.0)
    ax2.set_ylim(-114, 52)
    ax2.set_xlabel("FIFO KV Budget $B$ (thousands of slots)")
    ax2.set_ylabel("QA Decode \u2212 Chunk Prefill (MiB)")
    ax2.set_title("(b) Fixed 0.5B (F=16, All): Clip Flip at 16K", fontsize=8.4, fontweight="bold")
    ax2.grid(axis="y", linestyle=":", alpha=0.45)
    ax2.legend(loc="lower right", frameon=True, framealpha=0.94, fontsize=7.4, handlelength=1.4, borderpad=0.25, labelspacing=0.22)

    out = FIG_DIR / "fig2_stage_crossover_mitigations.pdf"
    fig.savefig(out, bbox_inches=None)
    plt.close(fig)
    return out


def build_fig3_c2_generalization(lock: dict) -> pathlib.Path:
    """7.16 x 2.55 in double-col 3-panel C2 generalization figure."""
    c2 = lock["c2_unseen_generalization"]
    ft = c2["frozen_transfer_analysis"]
    rows = [r for r in c2["rows"] if not r["cell"].startswith("ctrl")]
    flips = ft["controlled_schedule_flip_summary"]["rows"]

    fig, (ax1, ax2, ax3) = plt.subplots(
        1, 3, figsize=(7.16, 2.55), gridspec_kw={"width_ratios": [1.15, 1.05, 0.90]}
    )
    fig.subplots_adjust(left=0.070, right=0.988, top=0.875, bottom=0.220, wspace=0.34)

    for st in ("vision_tower", "chunk_prefill", "qa_decode"):
        sub = [r for r in rows if r["measured_stage"] == st]
        if not sub:
            continue
        xs = [r["measured_peak_mib"] / 1024.0 for r in sub]
        ys = [r["cal_pred_mib"] / 1024.0 for r in sub]
        ax1.scatter(
            xs, ys, c=STAGE_COLORS[st], marker=STAGE_MARKERS[st], s=20,
            alpha=0.88, edgecolors="white", linewidths=0.4, label=STAGE_SHORT[st]
        )
    ax1.plot([1.4, 18.4], [1.4, 18.4], color=C_DARK, ls="--", lw=0.9, label="y = x")
    ax1.set_xlim(1.3, 18.4)
    ax1.set_ylim(1.3, 18.4)
    ax1.set_xlabel("Measured Peak (GiB)", labelpad=4)
    ax1.set_ylabel("Calibrated Pred. (GiB)", labelpad=4)
    ax1.set_title("(a) 72 Unseen Cells (MedAE 7.27 MiB)", fontsize=8.5, fontweight="bold", pad=6)
    ax1.grid(linestyle=":", alpha=0.4)
    ax1.legend(loc="lower right", frameon=True, framealpha=0.94, fontsize=7.5, handletextpad=0.3, borderpad=0.28)

    axins = ax1.inset_axes([0.11, 0.52, 0.44, 0.42])
    for st in ("vision_tower", "chunk_prefill", "qa_decode"):
        sub = [r for r in rows if r["measured_stage"] == st and r["measured_peak_mib"] < 5000]
        if not sub:
            continue
        axins.scatter(
            [r["measured_peak_mib"] / 1024.0 for r in sub],
            [r["cal_pred_mib"] / 1024.0 for r in sub],
            c=STAGE_COLORS[st], marker=STAGE_MARKERS[st], s=14, alpha=0.9
        )
    axins.plot([1.75, 3.85], [1.75, 3.85], color=C_DARK, ls="--", lw=0.7)
    axins.set_xlim(1.75, 3.85)
    axins.set_ylim(1.75, 3.85)
    axins.set_xticks([2.0, 3.0])
    axins.set_yticks([2.0, 3.0])
    axins.tick_params(labelsize=6.8)
    axins.set_title("0.5B zoom", fontsize=7.3, fontweight="bold", pad=1.5)

    bins_order = ["[0, 10)", "[10, 25)", "[25, 50)", ">= 50"]
    mb = c2["margin_bins_raw_on_cal_bins"]
    cal_pcts, raw_pcts = [], []
    labels = ["[0,10)\n(n=30)", "[10,25)\n(n=14)", "[25,50)\n(n=5)", "$\\geq 50$\n(n=23)"]
    for b in bins_order:
        cal_pcts.append(float(mb[b]["cal_pct"]))
        raw_pcts.append(float(mb[b]["raw_pct"]))

    xb = np.arange(len(bins_order))
    w = 0.36
    bars_r = ax2.bar(xb - w / 2, raw_pcts, w, color=C_LIGHT, edgecolor=C_GRAY, hatch="///", label="Raw (53/72)")
    bars_c = ax2.bar(xb + w / 2, cal_pcts, w, color=C_BLUE, edgecolor=C_DARK, label="Cal. (65/72)")
    ax2.text(bars_r[0].get_x() + bars_r[0].get_width() / 2, bars_r[0].get_height() + 2.5,
             f"{raw_pcts[0]:.0f}%", ha="center", va="bottom", fontsize=7.0, color=C_GRAY, fontweight="bold")
    for i, bar in enumerate(bars_c):
        ax2.text(
            bar.get_x() + bar.get_width() / 2, bar.get_height() + 2.5,
            f"{cal_pcts[i]:.0f}%", ha="center", va="bottom", fontsize=7.5, fontweight="bold", color=C_DARK
        )
    ax2.axhline(54.2, color=C_ORANGE, ls="--", lw=1.0, label="Best base overall (54.2%)")
    ax2.set_xticks(xb)
    ax2.set_xticklabels(labels, fontsize=7.6)
    ax2.set_yticks([0, 25, 50, 75, 100])
    ax2.set_ylim(0, 166)
    ax2.set_xlim(-0.55, 3.60)
    ax2.set_xlabel("Common Cal.-Margin Bin (MiB)", labelpad=3)
    ax2.set_ylabel("Stage Accuracy (%)", labelpad=4)
    ax2.set_title("(b) Common Cal. Bins (42/42 $\\geq 10$)", fontsize=8.4, fontweight="bold", pad=6)
    ax2.grid(axis="y", linestyle=":", alpha=0.4)
    ax2.legend(loc="upper center", frameon=True, framealpha=0.95, fontsize=7.2, handlelength=1.2, ncol=2, borderpad=0.22, columnspacing=0.4)

    pair_labels = ["245\nCP", "245\nQD", "408\nCP", "408\nQD"]
    xc = np.arange(len(flips))
    meas_f = [f["measured_peak_mib"] for f in flips]
    cal_f = [f["cal_pred_mib"] for f in flips]
    colors_f = [C_ORANGE if "cp" in f["cell"] else C_GREEN for f in flips]
    wf = 0.36
    ax3.bar(xc - wf / 2, cal_f, wf, color="white", edgecolor=colors_f, hatch="///", lw=1.1, label="Cal. Pred.")
    ax3.bar(xc + wf / 2, meas_f, wf, color=colors_f, edgecolor=C_DARK, lw=0.7, label="Measured")
    ax3.set_xticks(xc)
    ax3.set_xticklabels(pair_labels, fontsize=7.5)
    ax3.set_ylim(2380, 2514)
    ax3.set_xlabel("Clip & Schedule", labelpad=4)
    ax3.set_ylabel("Peak Alloc. (MiB)", labelpad=4)
    ax3.set_title("(c) 2 Paired Switches (4/4)", fontsize=8.5, fontweight="bold", pad=6)
    ax3.grid(axis="y", linestyle=":", alpha=0.4)
    ax3.legend(loc="upper left", frameon=True, framealpha=0.95, fontsize=7.5, handlelength=1.3, borderpad=0.25)

    out = FIG_DIR / "fig3_c2_generalization.pdf"
    fig.savefig(out, bbox_inches=None)
    plt.close(fig)
    return out


def build_fig4_c3_oom_allocator(lock: dict) -> pathlib.Path:
    """7.16 x 2.75 in double-col 2-panel C3 OOM & expandable_segments rescue chart."""
    rows = lock["c3_oom_allocator"]["rows"]
    seen = {}
    for r in rows:
        k = (r["target_capacity_gib"], r["cell"], r["allocator_conf"])
        if k not in seen:
            seen[k] = r

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.16, 2.75))
    fig.subplots_adjust(left=0.072, right=0.988, top=0.765, bottom=0.195, wspace=0.20)

    specs = [
        (
            ax1, 16,
            ["245-7b-f16-kv784-all", "245-7b-f16-kv2000-all", "245-7b-f16-kv3000-all",
             "245-7b-f16-kv3500-all", "245-7b-f16-kv4000-all", "245-7b-f16-kv784-native"],
            ["784\nall", "2K\nall", "3K\nall", "3.5K\nall", "4K\nall", "784\nnat."],
            16384, 16126.88, (15.3, 19.3), "(a) 16 GiB Pool Cap Trials (7B, F=16)"
        ),
        (
            ax2, 24,
            ["245-7b-f16-kv32000-all", "245-7b-f16-kv45000-all", "245-7b-f16-kv48000-all",
             "245-7b-f16-kv50000-all", "245-7b-f16-kv50000-native"],
            ["32K\nall", "45K\nall", "48K\nall", "50K\nall", "50K\nnat."],
            24576, 24318.88, (20.2, 26.3), "(b) 24 GiB Pool Cap Trials (7B, F=16)"
        ),
    ]

    w = 0.26
    legend_handles = None
    for ax, gib, cells, xlabels, pool_mib, eff_mib, ylim, title in specs:
        x = np.arange(len(cells))
        cal_vals = [seen[(gib, c, "default")]["cal_peak_mib"] / 1024.0 for c in cells]
        def_res = [seen[(gib, c, "default")]["peak_reserved_mib"] / 1024.0 for c in cells]
        exp_res = [seen[(gib, c, "expandable_segments:True")]["peak_reserved_mib"] / 1024.0 for c in cells]
        def_ok = [seen[(gib, c, "default")]["status"] == "ok" for c in cells]
        exp_ok = [seen[(gib, c, "expandable_segments:True")]["status"] == "ok" for c in cells]

        b_cal = ax.bar(x - w, cal_vals, w, color=C_LIGHT, edgecolor=C_GRAY, hatch="...")
        b_def = ax.bar(x, def_res, w, color="#F0A868", edgecolor=C_DARK, hatch="///", lw=0.8)
        b_exp = ax.bar(x + w, exp_res, w, color=C_GREEN, edgecolor=C_DARK, lw=0.8)

        for i in range(len(cells)):
            if not def_ok[i]:
                b_def[i].set_linestyle("--")
                b_def[i].set_linewidth(1.0)
                ax.text(
                    x[i], def_res[i] + 0.08, "OOM", ha="center", va="bottom",
                    fontsize=7.3, color=C_ORANGE, fontweight="bold", rotation=90
                )
            else:
                ax.text(
                    x[i], def_res[i] + 0.08, "OK", ha="center", va="bottom",
                    fontsize=7.5, color=C_DARK, fontweight="bold"
                )
            if not exp_ok[i]:
                b_exp[i].set_linestyle("--")
                b_exp[i].set_linewidth(1.0)
                b_exp[i].set_hatch("xx")
                ax.text(
                    x[i] + w, exp_res[i] + 0.08, "OOM", ha="center", va="bottom",
                    fontsize=7.3, color=C_ORANGE, fontweight="bold", rotation=90
                )
            else:
                if gib == 24 and cells[i] == "245-7b-f16-kv48000-all":
                    ax.text(
                        x[i] + w, exp_res[i] - 0.16, "OK", ha="center", va="top",
                        fontsize=7.5, color="white", fontweight="bold"
                    )
                else:
                    ax.text(
                        x[i] + w, exp_res[i] + 0.09, "OK", ha="center", va="bottom",
                        fontsize=7.5, color=C_GREEN, fontweight="bold",
                        bbox=dict(boxstyle="square,pad=0.05", fc="white", ec="none", alpha=0.85)
                    )

        l_pool = ax.axhline(pool_mib / 1024.0, color=C_DARK, ls="-", lw=1.1)
        l_ctx = ax.axhline(eff_mib / 1024.0, color=C_BLUE, ls="--", lw=1.0)
        if legend_handles is None:
            legend_handles = [b_cal[0], b_def[0], b_exp[0], l_pool, l_ctx]
        ax.set_xticks(x)
        ax.set_xticklabels(xlabels, fontsize=7.5)
        ax.set_ylim(*ylim)
        ax.set_xlabel("KV Budget & Arm (OOM = censored peak at failure)", fontsize=7.6, labelpad=4)
        ax.set_ylabel("Memory (GiB)", labelpad=4)
        ax.set_title(title, fontsize=8.5, fontweight="bold", pad=6)
        ax.grid(axis="y", linestyle=":", alpha=0.4)

    fig.legend(
        legend_handles,
        [
            "Cal. Alloc. Pred. (...)",
            "Default Res. (///; -- OOM)",
            "Expandable Res. (solid OK; xx OOM)",
            "Pool cap (16 / 24 GiB)",
            "Ctx-adj. usable (-257 MiB)",
        ],
        loc="upper center", bbox_to_anchor=(0.51, 0.99), ncol=3,
        frameon=True, framealpha=0.95, fontsize=7.1, handlelength=1.4, columnspacing=0.9, borderpad=0.28
    )
    out = FIG_DIR / "fig4_c3_oom_allocator.pdf"
    fig.savefig(out, bbox_inches=None)
    plt.close(fig)
    return out


def build_supp_fig1_hermes_preflight(lock: dict) -> pathlib.Path:
    """3.50 x 2.65 in single-col stage-isolated HERMES preflight (4K vs 50K)."""
    stages = lock["baseline_32g"]["merged"]["probe"]["stages"]
    by_key = {(s["slots"], s["stage"]): s for s in stages}
    s4k = [by_key[(4013, k)] for k in ("visual_prefill", "hermes_scoring", "hermes_pruning")]
    s50k = [by_key[(50013, k)] for k in ("visual_prefill", "hermes_scoring", "hermes_pruning")]

    fig, ax = plt.subplots(figsize=(3.50, 2.72))
    fig.subplots_adjust(left=0.165, right=0.975, top=0.695, bottom=0.175)

    x = np.arange(3)
    w = 0.34
    v4k = [s["peak_allocated_MiB"] / 1024.0 for s in s4k]
    v50k = [s["peak_allocated_MiB"] / 1024.0 for s in s50k]
    pay4 = s4k[1]["retained_score_tensor_payload_mib"] / 1024.0
    pay50 = s50k[1]["retained_score_tensor_payload_mib"] / 1024.0

    ax.bar(x - w / 2, v4k, width=w, color=C_SKY, edgecolor=C_DARK, lw=0.75, label="4K (4,013 slots)")
    ax.bar(x + w / 2, v50k, width=w, color=C_ORANGE, edgecolor=C_DARK, lw=0.75, label="50K (50,013 slots)")
    # Hatched retained scorer payload overlay inside scoring bar
    ax.bar([1 - w / 2], [pay4], width=w, color="none", edgecolor=C_DARK, hatch="///", lw=0.7)
    ax.bar([1 + w / 2], [pay50], width=w, color="none", edgecolor=C_DARK, hatch="///", lw=0.7, label="Retained scorer payload")

    for i, (a_v, b_v) in enumerate(zip(v4k, v50k)):
        ax.text(i - w / 2, a_v + 0.25, f"{a_v:.2f}", ha="center", va="bottom", fontsize=7.8, color=C_DARK)
        ax.text(i + w / 2, b_v + 0.25, f"{b_v:.2f}", ha="center", va="bottom", fontsize=7.8, fontweight="bold", color=C_DARK)

    ax.annotate("8.37 GiB retained\n(8,574.73 MiB)", xy=(1 + w / 2, pay50 * 0.65), xytext=(-0.40, 9.5),
                arrowprops=dict(arrowstyle="->", color=C_DARK, lw=0.75), fontsize=7.8, color=C_DARK,
                bbox=dict(boxstyle="round,pad=0.18", fc="white", ec=C_GRAY, lw=0.5))

    ax.set_xticks(x)
    ax.set_xticklabels(["Visual\nPrefill", "HERMES\nScoring", "HERMES\nPruning"])
    ax.set_ylabel("Peak Allocated Memory (GiB)")
    ax.set_ylim(0, 14.5)
    fig.suptitle("Stage-Isolated HERMES Preflight (0.5B)", x=0.56, y=0.96, fontsize=8.4, fontweight="bold")
    ax.grid(axis="y", linestyle=":", alpha=0.45)
    ax.legend(loc="lower center", bbox_to_anchor=(0.49, 1.03), ncol=2, frameon=True,
              fontsize=7.6, handlelength=1.3, columnspacing=0.6, borderpad=0.22)

    out = FIG_DIR / "supp_fig1_hermes_preflight.pdf"
    fig.savefig(out, bbox_inches=None)
    plt.close(fig)
    return out


def build_fig5_c1_c4_runtime_arch(lock: dict) -> pathlib.Path:
    """7.16 x 2.55 in double-col 2-panel C1 & C4 preregistered + post-hoc 4.57.1 lifecycle diff."""
    c1_ph = lock["c1_modern_runtime"]["post_hoc_457_lifecycle_diff"]["rows"]
    c4_ph = lock["c4_internvl"]["post_hoc_457_lifecycle_diff"]["rows"]

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(7.16, 2.55), gridspec_kw={"width_ratios": [1.05, 1.0]}
    )
    fig.subplots_adjust(left=0.092, right=0.988, top=0.880, bottom=0.195, wspace=0.26)

    pick_c1 = {r["cell"]: r for r in c1_ph}
    pick_c4 = {r["cell"]: r for r in c4_ph}
    selected = [
        ("OV 0.5B\n784 nat", pick_c1["245-0.5b-f16-kv784-native"]),
        ("OV 7B\n784 nat", pick_c1["245-7b-f16-kv784-native"]),
        ("IV3 1B\n784 nat", pick_c4["iv3-245-1b-f16-kv784-native"]),
        ("IV3 8B\n784 nat", pick_c4["iv3-245-8b-f16-kv784-native"]),
        ("OV 7B\n50K all", pick_c1["245-7b-f16-kv50000-all"]),
        ("IV3 8B\n50K all", pick_c4["iv3-245-8b-f16-kv50000-all"]),
    ]
    x = np.arange(len(selected))
    naive_err = [abs(r["naive_raw_pred_mib"] - r["measured_peak_mib"]) for _, r in selected]
    post_err = [r["adj_abs_err_mib"] for _, r in selected]
    w = 0.36
    ax1.bar(x - w / 2, naive_err, w, color=C_LIGHT, edgecolor=C_GRAY, hatch="///", label="Prereg. 4.45 transfer |err|")
    ax1.bar(x + w / 2, post_err, w, color=C_BLUE, edgecolor=C_DARK, label="Retrosp. 0-param 4.57.1 Diff")
    for i in range(len(selected)):
        ax1.text(x[i] - w / 2, naive_err[i] + 75, f"{naive_err[i]:.0f}", ha="center", va="bottom", fontsize=7.5, color=C_GRAY)
        ax1.text(x[i] + w / 2, post_err[i] + 75, f"{post_err[i]:.0f}", ha="center", va="bottom", fontsize=7.5, color=C_DARK, fontweight="bold")
    ax1.set_xticks(x)
    ax1.set_xticklabels([lbl for lbl, _ in selected], fontsize=7.5)
    ax1.set_ylim(0, 6100)
    ax1.set_xlabel("Representative Cross-Runtime / Architecture Cells", labelpad=4)
    ax1.set_ylabel("Peak Error |Pred \u2212 Meas| (MiB)", labelpad=4)
    ax1.set_title("(a) Prereg. Transfer vs. Retrosp. 4.57.1 Diff", fontsize=8.3, fontweight="bold", pad=6)
    ax1.grid(axis="y", linestyle=":", alpha=0.4)
    ax1.legend(loc="upper left", frameon=True, framealpha=0.95, fontsize=7.6, handlelength=1.4, borderpad=0.28)

    meas_c4 = [r["measured_peak_mib"] / 1024.0 for r in c4_ph]
    raw_c4 = [r["naive_raw_pred_mib"] / 1024.0 for r in c4_ph]
    adj_c4 = [r["adj_pred_mib"] / 1024.0 for r in c4_ph]

    ax2.plot([1.5, 25.0], [1.5, 25.0], color=C_DARK, ls="--", lw=0.9, label="y = x")
    ax2.scatter(meas_c4, raw_c4, c=C_ORANGE, marker="s", s=26, alpha=0.88, label="Prereg. Zero-Cal (14/16, 115 MiB)")
    ax2.scatter(meas_c4, adj_c4, c=C_GREEN, marker="o", s=26, edgecolors=C_DARK, linewidths=0.4, label="Retrosp. 4.57.1 Diff (16/16)")
    ax2.set_xlim(1.5, 25.0)
    ax2.set_ylim(1.5, 25.0)
    ax2.set_xlabel("Measured Peak (GiB)", labelpad=4)
    ax2.set_ylabel("Predicted Peak (GiB)", labelpad=4)
    ax2.set_title("(b) C4 InternVL3-1B/8B-hf (Prereg. vs. Retrosp.)", fontsize=8.2, fontweight="bold", pad=6)
    ax2.grid(linestyle=":", alpha=0.4)
    ax2.legend(loc="upper left", frameon=True, framealpha=0.95, fontsize=7.5, handletextpad=0.3, borderpad=0.3)

    axins2 = ax2.inset_axes([0.55, 0.12, 0.41, 0.38])
    idx_1b = [i for i, m in enumerate(meas_c4) if m < 5.0]
    axins2.plot([1.7, 5.9], [1.7, 5.9], color=C_DARK, ls="--", lw=0.7)
    axins2.scatter([meas_c4[i] for i in idx_1b], [raw_c4[i] for i in idx_1b], c=C_ORANGE, marker="s", s=15)
    axins2.scatter([meas_c4[i] for i in idx_1b], [adj_c4[i] for i in idx_1b], c=C_GREEN, marker="o", s=15, edgecolors=C_DARK, lw=0.3)
    axins2.set_xlim(1.7, 4.2)
    axins2.set_ylim(1.7, 6.1)
    axins2.set_xticks([2, 3, 4])
    axins2.set_yticks([2, 4, 6])
    axins2.tick_params(labelsize=6.8)
    axins2.set_title("1B zoom", fontsize=7.3, fontweight="bold", pad=1.5)

    out = FIG_DIR / "fig5_c1_c4_runtime_arch.pdf"
    fig.savefig(out, bbox_inches=None)
    plt.close(fig)
    return out


# ---------------------------------------------------------------------------
# Booktabs Tables (Main + Supplementary)
# ---------------------------------------------------------------------------

def write_tables(lock: dict) -> list[pathlib.Path]:
    paths: list[pathlib.Path] = []
    b = lock["baseline_32g"]
    c2 = lock["c2_unseen_generalization"]
    c3 = lock["c3_oom_allocator"]
    c1 = lock["c1_modern_runtime"]
    c4 = lock["c4_internvl"]
    ft = c2["frozen_transfer_analysis"]
    loco = c2["loco_analysis"]

    # tab1_study_matrix.tex
    tab1 = TAB_DIR / "tab1_study_matrix.tex"
    tab1.write_text(
        rf"""\begin{{table*}}[!t]
\centering
\caption{{Unified Execution Matrix Across the Baseline Suite and Path~C Validation on a 32~GiB RTX~4080~SUPER Cloud SKU.}}
\label{{tab:study_matrix}}
\scriptsize
\setlength{{\tabcolsep}}{{1.8pt}}
\begin{{tabular}}{{@{{}}llllrll@{{}}}}
\toprule
Track / Stage & Backbones & Runtime & Clips / Scope & Cells (Runs) & Bottleneck & Outcome / Status \\
\midrule
StreamingBench Replay & OV 0.5B & Legacy \texttt{{4.45}} & 498 avail.\ (4K) + 60 QA (784) & -- (2,495+60) & 4K FIFO / 784 & 4K $p{{=}}0.439$; 784 $-38.27$~MiB \\
Anchor \& Clip-245 Sweep & OV 0.5B, 7B & Legacy \texttt{{4.45}} & Clips 453 + 245 & 21 (21) & VT / CP / QD & Raw 16/16; Cal 16/16 (26.56) \\
Transition Bracket Suite & OV 0.5B, 7B & Legacy \texttt{{4.45}} & 6 held-out schedules & 14 (14) & VT / CP / QD & Raw 13/14; Cal 14/14 (8.27) \\
Interventions \& Latency & OV 0.5B, 7B & Legacy \texttt{{4.45}} & 50 QA $\times$ 2; 5 QA $\times$ 2 $\times$ 12 & 100 + 120 & \texttt{{all}} vs.\ \texttt{{nat.}} & 100/100; 120/120; 7B $p{{=}}0.0010$ \\
Path~C Stage~C2 (Unseen) & OV 0.5B, 7B & Legacy \texttt{{4.45}} & 24 unseen (72) + 2 switches (4) & 76 (152) & VT / CP / QD & Raw 53/72; Cal {c2['cal_stage_acc']}; 2/2 (4/4) \\
Path~C Stage~C3 (OOM) & OV 7B ($F{{=}}16$) & Legacy \texttt{{4.45}} & Clip 245, 16/24~GiB caps & 17 $\times$ 2 (34) & VT/CP/\texttt{{post\_qa}} & {c3['summary']['ok_runs']} OK / {c3['summary']['oom_runs']} OOM (0.00 diff) \\
Path~C Stage~C1 (Runtime) & OV 0.5B, 7B & Modern \texttt{{4.57.1}} & Clip 245, $J{{=}}0$ RoPE & 10 (20) & VT / CP & {c1['summary']['cal_stage_acc']}; Diff {c1['post_hoc_457_lifecycle_diff']['stage_acc']} ({c1['post_hoc_457_lifecycle_diff']['median_abs_err_mib']:.2f}~MiB) \\
Path~C Stage~C4 (Cross-VLM) & IV3 1B, 8B (\texttt{{bf16}}) & Modern \texttt{{4.57.1}} & Clips 453, 245, 408, 227 & 16 (32) & VT / CP & {c4['summary']['raw_stage_acc']}; Diff {c4['post_hoc_457_lifecycle_diff']['stage_acc']} ({c4['post_hoc_457_lifecycle_diff']['median_abs_err_mib']:.2f}~MiB) \\
\bottomrule
\end{{tabular}}
\end{{table*}}
""",
        encoding="utf-8",
    )
    paths.append(tab1)

    # tab2_calibration_mitigations.tex
    anchors = {a["arm"]: a for a in b["merged"]["anchors"]}
    t2_lines = []
    for arm, lbl, pairs in [
        ("native", "Native", 24),
        ("logits16", r"Logits (\texttt{logits16})", 24),
        ("capture", r"Logits + capture", 24),
        ("share_rope", r"Logits + shared RoPE", 1),
        ("all", r"Full stack (\texttt{all})", 1),
    ]:
        a = anchors[arm]
        t2_lines.append(
            f"{lbl} & {a['allocated_mib']:,.2f} & {a['reserved_mib']:,.0f} & {a['allocated_reduction_pct']:.2f}\\% & \\texttt{{{tex_escape(a['stage'])}}} & {pairs} \\\\"
        )
    tab2 = TAB_DIR / "tab2_calibration_mitigations.tex"
    tab2.write_text(
        r"""\begin{table}[!t]
\centering
\caption{Anchor (0.5B, $F{=}16$, $B{=}784$, Clip~453) Memory Reduction Across Cumulative Interventions.}
\label{tab:mitigations}
\scriptsize
\setlength{\tabcolsep}{1.5pt}
\begin{tabular}{@{}lrrr@{\hspace{5pt}}lr@{}}
\toprule
Arm & Alloc. & Res. & Save & Stage & Pairs \\
\midrule
"""
        + "\n".join(t2_lines)
        + r"""
\midrule
\multicolumn{6}{@{}p{0.96\columnwidth}@{}}{\footnotesize Memory in MiB; Pairs = distinct RoPE \texttt{cos}/\texttt{sin} table pairs across 24 layers. Capture and RoPE sharing are evaluated cumulatively atop \texttt{logits16}. Exact 4K parity: 100/100 (50 QA $\times$ 2 scales) and 120/120 (10 deterministic pairs $\times$ 12). Full-stack streaming TTFT: 7B clears both orders ($-211.91$ vs.\ $-198.69$~ms, $p{=}0.0010$), whereas 0.5B fails the two-order rule ($-53.25~[-83.86, +12.65]$ vs.\ $-83.03$~ms, pooled $p{=}0.0024$).} \\
\bottomrule
\end{tabular}
\end{table}
""",
        encoding="utf-8",
    )
    paths.append(tab2)

    # tab_notation_lifetimes.tex (Core notation & pinned 66bc4def tensor-lifetime map)
    tab_not = TAB_DIR / "tab_notation_lifetimes.tex"
    tab_not.write_text(
        r"""\begin{table*}[!t]
\centering
\caption{Core Notation and Pinned Tensor-Lifetime Object Map (Legacy \texttt{4.45.0.dev0}, Revision \texttt{66bc4def}, and \texttt{InternVL3} Differences).}
\label{tab:notation_lifetimes}
\scriptsize
\setlength{\tabcolsep}{1.5pt}
\begin{tabular}{@{}llllL{2.05in}@{}}
\toprule
Symbol / Term & Stage / Eq. & Exact Meaning / PyTorch Object & Shape / Formula & Allocation \& Release \\
\midrule
$W, L, d, d_h, d_{\mathrm{ff}}, V$ & All, Eq.~(1) & Weights, layers, width, head, FFN, vocab & 0.5B/7B: $24/28, 896/3584, 64/128$ & Static; $d_{\mathrm{ff}}{=}4864/18944$, $V{\approx}152\text{K}$ \\
$\kappa = 4 L H_{\mathrm{kv}} d_h$ & All, Eq.~(1) & FP16/BF16 K+V cache bytes per slot & 0.5B: 12,288~B; 7B: 57,344~B & Persistent stream ($c \le p_0{+}B$) \\
$P, J, \rho(s){=}8Ls$ & All, Eq.~(1) & RoPE len ($P_0{=}32768$), copies ($J{\in}\{1,L,0\}$) & Step growth per layer ($J{=}L$) & Static (\texttt{4.45}) vs.\ $J{=}0$ (\texttt{4.57.1}) \\
$25a{+}2a{+}2m_v$ & Vision, Eq.~(3) & \texttt{hidden\_states[0..25]} + res.\ + FFN & $\sigma_{\mathrm{cap}}{=}1 \Rightarrow \max(2a{+}2m_v, 2a)$ & Drops $25a$ tuple; freed at \texttt{v\_out} \\
$28a$ vs.\ $2a$ & Vision, Eq.~(3) & 27-layer tuple + post-norm vs.\ pre-norm & 28 vs.\ $2{\times}(f,729,1152)$ FP16 & Held across ViT until slice \texttt{[-2]} \\
$27a$ vs.\ $a$ & Proj., Eq.~(4) & Unfreed ViT tuple + sliced vs.\ 1 tensor & $\sigma_{\mathrm{cap}}{=}1 \Rightarrow a$ ($27a$ shed) & Freed after 2$\times$2 spatial pool \\
$q, n_{\mathrm{vis}}, \mu_0, \mu_1$ & Prefill, Eq.~(2) & Chunk tokens ($196F$ OV, $256F$ IV3), mask & $\mu_0{=}2q(k{+}1)$, $\mu_1{=}16q\lceil\frac{k{+}1}{8}\rceil$ & $\sigma_{\mathrm{log}}{=}1{\Rightarrow}n_{\mathrm{vis}}{=}1$; \texttt{4.57.1} drops $4qV$ \\
$31{,}744;\; 2r(\dots)$ & Comp., Eq.~(6) & \texttt{max\_pos\_emb}$-1024$; rerotate buffers & $2r(d{+}12d_h{+}3H_{\mathrm{kv}}d_h)$ FP16 & Triggered $\ell{-}1>31744$; per layer \\
\bottomrule
\end{tabular}
\end{table*}
""",
        encoding="utf-8",
    )
    paths.append(tab_not)

    # Expanded Supplementary Table I (adds units, InternViT-300M 24L pixel-shuffle substitutions & full release points)
    supp_s1 = SUPP_DIR / "supp_tab_s1_notation_expanded.tex"
    supp_s1.write_text(
        r"""% Section S1 Expanded Tensor-Lifetime Object Map (Units, Lifecycle Boundaries & InternVL3 Substitutions)
\begin{table*}[!t]
\centering
\caption{Expanded Core Notation, Exact Byte Units, Allocation-Release Boundaries, and \texttt{InternVL3} Vision Substitutions.}
\label{tab:supp_s1_notation}
\scriptsize
\setlength{\tabcolsep}{1.8pt}
\begin{tabular}{@{}lllL{1.85in}L{2.25in}@{}}
\toprule
Symbol & Units & Backbone Value & PyTorch / Transformers Object & Allocation Peak $\to$ Release Point \& \texttt{InternVL3} Delta \\
\midrule
$W$ & Bytes & OV 0.5B/7B; IV3 1B/8B & Deduplicated resident module weights & Static on GPU ($\sigma_{\mathrm{log}}$, $\sigma_{\mathrm{cap}}$ invariant); IV3 untied \texttt{lm\_head} ($\sim 259 / 1{,}037$~MiB) \\
$\kappa = 4LH_{\mathrm{kv}}d_h$ & B/slot & OV: 12,288 / 57,344~B & BF16/FP16 K+V per layer ($2 \times 2LH_{\mathrm{kv}}d_h$) & Retained in $c\le p_0{+}B$; \texttt{4.45} tuple slices allocate temporary extra $\kappa c$ (CP/QP) or $2\kappa c$ (QD) \\
$\rho(s) = 8Ls$ & Bytes & $192s$ (0.5B), $224s$ (7B) & \texttt{int64} \texttt{position\_ids} per layer & Built per step; dropped at forward exit (IV3/OV \texttt{4.57.1} share dynamic cache pos.) \\
$P, J$ & Slots, copies & $P_0{=}32{,}768$; $J{\in}\{1,L,0\}$ & Static \texttt{cos}/\texttt{sin\_cached} buffers ($2{\cdot}2d_h P$) & \texttt{4.45} $J{=}L$ vs.\ \texttt{shared\_rope} $J{=}1$; \texttt{4.57.1} computes dynamic RoPE ($J{=}0$, zero persistent buffer) \\
$x$ & Bytes & $2f{\cdot}3{\cdot}384^2$ (OV); $448^2$ (IV3) & Preprocessed FP16/BF16 chunk pixel tensor & Alloc.\ before ViT; freed on exit of projector forward \\
$a, m_v$ & Bytes/layer & $1.68$~MB, $6.28$~MB ($f{=}1$) & ViT hidden states ($729{\times}1152$) \& FFN ($4304$) & Native holds 25-layer tuple ($25a$) across ViT + projector ($27a$); \texttt{capture\_mode} sheds $25a$, keeping $2a{+}2m_v$ / $a$. IV3 uses 24-layer \texttt{InternViT-300M} ($1025{\times}1024$ patches, BF16) \\
$y, z, t_f$ & Bytes, tok/f & $t_f{=}196$ (OV), $256$ (IV3) & Projected visual embeds ($qd$) vs.\ ViT ($729d$) & OV $2{\times}2$ spatial pool; IV3 $2{\times}2$ \texttt{pixel\_shuffle} ($1024 \to 256$ tokens/frame) + MLP \\
$\mu_0, \mu_1, \mu_{\mathrm{co}}$ & Bytes & $2q(k{+}1)$, $16q\lceil\frac{k+1}{8}\rceil$ & SDPA causal boolean/4D float mask & $\mu_1{+}\mathbf{1}_{\mu_0\ne\mu_1}\mu_0$ during aligned copy peak inside attention; $0$ when $q{=}1$ or $u{=}0$ \\
$\lambda = 6Vn$ & Bytes & OV $V{=}151,936$ & FP16+FP32 visual/QA LM-head logits & $\sigma_{\mathrm{log}}{=}1{\Rightarrow}n_{\mathrm{vis}}{=}1$ removes $6qV$ in OV; \texttt{4.57.1} BF16 LM head omits $4qV$ upcast \\
\bottomrule
\end{tabular}
\end{table*}
""",
        encoding="utf-8",
    )
    paths.append(supp_s1)

    # tab_ablation_suite.tex (Baseline 32G Estimator & FakeTensor Ablations)
    diag = b["diagnostics"]
    sw_d = diag["sweep"]
    ex_d = diag["extra"]
    ft_sa_s = b["faketensor_schedule_aware"]["sweep_summary"]
    ft_sa_e = b["faketensor_schedule_aware"]["extra_summary"]
    tab_abl = TAB_DIR / "tab_ablation_suite.tex"
    tab_abl.write_text(
        rf"""\begin{{table}}[!t]
\centering
\caption{{Retrospective Estimator \& \texttt{{FakeTensor}} Ablation on 32~GiB Suites (Clip~245 Sweep and 6 Transition Schedules).}}
\label{{tab:ablations_32g}}
\scriptsize
\setlength{{\tabcolsep}}{{1.5pt}}
\begin{{tabular}}{{@{{}}l@{{\hspace{{4pt}}}}rrrrrr@{{}}}}
\toprule
& \multicolumn{{3}}{{c}}{{Clip 245 (16 cells)}} & \multicolumn{{3}}{{c}}{{Transition (14 cells)}} \\
\cmidrule(lr){{2-4}}\cmidrule(lr){{5-7}}
Estimator & Stage & Med. & Max. & Stage & Med. & Max. \\
\midrule
\texttt{{FakeTensor}} (1-fwd) & -- & {sw_d['errors']['faketensor'][0]:,.2f} & {sw_d['errors']['faketensor'][1]:,.2f} & -- & {ex_d['errors']['faketensor'][0]:.2f} & {ex_d['errors']['faketensor'][1]:,.2f} \\
\texttt{{FakeTensor}} (sched.\ raw) & {ft_sa_s['raw_stage_acc']} & {ft_sa_s['raw_median_abs_err_mib']:.2f} & {ft_sa_s['raw_max_abs_err_mib']:.2f} & {ft_sa_e['raw_stage_acc']} & {ft_sa_e['raw_median_abs_err_mib']:.2f} & {ft_sa_e['raw_max_abs_err_mib']:.2f} \\
\texttt{{FakeTensor}} (sched.\ cal.) & {ft_sa_s['cal_stage_acc']} & {ft_sa_s['cal_median_abs_err_mib']:.2f} & {ft_sa_s['cal_max_abs_err_mib']:.2f} & {ft_sa_e['cal_stage_acc']} & {ft_sa_e['cal_median_abs_err_mib']:.2f} & {ft_sa_e['cal_max_abs_err_mib']:.2f} \\
$W+\kappa(p_0+B)+\delta_{{\mathrm{{base}}}}$ & -- & {sw_d['errors']['naive'][0]:.2f} & {sw_d['errors']['naive'][1]:,.2f} & -- & {ex_d['errors']['naive'][0]:.2f} & {ex_d['errors']['naive'][1]:.2f} \\
$W+\kappa B+\text{{vis.\ logits}}+\delta$ & -- & {sw_d['errors']['adjusted'][0]:.2f} & {sw_d['errors']['adjusted'][1]:,.2f} & -- & {ex_d['errors']['adjusted'][0]:.2f} & {ex_d['errors']['adjusted'][1]:.2f} \\
Heuristic rule & {sw_d['hits']['rule']}/16 & -- & -- & {ex_d['hits']['rule']}/14 & -- & -- \\
\midrule
Lifetime ($\delta_s=0$, raw) & {sw_d['hits']['raw']}/16 & {sw_d['errors']['raw'][0]:.2f} & {sw_d['errors']['raw'][1]:.2f} & {ex_d['hits']['raw']}/14 & {ex_d['errors']['raw'][0]:.2f} & {ex_d['errors']['raw'][1]:.2f} \\
Lifetime (global {diag['global_offset_mib']:.2f}) & {sw_d['hits']['global']}/16 & {sw_d['errors']['global'][0]:.2f} & {sw_d['errors']['global'][1]:.2f} & {ex_d['hits']['global']}/14 & {ex_d['errors']['global'][0]:.2f} & {ex_d['errors']['global'][1]:.2f} \\
\textbf{{Lifetime (frozen $\delta_s$)}} & \textbf{{{sw_d['hits']['frozen']}/16}} & \textbf{{{sw_d['errors']['frozen'][0]:.2f}}} & \textbf{{{sw_d['errors']['frozen'][1]:.2f}}} & \textbf{{{ex_d['hits']['frozen']}/14}} & \textbf{{{ex_d['errors']['frozen'][0]:.2f}}} & \textbf{{{ex_d['errors']['frozen'][1]:.2f}}} \\
\bottomrule
\end{{tabular}}
\end{{table}}
""",
        encoding="utf-8",
    )
    paths.append(tab_abl)

    # tab3_c2_generalization.tex
    bl = ft["baselines"]
    c2_sb = c2["schedule_blind_ablation"]
    sb_ci = c2_sb["cal_wilson95"]
    cl_cal_t = ft["frozen_transfer_cluster_cal"]
    raw_ci = c2["raw_stage_wilson95"]
    cal_ci = c2["cal_stage_wilson95"]
    loco_ci = loco["loco_stage_wilson95"]
    ft_sa_s = b["faketensor_schedule_aware"]["sweep_summary"]
    ft_sa_e = b["faketensor_schedule_aware"]["extra_summary"]
    c2_unseen = [r for r in c2["rows"] if not r["cell"].startswith("ctrl")]
    ge10 = [r for r in c2_unseen if r.get("cal_margin_mib", 0.0) >= 10.0]
    ge10_hits = sum(1 for r in ge10 if r["cal_pred_stage"] == r["measured_stage"])
    ge10_med = float(np.median([r["cal_abs_err_mib"] for r in ge10]))
    ge10_max = max(r["cal_abs_err_mib"] for r in ge10)
    flips = ft["controlled_schedule_flip_summary"]["rows"]
    flip_errs = [abs(f["cal_pred_mib"] - f["measured_peak_mib"]) for f in flips]
    flip_med = float(np.median(flip_errs))
    flip_max = max(flip_errs)
    # 95% Wilson CI for ge10
    z = 1.959963984540054
    p_ge10 = ge10_hits / len(ge10)
    den = 1 + z*z/len(ge10)
    c_ge10 = (p_ge10 + z*z/(2*len(ge10))) / den
    h_ge10 = z * math.sqrt((p_ge10*(1-p_ge10) + z*z/(4*len(ge10)))/len(ge10)) / den
    mb_rc = c2["margin_bins_raw_on_cal_bins"]
    tab3 = TAB_DIR / "tab3_c2_generalization.tex"
    tab3.write_text(
        rf"""\begin{{table}}[!t]
\centering
\caption{{Path~C Stage~C2 Generalization on 72 Unseen Stratified Cells (24 Held-Out Clips) vs.\ Schedule-Blind \& Prior Baselines.}}
\label{{tab:c2_generalization}}
\scriptsize
\setlength{{\tabcolsep}}{{1.5pt}}
\begin{{tabular}}{{@{{}}llrrr@{{}}}}
\toprule
Method / Cohort & Scope & Stage Acc.\ (95\% CI) & MedAE & MaxAE \\
\midrule
Majority class (stage) & 72 cells & {bl['majority_class']['stage_acc']} (31.0--53.2\%) & -- & -- \\
Heuristic rule (stage) & 72 cells & {bl['heuristic_stage_rule']['stage_acc']} (42.7--65.2\%) & -- & -- \\
Clip-245 lookup & 72 cells & {bl['clip_245_lookup']['stage_acc']} (41.4--63.9\%) & {bl['clip_245_lookup']['median_abs_err_mib']:.2f} & {bl['clip_245_lookup']['max_abs_err_mib']:.2f} \\
$W{{+}}\kappa B{{+}}\text{{vis.}}{{+}}\delta$ (peak) & 72 cells & -- & {bl['weights_kv_visual_logits_offset']['median_abs_err_mib']:.2f} & {bl['weights_kv_visual_logits_offset']['max_abs_err_mib']:.2f} \\
\texttt{{FakeTensor}} (1-fwd) & 72 cells & -- & {bl['faketensor_single_forward']['median_abs_err_mib']:.2f} & {bl['faketensor_single_forward']['max_abs_err_mib']:.2f} \\
Schedule-blind (cal.) & 72 cells & {c2_sb['cal_stage_acc']} ({100*sb_ci[0]:.1f}--{100*sb_ci[1]:.1f}\%) & {c2_sb['cal_median_abs_err_mib']:.2f} & {c2_sb['cal_max_abs_err_mib']:.2f} \\
\midrule
\textbf{{Ours (Raw, $\delta_s{{=}}0$)}} & 72 cells & {c2['raw_stage_acc']} ({100*raw_ci[0]:.1f}--{100*raw_ci[1]:.1f}\%) & {c2['raw_median_abs_err_mib']:.2f} & {c2['raw_max_abs_err_mib']:.2f} \\
\textbf{{Ours (Frozen Cal.)}} & 72 cells & \textbf{{{c2['cal_stage_acc']}}} ({100*cal_ci[0]:.1f}--{100*cal_ci[1]:.1f}\%) & \textbf{{{c2['cal_median_abs_err_mib']:.2f}}} & \textbf{{{c2['cal_max_abs_err_mib']:.2f}}} \\
Ours (equal-clip) & 24 clips & {100*cl_cal_t['mean_clip_stage_acc']:.2f}\% ({100*cl_cal_t['clip_stage_acc_ci95'][0]:.1f}--{100*cl_cal_t['clip_stage_acc_ci95'][1]:.1f}\%) & {cl_cal_t['median_clip_err_mib']:.2f} & -- \\
Ours ($\ge 10$~MiB) & {len(ge10)} cells & \textbf{{{ge10_hits}/{len(ge10)}}} ({100*max(0,c_ge10-h_ge10):.1f}--{100*min(1,c_ge10+h_ge10):.1f}\%) & {ge10_med:.2f}$^\dagger$ & {ge10_max:.2f} \\
Ours (LOCO, within) & 72 cells & {loco['loco_stage_acc']} ({100*loco_ci[0]:.1f}--{100*loco_ci[1]:.1f}\%) & {loco['loco_median_abs_err_mib']:.2f} & {loco['loco_max_abs_err_mib']:.2f} \\
Ours (LOCO, \texttt{{7B/all}}) & 16 cells & \textbf{{16/16}} (80.6--100\%) & \textbf{{{loco['per_cohort']['7b/all']['loco_median_abs_err_mib']:.2f}}} & {loco['per_cohort']['7b/all']['loco_max_abs_err_mib']:.2f} \\
\midrule
2 switches (4 endpts) & 245 / 408 & \textbf{{4/4}} (raw \& cal) & {flip_med:.2f} & {flip_max:.2f} \\
\midrule
\multicolumn{{5}}{{@{{}}p{{0.96\columnwidth}}@{{}}}}{{\footnotesize Errors in MiB. $^\dagger$Common cal.-margin bins (Cal / Raw): $[0,10)=23/30$ ($4.55$) / {mb_rc['[0, 10)']['raw_stage_acc']} ({mb_rc['[0, 10)']['raw_pct']:.1f}\%, {mb_rc['[0, 10)']['raw_median_abs_err_mib']:.2f}); $[10,25)=14/14$ ($10.49$) / {mb_rc['[10, 25)']['raw_stage_acc']}; $[25,50)=5/5$ ($29.28$) / {mb_rc['[25, 50)']['raw_stage_acc']}; $[50,\infty)=23/23$ ($29.71$) / {mb_rc['>= 50']['raw_stage_acc']}. Schedule-blind equal-clip mean acc.: {c2_sb['equal_clip_stage_acc_pct']:.2f}\% vs.\ ours {c2_sb['aware_equal_clip_stage_acc_pct']:.2f}\% (+10.00~pp; paired 6 vs.\ 0, McNemar $p{{=}}{c2_sb['mcnemar_exact_p']:.4f}$). Calibrated schedule-aware \texttt{{FakeTensor}} achieves {ft_sa_s['cal_stage_acc']} ({ft_sa_s['cal_median_abs_err_mib']:.2f}~MiB) in 15.39~s (53,402$\times$) on Clip~245 and {ft_sa_e['cal_stage_acc']} ({ft_sa_e['cal_median_abs_err_mib']:.2f}~MiB) in 15.93~s (45,759$\times$) on Path~B vs.\ $0.288$--$0.348$~ms analytical.}} \\
\bottomrule
\end{{tabular}}
\end{{table}}
""",
        encoding="utf-8",
    )
    paths.append(tab3)

    # tab4_c3_oom_summary.tex
    seen_c3 = {}
    for r in c3["rows"]:
        k = (r["target_capacity_gib"], r["cell"], r["allocator_conf"])
        if k not in seen_c3:
            seen_c3[k] = r
    order_c3 = [
        (16, "245-7b-f16-kv784-all", "784 / all"),
        (16, "245-7b-f16-kv2000-all", "2,000 / all"),
        (16, "245-7b-f16-kv3000-all", "3,000 / all"),
        (16, "245-7b-f16-kv3500-all", "3,500 / all"),
        (16, "245-7b-f16-kv4000-all", "4,000 / all"),
        (16, "245-7b-f16-kv784-native", "784 / native"),
        (24, "245-7b-f16-kv32000-all", "32,000 / all"),
        (24, "245-7b-f16-kv45000-all", "45,000 / all"),
        (24, "245-7b-f16-kv48000-all", "48,000 / all"),
        (24, "245-7b-f16-kv50000-all", "50,000 / all"),
        (24, "245-7b-f16-kv50000-native", "50,000 / native"),
    ]
    c3_lines = []
    for gib, cell_name, lbl in order_c3:
        d = seen_c3[(gib, cell_name, "default")]
        e = seen_c3[(gib, cell_name, "expandable_segments:True")]
        coh = d["cohort"] + ("*" if d.get("in_abstain_res_above_cap") else "")
        d_st = f"OK ({d['peak_reserved_mib']:,.0f})" if d["status"] == "ok" else f"OOM (\\texttt{{{tex_escape(str(d['stage_at_oom']))}}}, {d['peak_reserved_mib']:,.0f}$^\\dagger$)"
        e_st = f"OK ({e['peak_reserved_mib']:,.0f})" if e["status"] == "ok" else f"OOM (\\texttt{{{tex_escape(str(e['stage_at_oom']))}}}, {e['peak_reserved_mib']:,.0f}$^\\dagger$)"
        pool_fit = "$\\le$Pool" if e["peak_reserved_mib"] <= e["target_pool_cap_mib"] and e["status"] == "ok" else "$>$Pool"
        ctx_fit = "$\\le$Usable" if e["peak_reserved_mib"] <= e["effective_usable_cap_mib"] and e["status"] == "ok" else "$>$Usable"
        c3_lines.append(
            f"{gib}~GiB & {lbl} & \\texttt{{{coh}}} & {d['cal_peak_mib']:,.1f} & {d_st} & {e_st} ({e['reserved_to_alloc']:.3f}$\\times$) & {pool_fit} / {ctx_fit} \\\\"
        )
    tab4 = TAB_DIR / "tab4_c3_oom_summary.tex"
    tab4.write_text(
        r"""\begin{table*}[!t]
\centering
\caption{Controlled Capacity-Boundary Trials (Stage~C3, 7B, $F{=}16$, Clip~245): All 11 Distinct Configurations (17 Matched Pairs).}
\label{tab:c3_oom}
\scriptsize
\setlength{\tabcolsep}{2.2pt}
\begin{tabular}{@{}lllrlrl@{}}
\toprule
Target Cap & $B$ / Arm & Cohort & Cal.\ Pred.\ (MiB) & Default Alloc.\ (Stage at OOM, Res.) & \texttt{expandable\_segments} (Res., $r/a$) & Pool vs.\ Ctx-Adj.\ Fit \\
\midrule
"""
        + "\n".join(c3_lines)
        + r"""
\midrule
\multicolumn{7}{@{}p{0.96\textwidth}@{}}{\footnotesize All 11 distinct configs spanning 17 matched pairs (34 runs; 7 repeated configs had 0.00~MiB repeat difference): 1 \texttt{BOTH-OK} (\texttt{kv32000-all}), 8 \texttt{FRAG-RESCUE} across 5 configs (\texttt{784/2K/45K/48K/50K-all}; * marks the 4/4 preregistered \texttt{abstain\_reserved\_above\_cap} pairs), 2 \texttt{NEAR-CAP-OOM} (\texttt{kv3000-all}), and 6 \texttt{EXCEEDS} (12/12 runs OOM). $^\dagger$OOM reserved numbers are censored last-recorded peaks prior to failure; 24~GiB default $r/a$ spans $1.045$--$1.079\times$ ($1.079\times$ passing 32K, $1.045$--$1.063\times$ censored) vs.\ 16~GiB censored $1.015$--$1.019\times$. \texttt{4K-all} expandable logged 16,386~MiB (+2~MiB segment-rounding above 16,384 before OOM). \texttt{set\_per\_process\_memory\_fraction} bounds PyTorch's pool (16,384 / 24,576~MiB) outside the 257.12~MiB CUDA context (standalone usable: 16,126.88 / 24,318.88~MiB).} \\
\bottomrule
\end{tabular}
\end{table*}
""",
        encoding="utf-8",
    )
    paths.append(tab4)

    # tab5_c1_c4_transfer.tex
    c1_s = c1["summary"]
    c4_s = c4["summary"]
    c1_ph = c1["post_hoc_457_lifecycle_diff"]
    c4_ph = c4["post_hoc_457_lifecycle_diff"]
    tab5 = TAB_DIR / "tab5_c1_c4_transfer.tex"
    tab5.write_text(
        rf"""\begin{{table}}[!t]
\centering
\caption{{Modern Runtime (C1) and Cross-VLM (C4) Evaluation on \texttt{{transformers==4.57.1}}: Preregistered Transfer vs.\ Zero-Parameter Post-Hoc Lifecycle Diff.}}
\label{{tab:c1_c4}}
\scriptsize
\setlength{{\tabcolsep}}{{2.0pt}}
\begin{{tabular}}{{@{{}}llrrr@{{}}}}
\toprule
Suite & Protocol & Stage Acc. & MedAE & MaxAE \\
\midrule
C1: OV (10) & Prereg.\ 4.45 Raw & {c1_s['raw_stage_acc']} & {c1_s['raw_median_abs_err_mib']:.2f} & {c1_s['raw_max_abs_err_mib']:.2f} \\
C1: OV (10) & Prereg.\ 4.45 Cal. & {c1_s['cal_stage_acc']} & {c1_s['cal_median_abs_err_mib']:.2f} & {c1_s['cal_max_abs_err_mib']:.2f} \\
\textbf{{C1: OV (10)}} & \textbf{{Post-Hoc Diff ($0$p)}} & \textbf{{{c1_ph['stage_acc']}}} & \textbf{{{c1_ph['median_abs_err_mib']:.2f}}} & {c1_ph['max_abs_err_mib']:.2f} \\
\midrule
C4: IV3 (16) & Prereg.\ Zero-Cal & {c4_s['raw_stage_acc']} & {c4_s['raw_median_abs_err_mib']:.2f} & {c4_s['raw_max_abs_err_mib']:.2f} \\
\textbf{{C4: IV3 (16)}} & \textbf{{Post-Hoc Diff ($0$p)}} & \textbf{{{c4_ph['stage_acc']}}} & \textbf{{{c4_ph['median_abs_err_mib']:.2f}}} & {c4_ph['max_abs_err_mib']:.2f} \\
\midrule
\multicolumn{{5}}{{@{{}}p{{0.96\columnwidth}}@{{}}}}{{\footnotesize Errors in MiB. Zero-parameter retrospective \texttt{{4.57.1}} rescoring subtracts only $-4qV$ (FP32 logit cast in native \texttt{{chunk\_prefill}}) and $-\kappa c$/$-2\kappa c$ (immutable tuple KV duplication replaced by \texttt{{DynamicCache}}). Remaining \texttt{{chunk\_prefill}} residuals at 16K/50K (+131.1 to +696.6~MiB) reflect unmodeled \texttt{{4.57.1}} mask/per-layer concat scaling; \texttt{{8B/784/all}} shifts from 0.19 to 43.45~MiB.}} \\
\bottomrule
\end{{tabular}}
\end{{table}}
""",
        encoding="utf-8",
    )
    paths.append(tab5)

    # -----------------------------------------------------------------------
    # Supplementary Extended Tables
    # -----------------------------------------------------------------------
    # supp_tab_c2_72cells.tex
    supp_c2 = SUPP_DIR / "supp_tab_c2_72cells.tex"
    c2_unseen_rows = [r for r in c2["rows"] if not r["cell"].startswith("ctrl")]
    c2_lines = []
    for r in c2_unseen_rows:
        sat = "Y" if r.get("is_saturated") else "N"
        c2_lines.append(
            f"\\texttt{{{tex_escape(r['cell'])}}} & {sat} & {r['measured_peak_mib']:,.2f} & \\texttt{{{tex_escape(r['measured_stage'])}}} & {r['cal_pred_mib']:,.2f} & \\texttt{{{tex_escape(r['cal_pred_stage'])}}} & {r['cal_abs_err_mib']:.2f} \\\\"
        )
    supp_c2.write_text(
        "% Extended C2 72-cell unseen-clip ledger (Supplementary Material)\n"
        "{\\scriptsize\\setlength{\\tabcolsep}{3pt}\n"
        "\\begin{longtable}{@{}lcrrlrl@{}}\n"
        "\\caption{Complete C2 Unseen-Clip Generalization Ledger (72 Cells Across 24 Held-Out Clips).\\label{tab:supp_c2_72}}\\\\\n"
        "\\toprule\nCell & Sat. & Meas. (MiB) & Meas. Stage & Cal. (MiB) & Cal. Stage & $|\\text{Err}|$ \\\\\n\\midrule\n\\endfirsthead\n"
        "\\multicolumn{7}{c}{\\scshape\\footnotesize Table XI (continued) --- Complete C2 Unseen-Clip Generalization Ledger} \\\\\n"
        "\\toprule\nCell & Sat. & Meas. (MiB) & Meas. Stage & Cal. (MiB) & Cal. Stage & $|\\text{Err}|$ \\\\\n\\midrule\n\\endhead\n"
        + "\n".join(c2_lines)
        + "\n\\bottomrule\n\\end{longtable}}\n",
        encoding="utf-8",
    )
    paths.append(supp_c2)

    # supp_tab_c3_34runs.tex
    supp_c3 = SUPP_DIR / "supp_tab_c3_34runs.tex"
    c3_all_lines = []
    for r in c3["rows"]:
        coh = r["cohort"] + ("*" if r.get("in_abstain_res_above_cap") else "")
        alloc_lbl = "expandable" if r["allocator_conf"].startswith("expandable") else "default"
        c3_all_lines.append(
            f"\\texttt{{{tex_escape(r['run_id'])}}} & {r['target_capacity_gib']}G & \\texttt{{{coh}}} & \\texttt{{{alloc_lbl}}} & {r['status'].upper()} & \\texttt{{{tex_escape(str(r['stage_at_oom'] or '--'))}}} & {r['peak_allocated_mib']:,.2f} & {r['peak_reserved_mib']:,.0f} & {r['reserved_to_alloc']:.3f} \\\\"
        )
    supp_c3.write_text(
        "% Extended C3 34-run OOM & Allocator ledger (Supplementary Material)\n"
        "\\begin{table*}[!t]\n\\centering\n\\caption{Complete 34-Run Stage~C3 OOM and Allocator Trial Matrix (17 Matched Allocator Pairs; \\texttt{expandable} = \\texttt{expandable\\_segments:True}; * marks preregistered 4/4 abstain subset).}\n\\label{tab:supp_c3_34}\n\\scriptsize\n"
        "\\setlength{\\tabcolsep}{2.0pt}\n"
        "\\begin{tabular}{@{}lcllllrrr@{}}\n\\toprule\nRun ID & Cap & Cohort & Allocator & Status & Stage at OOM & Alloc. (MiB) & Res. (MiB) & $r/a$ \\\\\n\\midrule\n"
        + "\n".join(c3_all_lines)
        + "\n\\bottomrule\n\\end{tabular}\n\\end{table*}\n",
        encoding="utf-8",
    )
    paths.append(supp_c3)

    # supp_tab_c1_c4_cells.tex
    supp_c14 = SUPP_DIR / "supp_tab_c1_c4_cells.tex"
    c14_lines = []
    for suite_lbl, ph_rows in (("C1", c1_ph["rows"]), ("C4", c4_ph["rows"])):
        for r in ph_rows:
            cp_res = r["remaining_stage_residuals_meas_minus_adj_mib"]["chunk_prefill"]
            qd_res = r["remaining_stage_residuals_meas_minus_adj_mib"]["qa_decode"]
            c14_lines.append(
                f"{suite_lbl} & \\texttt{{{tex_escape(r['cell'])}}} & {r['measured_peak_mib']:,.2f} & \\texttt{{{tex_escape(r['measured_stage'])}}} & {r['naive_raw_pred_mib']:,.2f} & {r['adj_pred_mib']:,.2f} & \\texttt{{{tex_escape(r['adj_pred_stage'])}}} & {cp_res:+.1f} & {qd_res:+.1f} \\\\"
            )
    supp_c14.write_text(
        "% Extended C1 (10 cells) + C4 (16 cells) ledger (Supplementary Material)\n"
        "\\begin{table*}[!t]\n\\centering\n\\caption{Complete C1 and C4 Per-Cell Measurements vs.\\ Preregistered and Retrospective Zero-Parameter 4.57.1 Lifecycle Rescoring (\\texttt{CP/QD Res.} $= \\text{Meas.} - \\text{Adj.}$, MiB).}\n\\label{tab:supp_c1_c4_26}\n\\scriptsize\n"
        "\\setlength{\\tabcolsep}{3pt}\n\\begin{tabular}{@{}llrlrrlrr@{}}\n\\toprule\nSuite & Cell & Meas. & Stage & Prereg. & Post-Hoc & Adj. Stage & CP Res. & QD Res. \\\\\n\\midrule\n"
        + "\n".join(c14_lines)
        + "\n\\bottomrule\n\\end{tabular}\n\\end{table*}\n",
        encoding="utf-8",
    )
    paths.append(supp_c14)

    # supp_tab_cos_cached.tex
    supp_cos = SUPP_DIR / "supp_tab_cos_cached.tex"
    cos_lines = []
    for fc in c2["cos_cached_forensics"]:
        fm = fc["first_mismatch"]
        cos_lines.append(
            f"\\texttt{{{tex_escape(fc['job_id'])}}} & {fc['mismatch_count']} & {fm['layer']} & {fm['differing_bytes']:,} & {fm['first_diff_coord']} & {fm['abs_diff']:.11f} & {fm['dtype']} & {fc['retry_attempt2_status']} \\\\"
        )
    supp_cos.write_text(
        "% Live cos_cached 1-ULP guard forensics (Supplementary Material)\n"
        "\\begin{table*}[!t]\n\\centering\n\\caption{Fail-Closed \\texttt{cos\\_cached} Guard Forensics Across Stage~C2 (3 of 152 Workers, Attempt~1).}\n\\label{tab:supp_cos_cached}\n\\scriptsize\n"
        "\\setlength{\\tabcolsep}{3pt}\n\\begin{tabular}{@{}lrrrrlrl@{}}\n\\toprule\nWorker & Mismatch Layers & First Layer & Diff Bytes & First Coord & $|\\Delta|$ (1-ULP) & Dtype & Retry \\\\\n\\midrule\n"
        + "\n".join(cos_lines)
        + "\n\\bottomrule\n\\end{tabular}\n\\end{table*}\n",
        encoding="utf-8",
    )
    paths.append(supp_cos)

    # -----------------------------------------------------------------------
    # New Part 2 Main Tables: tab_related_work & tab_controls_timing
    # -----------------------------------------------------------------------
    tab_rw = TAB_DIR / "tab_related_work.tex"
    tab_rw.write_text(
        r"""\begin{table*}[!t]
\centering
\caption{Positioning Against GPU Memory Estimators, Planners, Tracer Dry Runs, and Streaming Video-Language Systems.}
\label{tab:related_work}
\scriptsize
\setlength{\tabcolsep}{1.5pt}
\begin{tabular}{@{}llllll@{}}
\toprule
Work / Baseline & Target Scope & Eviction \& RoPE Growth & Pre-Replay Peak & Winning Stage & Exact Parity Verified \\
\midrule
DNNMem~\cite{gao2020dnnmem}, LLMem~\cite{kim2024llmem}, xMem~\cite{shi2025xmem} & Static train/tune & Fixed DAG only & Yes (graph/CPU) & Not modeled & N/A \\
Checkmate~\cite{jain2020checkmate}, Rockmate~\cite{zhao2023rockmate} & Rematerialization & Fixed DAG only & Budget plan & Not modeled & N/A \\
FlexGen~\cite{sheng2023flexgen}, VLMOpt~\cite{ukarande2026vlmopt} & Tiering / client & Tiered offloading / overlap & Profiled plan & Not modeled & Not tested \\
PyTorch \texttt{FakeTensor} (1-fwd / sched.)~\cite{ansel2024pytorch2} & Submodule tracer & Static miss / 15.39--15.93~s & High error & Partial (11/16, 7/14) & N/A \\
Flash-VStream~\cite{zhang2025flashvstream}, StreamingTOM~\cite{chen2026streamingtom}, HERMES~\cite{zhang2026hermes} & Streaming VLMs & Heuristic / bounded KV & Not modeled & Not modeled & Compressing cache \\
\textbf{This work (Schedule-Aware Lifecycle)} & Streaming VLMs & Explicit FIFO + RoPE / DynCache & $<1$~ms CPU & \textbf{Six-stage model} & \textbf{100/100 + 120/120} \\
\bottomrule
\end{tabular}
\end{table*}
""",
        encoding="utf-8",
    )
    paths.append(tab_rw)

    g0l = b["gate0_logits"]
    lat_t = b["latency_tower"]
    lat_h = b["latency_host"]
    sa_pool = b["session_a"]["latency"]["pooled"]
    sa_ord = b["session_a"]["latency"]["orders"]
    s_nf_ttft = sa_ord["0.5b/native-first/visual"]["stream_ttft_ms"]["delta_ci"][0]
    s_sf_ttft = sa_ord["0.5b/all-first/visual"]["stream_ttft_ms"]["delta_ci"][0]
    l_nf_ttft = sa_ord["7b/native-first/visual"]["stream_ttft_ms"]["delta_ci"][0]
    l_sf_ttft = sa_ord["7b/all-first/visual"]["stream_ttft_ms"]["delta_ci"][0]
    l_nf_qa = sa_ord["7b/native-first/visual"]["qa_ttft_ms"]["delta_ci"][0]
    l_sf_qa = sa_ord["7b/all-first/visual"]["qa_ttft_ms"]["delta_ci"][0]
    l_nf_fps = sa_ord["7b/native-first/replay"]["frames_s"]["delta_ci"][0]
    l_sf_fps = sa_ord["7b/all-first/replay"]["frames_s"]["delta_ci"][0]
    tab_ct = TAB_DIR / "tab_controls_timing.tex"
    tab_ct.write_text(
        rf"""\begin{{table*}}[!t]
\centering
\caption{{Supporting 16~GiB Guarded Controls (Upper) and 32~GiB Alternating-Order Timing Summary (Lower).}}
\label{{tab:controls_timing}}
\scriptsize
\setlength{{\tabcolsep}}{{1.5pt}}
\begin{{tabular}}{{@{{}}llrrl@{{}}}}
\toprule
Cohort / Contrast & Scope / Order & $\Delta$ / Metric & Delta / Medians & 95\% CI / Raw Pairs / $p$ \\
\midrule
\texttt{{split8}} vs.\ \texttt{{base16}} & 5 clips (242 fwds) & $-1,338.72$~MiB & $8.361$~s prefill & Slows prefill ($+0.509$~s, $5/5$ parity) \\
\texttt{{logits16}} vs.\ \texttt{{base16}} & 5 clips (128 fwds) & $-1,875.84$~MiB & $6.501$~s prefill & $-17.20\%$ prefill ($-537.12$ vs.\ \texttt{{split8}}, $25/25$) \\
Capture vs.\ \texttt{{logits16}} & 6 clips (\texttt{{BIT\_EXACT}}) & $-615.09$~MiB & $-620$~MiB res. & $6/6$ exact answer \& cache parity \\
CUDA tower capture & $n{{=}}3$ Base./Cap.-first & Tower (ms) & $+0.47$ / $+0.07$ & Raw $[-0.24, +0.47, +2.93]$ / $[-0.38, +0.07, +0.10]$ \\
Lean TTFT capture & $n{{=}}6$ Base./Cap.-first & Lean TTFT (ms) & $+44.97$ / $+52.29$ & 95\% CI $[-425.5, +229.3]$ / $[-154.3, +120.8]$ \\
\midrule
0.5B Stack vs.\ Nat. & Clip~453 (4K, N/S-first) & Stream TTFT & ${s_nf_ttft:+.2f}$ / ${s_sf_ttft:+.2f}$~ms & Wilcoxon $p{{=}}{sa_pool['0.5b']['stream_ttft_ms']['wilcoxon_p']:.4f}$ (N-first CI $[-83.86,+12.65]$) \\
7B Stack vs.\ Nat. & Clip~453 (4K, N/S-first) & Stream TTFT & ${l_nf_ttft:+.2f}$ / ${l_sf_ttft:+.2f}$~ms & Wilcoxon $p{{=}}{sa_pool['7b']['stream_ttft_ms']['wilcoxon_p']:.4f}$ (both orders pass) \\
7B QA / Throughput & Clip~453 (4K, N/S-first) & QA / fps & ${l_nf_qa:+.3f}$ / ${l_sf_qa:+.3f}$;\; ${l_nf_fps:+.3f}$ / ${l_sf_fps:+.3f}$ & QA $p{{=}}{sa_pool['7b']['qa_ttft_ms']['wilcoxon_p']:.4f}$; fps $+3\%$ ($p{{=}}{sa_pool['7b']['frames_s']['wilcoxon_p']:.4f}$) \\
\midrule
\multicolumn{{5}}{{@{{}}p{{0.96\textwidth}}@{{}}}}{{\footnotesize Lower panel reports marginal medians and median paired differences $\Delta$ ($n{{=}}6$/order, 10,000-resample percentile bootstrap CI, pooled exact two-sided Wilcoxon $p$ across 12 pairs). Upper CUDA tower deltas span $-0.38$ to $+2.93$~ms across individual pairs.}} \\
\bottomrule
\end{{tabular}}
\end{{table*}}
""",
        encoding="utf-8",
    )
    paths.append(tab_ct)

    # -----------------------------------------------------------------------
    # New Part 3 Extended Supplementary Tables (ALL captions ABOVE headers!)
    # -----------------------------------------------------------------------
    base_lock = json.loads((REPO_ROOT / "paper/numbers_lock.json").read_text(encoding="utf-8"))
    b_src = base_lock["sources"]
    cal_offs = b["merged"]["calibration_offsets_mib"]
    diag_b = b["diagnostics"]
    prov = lock["provenance"]
    hw_c3 = prov["gpu_provenance_c3"]
    hw_pb = b["session_a"]["hardware"]
    archive_rows = [
        ("run.zip", "32G parent (Clip 453 cal/anchor, partial 245, probe)", b_src["parent"]["sha256"]),
        ("completion_run.zip", "32G completion (7B/50K retry, 100/100 4K parity)", b_src["completion"]["sha256"]),
        ("path_b_32g_run.zip", "32G Path B (14 schedule cells + 120 timing pairs)", b_src["session_a"]["sha256"] if "session_a" in b_src else "1dee2f08bfb2ba783f6c571ecab01e5915f9b78fcd42ec39048a46212fd42956"),
        ("fifo784-logits-control-5c50piec.zip", "16G control: split8 vs logits16 vs baseline16 (5 clips)", b_src["gate0_logits"]["sha256"]),
        ("siglip-gate0-memory-r05m6y_v.zip", "16G control: encoder capture vs logits (6 clips)", b_src["gate0_capture"]["sha256"]),
        ("siglip-host-453-2rmfqlbt.zip", "16G control: alternating lean TTFT capture (12 pairs)", b_src["latency_host"]["sha256"]),
        ("siglip-latency-453-ahz5re_0.zip", "16G control: alternating CUDA tower capture (n=3/order)", b_src["latency_tower"]["sha256"]),
        ("streamingbench-gate1-4080-20261206T131226569754Z.zip", "StreamingBench 784-slot 60-focal diagnostic", b_src["gate1"]["sha256"]),
        ("HERMES_AutoDL_five_stage_evidence.zip", "StreamingBench 498-video / 2,495-QA prediction CSVs", b_src["prediction_csvs"]["sha256"]),
        ("path_c1_modern_rope.zip", "Path C1: OV 0.5B/7B on transformers==4.57.1 (20 workers)", prov["archive_sha256"]["c1"]),
        ("path_c2_untargeted.zip", "Path C2: 72 unseen + 4 flips + LOCO (152 workers)", prov["archive_sha256"]["c2"]),
        ("path_c3_oom.zip", "Path C3: 16/24 GiB OOM & expandable_segments (34 runs)", prov["archive_sha256"]["c3"]),
        ("path_c4_internvl.zip", "Path C4: InternVL3-1B/8B-hf on 4.57.1 (32 workers)", prov["archive_sha256"]["c4"]),
        ("hermes-path-c-v3-run.ipynb", "Executed AutoDL Path C notebook matching C1--C4", "05755d2e341f1aa3281ec07d5aa22b6d7540c4803b09a757facd557093c146a5"),
    ]
    supp_s2 = SUPP_DIR / "supp_tab_s2_provenance.tex"
    arch_lines = [
        f"\\texttt{{{tex_escape(fn).replace('-', '-\\allowbreak ').replace('\\_', '\\_\\allowbreak ')}}} & {tex_escape(desc)} & \\texttt{{\\scriptsize {sha[:32]}\\allowbreak {sha[32:]}}} \\\\"
        for fn, desc, sha in archive_rows
    ]
    supp_s2.write_text(
        "% Section S2 complete hardware, smoke/pilot, offsets, revisions & 14 SHA-256 ledger\n"
        "\\begin{table*}[!p]\n\\centering\n"
        "\\caption{Complete Hardware, Two-Driver Provenance, Smoke/Pilot Gates, Checkpoints, Frozen Offsets, and 14 Frozen Archive SHA-256 Digests.}\n"
        "\\label{tab:supp_s2_prov}\n\\scriptsize\\setlength{\\tabcolsep}{1.8pt}\n"
        "\\begin{tabular}{@{}L{2.05in}L{1.75in}L{3.10in}@{}}\n\\toprule\nItem / Archive & Scope / Hardware & Verified Value / SHA-256 Digest \\\\\n\\midrule\n"
        f"Host GPU (Cloud SKU) & {hw_c3['product_name']} ({hw_c3['product_architecture']}) & VBIOS \\texttt{{{hw_c3['vbios_version']}}}, PCI \\texttt{{{hw_c3['pci_device_id']}/{hw_c3['pci_subsystem_id']}}}, FB \\texttt{{{hw_c3['fb_memory_total']}}} \\\\\n"
        f"Drivers \\& Visible PyTorch & Parent/Path~C ({hw_c3['driver_version']}); Path~B ({hw_pb['driver'][0]}) & \\texttt{{32,230.81}} MiB ({hw_c3['driver_version']}, CUDA {hw_c3['cuda_version']}/12.8); \\texttt{{32,280.31}} MiB ({hw_pb['driver'][0]}) \\\\\n"
        f"Supporting 16G Control & Operator-reported RTX~4080~SUPER & \\texttt{{split8}}, \\texttt{{logits16}}, capture, tower/lean TTFT (not nvidia-smi verified) \\\\\n"
        f"Runtimes & Pinned (\\texttt{{gate0}}) vs.\\ Modern & \\texttt{{torch 2.10.0+cu128}}, \\texttt{{4.45.0.dev0}} (\\texttt{{66bc4def}}) vs.\\ \\texttt{{4.57.1}}, \\texttt{{torchvision 0.25.0}} \\\\\n"
        "OV Revisions & Hugging Face Checkpoints & \\texttt{llava-onevision-qwen2-0.5b-ov-hf} (\\texttt{{\\scriptsize 74dd0bf867a4cda7950c17663794267c60cf4b40}}); \\texttt{-7b-ov-hf} (\\texttt{{\\scriptsize 0d50680527681998e456c7b78950205bedd8a068}}) \\\\\n"
        "IV3 Revisions & Hugging Face Checkpoints & Resolved from \\texttt{OpenGVLab/InternVL3-\\{1B,8B\\}-hf} default \\texttt{main} snapshot at Dec.\\ 2026 fetch; exact config/tensor metadata archived in \\texttt{path\\_c4\\_internvl.zip} (\\texttt{bfloat16}, SDPA) \\\\\n"
        f"Frozen Offsets (MiB) & Clip 453 (0.5B, $F{{=}}16$, $B{{=}}784$) & VT {cal_offs['vision_tower']:.2f}, PP {cal_offs['projector_pool']:.2f}, CP {cal_offs['chunk_prefill']:.2f}, Comp {cal_offs['compression']:.2f}, QP {cal_offs['qa_prefill']:.2f}, QD {cal_offs['qa_decode']:.2f}, Naive {cal_offs['naive']:.2f}; Global {diag_b['global_offset_mib']:.2f} (median of 30 stage-arm residuals; median of 6 stage medians is 37.525) \\\\\n"
        "C3 OOM Smoke Test & 2,048~MiB pool (1,790.88~MiB usable) & \\texttt{default}: OOM @ 1,792.0 alloc / 1,792.0 res.; \\texttt{expandable}: OOM @ 1,792.0 alloc / 1,800.0 res. (257.12~MiB ctx) \\\\\n"
        "Path~C 7B Pilot & Cell \\texttt{245-7b-f16-kv16000-all} & Decode 61.6~s, replay 40.6~s; 18,309.04~MiB alloc / 19,190.00~MiB res. \\\\\n"
        "\\midrule\n"
        + "\n".join(arch_lines)
        + "\n\\bottomrule\n\\end{tabular}\n\\end{table*}\n",
        encoding="utf-8",
    )
    paths.append(supp_s2)

    # supp_tab_s3_streamingbench.tex
    sb_all = b["streamingbench"]["all"]
    sb_ep = b["streamingbench"]["episodic_memory"]
    g1_ep = base_lock["gate1"]["episodic memory"]
    g1_wk = base_lock["gate1"]["working memory"]
    supp_sb = SUPP_DIR / "supp_tab_s3_streamingbench.tex"
    supp_sb.write_text(
        "% Section S3 StreamingBench 4K replay + 784 focal diagnostic\n"
        "\\begin{table}[!t]\n\\centering\n"
        "\\caption{Matched-Budget StreamingBench 4K Accuracy (Upper) and 784-Slot Small-Cache Diagnostic (Lower).}\n"
        "\\label{tab:supp_sb}\n\\scriptsize\\setlength{\\tabcolsep}{1.1pt}\n"
        "\\begin{tabular}{@{}lrrrrrr@{}}\n\\toprule\n"
        "Subset (4K) & Qs & HERMES & FIFO & $\\Delta$ pp & 95\\% CI & $p$ \\\\\n\\midrule\n"
        f"All Real-Time (498) & {sb_all['questions']:,} & {sb_all['hermes_pct']:.2f}\\% & {sb_all['fifo_pct']:.2f}\\% & {sb_all['delta_pp']:+.2f} & [{sb_all['video_cluster_ci95_pp'][0]:+.2f}, {sb_all['video_cluster_ci95_pp'][1]:+.2f}] & {sb_all['mcnemar_p']:.3f} \\\\\n"
        f"Episodic Memory & {sb_ep['questions']:,} & {sb_ep['hermes_pct']:.2f}\\% & {sb_ep['fifo_pct']:.2f}\\% & {sb_ep['delta_pp']:+.2f} & -- & {sb_ep['mcnemar_p']:.3f} \\\\\n"
        "\\midrule\nDiag. (784) & Qs & F-4K & F-784 & H-784 & Alloc $\\Delta$ & $p$ \\\\\n\\midrule\n"
        f"Episodic (correct) & 30 & {g1_ep['archived_fifo4k_correct']} & {g1_ep['correct']['fifo784']} & {g1_ep['correct']['hermes784']} & {g1_ep['comparisons']['fifo784_minus_fifo4k']['median_paired_peak_allocated_mib']:.2f} & {g1_ep['comparisons']['fifo784_minus_fifo4k']['mcnemar_p']:.3f} \\\\\n"
        f"Working (correct) & 30 & {g1_wk['archived_fifo4k_correct']} & {g1_wk['correct']['fifo784']} & {g1_wk['correct']['hermes784']} & {g1_wk['comparisons']['fifo784_minus_fifo4k']['median_paired_peak_allocated_mib']:.2f} & {g1_wk['comparisons']['fifo784_minus_fifo4k']['mcnemar_p']:.3f} \\\\\n"
        "\\midrule\n"
        "\\multicolumn{7}{@{}p{0.96\\columnwidth}@{}}{\\footnotesize 498 available videos (2,495 Qs: $493{\\times}5 + 5{\\times}6$; missing IDs 316, 332 from 500 Real-Time; 900 total in benchmark). Lower panel $p{=}0.125/0.625$ compare FIFO-784 vs.\\ FIFO-4K; HERMES-784 vs.\\ FIFO-784 episodic $p{=}1.000$.} \\\\\n"
        "\\bottomrule\n\\end{tabular}\n\\end{table}\n",
        encoding="utf-8",
    )
    paths.append(supp_sb)

    # supp_tab_s3_clip245_16cells.tex
    st_abbr = {"chunk_prefill": "CP", "vision_tower": "VT", "qa_decode": "QD", "compression": "Comp", "projector_pool": "PP", "qa_prefill": "QP"}
    sw_lines = []
    for r in b["merged"]["sweep"]:
        arm_s = "N" if r["arm"] == "native" else "S"
        star = "\\textsuperscript{*}" if not r.get("scored", True) else ""
        # runner-up in measured stages
        obs_s = sorted(r["observed_stages_mib"].items(), key=lambda x: -x[1])
        win_s, next_s = st_abbr[obs_s[0][0]], st_abbr[obs_s[1][0]]
        margin_s = obs_s[0][1] - obs_s[1][1]
        kv_lbl = f"{r['kv_budget']//1000}K" if r["kv_budget"] >= 1000 else str(r["kv_budget"])
        sw_lines.append(
            f"{r['model'].upper()} & {r['frames']} & {kv_lbl} & {arm_s}{star} & {r['predicted_peak_MiB']:,.2f} & {r['allocated_mib']:,.2f} & {r['reserved_mib']:,.0f} & {r['signed_error_mib']:+.2f} & {r['error_pct']:.2f} & {r['naive_error_mib']:,.2f} & {r['reserved_to_allocated']:.2f} & {win_s} & {next_s} & {margin_s:,.2f} \\\\"
        )
    supp_sw = SUPP_DIR / "supp_tab_s3_clip245_16cells.tex"
    supp_sw.write_text(
        "% Section S3 complete Clip-245 16-cell ledger\n"
        "\\begin{table*}[!t]\n\\centering\n"
        "\\caption{Complete 16-Cell Held-Out Sweep Ledger on Clip~245 (LLaVA-OneVision, \\texttt{4.45.0.dev0}; $\\Delta{=}\\text{Pred.}-\\text{Alloc.}$; 15-Cell Scored MedAE $23.98$~MiB vs.\\ $26.56$~MiB All-16; \\textsuperscript{*}Unscored Capacity Control).}\n"
        "\\label{tab:supp_clip245}\n\\scriptsize\\setlength{\\tabcolsep}{2.2pt}\n"
        "\\begin{tabular}{@{}lrrlrrrrrrrlrl@{}}\n\\toprule\n"
        "Scale & $F$ & KV & Arm & Pred. & Alloc. & Res. & $\\Delta$ & $|\\Delta|\\,\\%$ & Naive & $r/a$ & Win & Next & Margin \\\\\n\\midrule\n"
        + "\n".join(sw_lines)
        + "\n\\bottomrule\n\\end{tabular}\n\\end{table*}\n",
        encoding="utf-8",
    )
    paths.append(supp_sw)

    # supp_tab_s3_pathb_14cells.tex
    pb_lines = []
    for r in b["session_a"]["rows"]:
        pb_lines.append(
            f"{r['sample']} & {r['model'].upper()} & {r['frames']} & {r['budget']:,} & {r['predicted']:,.2f} & {r['allocated']:,.2f} & {r['reserved']:,.0f} & {r['signed_error_mib']:+.2f} & {r['pct']:.2f} & {r['pred_margin']:.2f} & {r['margin']:.2f} & {st_abbr[r['observed']]} \\\\"
        )
    supp_pb = SUPP_DIR / "supp_tab_s3_pathb_14cells.tex"
    supp_pb.write_text(
        "% Section S3 complete Path B 14-cell ledger\n"
        "\\begin{table*}[!t]\n\\centering\n"
        "\\caption{Complete 14-Cell Path~B Transition-Bracket (12 Rows) and Fixed-Configuration Clip 408 vs.\\ 227 (2 Rows) Ledger (Driver \\texttt{620.73.04}).}\n"
        "\\label{tab:supp_pathb}\n\\scriptsize\\setlength{\\tabcolsep}{2.6pt}\n"
        "\\begin{tabular}{@{}rlrrrrrrrrrl@{}}\n\\toprule\n"
        "Clip & Scale & $F$ & KV & Pred. & Alloc. & Res. & $\\Delta$ & $|\\Delta|\\,\\%$ & Pred. Gap & Obs. Gap & Stage \\\\\n\\midrule\n"
        + "\n".join(pb_lines)
        + "\n\\bottomrule\n\\end{tabular}\n\\end{table*}\n",
        encoding="utf-8",
    )
    paths.append(supp_pb)

    # supp_tab_s3_controls_parity_timing.tex (Tab 4 + Tab 5 + Tab 7 combined cleanly)
    cap_lines = []
    for cb in b["merged"]["capacity_boundaries"]:
        t16 = next(t for t in cb["thresholds"] if t["mib"] == 16384)
        t24 = next(t for t in cb["thresholds"] if t["mib"] == 24576)
        cap_lines.append(
            f"\\texttt{{{tex_escape(cb['cell'])}}} & {cb['allocated_mib']:,.2f} & {cb['reserved_mib']:,.0f} & {'Yes' if t16['allocated_below'] else 'No'} / {'Yes' if t16['reserved_below'] else 'No'} & {'Yes' if t24['allocated_below'] else 'No'} / {'Yes' if t24['reserved_below'] else 'No'} \\\\"
        )
    sa_ord = b["session_a"]["latency"]["orders"]
    t12_rows = []
    metric_specs = [
        ("stream_ttft_ms", "Streaming TTFT (ms)", ".2f"),
        ("qa_ttft_ms", "QA-only TTFT (ms)", ".3f"),
        ("answer_ms", "Answer latency (ms)", ".2f"),
        ("decode_tps", "Decode (tokens/s)", ".3f"),
        ("frames_s", "Frames/s", ".3f"),
        ("answers_s", "Answers/s", ".3f"),
    ]
    for sc in ("0.5b", "7b"):
        for mk, mlbl, fmt in metric_specs:
            cat = "replay" if mk in ("frames_s", "answers_s") else "visual"
            nfirst = sa_ord[f"{sc}/native-first/{cat}"][mk]
            sfirst = sa_ord[f"{sc}/all-first/{cat}"][mk]
            pool = sa_pool[sc][mk]
            d1, l1, h1 = nfirst["delta_ci"]
            d2, l2, h2 = sfirst["delta_ci"]
            t12_rows.append(
                f"{sc.upper()} & {mlbl} & {nfirst['native']:{fmt}} & {nfirst['all']:{fmt}} & {d1:+{fmt}} [{l1:{fmt}}, {h1:{fmt}}] & {sfirst['native']:{fmt}} & {sfirst['all']:{fmt}} & {d2:+{fmt}} [{l2:{fmt}}, {h2:{fmt}}] & {pool['wilcoxon_p']:.4f} \\\\"
            )
    import statistics as _st
    g0l_c = b["gate0_logits"]["comparisons"]
    s_b = g0l_c["split8_minus_baseline16"]["median_across_clips"]
    l_b = g0l_c["logits16_minus_baseline16"]["median_across_clips"]
    l_s = g0l_c["logits16_minus_split8"]["median_across_clips"]
    cap_alloc_med = _st.median(c["candidate_minus_baseline_mib"]["replay_peak_allocated_mib"] for c in b["gate0_capture"]["clips"])
    cap_res_med = _st.median(c["candidate_minus_baseline_mib"]["replay_peak_reserved_mib"] for c in b["gate0_capture"]["clips"])
    tw_hi = b["latency_tower"]["timing_candidate_minus_baseline_ms"]["vision_tower"]["high_ingestion_q1_q4"]
    lh_hi = b["latency_host"]["headline_lean_ttft"]
    tw_bf = sorted(tw_hi["baseline_first"]["pairs"])
    tw_cf = sorted(tw_hi["capture_first"]["pairs"])
    ctrl_lines = [
        f"\\texttt{{split8}} vs.\\ \\texttt{{base16}} & 5 & ${s_b['peak_allocated_change_mib']:+,.2f}$ & ${s_b['peak_reserved_change_mib']:+,.0f}$ & 5/5 \\\\",
        f"\\texttt{{logits16}} vs.\\ \\texttt{{base16}} & 5 & ${l_b['peak_allocated_change_mib']:+,.2f}$ & ${l_b['peak_reserved_change_mib']:+,.0f}$ & 5/5 \\\\",
        f"\\texttt{{logits16}} vs.\\ \\texttt{{split8}} & 5 & ${l_s['peak_allocated_change_mib']:+,.2f}$ & ${l_s['peak_reserved_change_mib']:+,.0f}$ & 5/5 \\\\",
        f"\\texttt{{capture}} vs.\\ \\texttt{{logits16}} & {len(b['gate0_capture']['clips'])} & ${cap_alloc_med:+,.2f}$ & ${cap_res_med:+,.0f}$ & {len(b['gate0_capture']['clips'])}/{len(b['gate0_capture']['clips'])} \\\\",
    ]
    captim_lines = [
        f"CUDA tower & Baseline first & 3 & ${tw_hi['baseline_first']['median']:+.2f}$ & Raw $[{tw_bf[0]:+.2f}, {tw_bf[1]:+.2f}, {tw_bf[2]:+.2f}]$ \\\\",
        f"Lean TTFT & Baseline first & 6 & ${lh_hi['baseline_first']['median_ms']:+.2f}$ & CI $[{lh_hi['baseline_first']['ci95_ms'][0]:+.2f}, {lh_hi['baseline_first']['ci95_ms'][1]:+.2f}]$ \\\\",
        f"CUDA tower & Capture first & 3 & ${tw_hi['capture_first']['median']:+.2f}$ & Raw $[{tw_cf[0]:+.2f}, {tw_cf[1]:+.2f}, {tw_cf[2]:+.2f}]$ \\\\",
        f"Lean TTFT & Capture first & 6 & ${lh_hi['capture_first']['median_ms']:+.2f}$ & CI $[{lh_hi['capture_first']['ci95_ms'][0]:+.2f}, {lh_hi['capture_first']['ci95_ms'][1]:+.2f}]$ \\\\",
    ]
    supp_cpt = SUPP_DIR / "supp_tab_s3_controls_parity_timing.tex"
    supp_cpt.write_text(
        "% Section S3 baseline controls, capacity boundaries, parity, and 12-row alternating timing ledger\n"
        "\\begin{table*}[!t]\n\\centering\n"
        "\\caption{Supporting 16~GiB Guarded Logits/Capture Controls (Upper) and Alternating-Order Capture Timing on Clip~453 (Lower).}\n"
        "\\label{tab:supp_controls_capture}\n\\scriptsize\\setlength{\\tabcolsep}{3pt}\n"
        "\\begin{tabular}{@{}lrrrr@{}}\n\\toprule\nComparison & Clips & $\\Delta$ Alloc.\\ (MiB) & $\\Delta$ Res.\\ (MiB) & Parity \\\\\n\\midrule\n"
        + "\n".join(ctrl_lines)
        + "\n\\midrule\nMetric & Run Order & Pairs & Median (ms) & 95\\% CI / Raw Pairs (ms) \\\\\n\\midrule\n"
        + "\n".join(captim_lines)
        + "\n\\bottomrule\n\\end{tabular}\n\\end{table*}\n\n"
        "\\begin{table*}[!t]\n\\centering\n"
        "\\caption{32~GiB Reference Boundary Crossings (4 Cells) and Exact 4K Greedy Parity (100/100 Across 10 Clips, 50 Questions per Backbone).}\n"
        "\\label{tab:supp_cap_parity}\n\\scriptsize\\setlength{\\tabcolsep}{3pt}\n"
        "\\begin{tabular}{@{}lrrcc@{}}\n\\toprule\nCell & Alloc. (MiB) & Res. (MiB) & Below 16~GiB (Alloc./Res.) & Below 24~GiB (Alloc./Res.) \\\\\n\\midrule\n"
        + "\n".join(cap_lines)
        + "\n\\midrule\n\\multicolumn{5}{@{}l@{}}{\\textbf{4K Greedy Parity:} 0.5B: 50/50 tokens \\& 50/50 choices; 7B: 50/50 \\& 50/50; Total: 100/100 (20/20 trace pairs).} \\\\\n"
        "\\bottomrule\n\\end{tabular}\n\\end{table*}\n\n"
        "\\begin{table*}[!t]\n\\centering\n"
        "\\caption{Complete 12-Row Alternating-Order Full-Stack Timing Matrix on Clip~453 (4K, $F{=}16$; $n{=}6$ Pairs/Order, Pooled Exact Wilcoxon $p$).}\n"
        "\\label{tab:supp_t7_stack}\n\\scriptsize\\setlength{\\tabcolsep}{1.8pt}\n"
        "\\begin{tabular}{@{}llrrrrrrr@{}}\n\\toprule\n"
        "& & \\multicolumn{3}{c}{Native First ($n{=}6$)} & \\multicolumn{3}{c}{Stack First ($n{=}6$)} & \\\\\n"
        "\\cmidrule(lr){3-5}\\cmidrule(lr){6-8}\nScale & Metric & N & S & $\\Delta$ [95\\% CI] & N & S & $\\Delta$ [95\\% CI] & $p$ \\\\\n\\midrule\n"
        + "\n".join(t12_rows)
        + "\n\\bottomrule\n\\end{tabular}\n\\end{table*}\n",
        encoding="utf-8",
    )
    paths.append(supp_cpt)

    # supp_tab_s3_faketensor_30cells.tex (30 cells from results/faketensor_schedule_aware.json)
    ft_sa_json = json.loads((REPO_ROOT / "results/faketensor_schedule_aware.json").read_text(encoding="utf-8"))
    ft_lines = []
    for grp, cells in (("Clip~245", ft_sa_json["sweep"]["cells"]), ("Path~B", ft_sa_json["extra"]["cells"])):
        for r in cells:
            ft_lines.append(
                f"{grp} & \\texttt{{{tex_escape(r['cell'])}}} & {r['measured_allocated_mib']:,.2f} & {r['raw_peak_mib']:,.2f} & {r['raw_abs_err_mib']:.2f} & {r['cal_peak_mib']:,.2f} & {r['cal_abs_err_mib']:.2f} & \\texttt{{{tex_escape(r['cal_stage'])}}} & {r['standalone_memo_ms']/1000.0:.2f} \\\\"
            )
    supp_ft = SUPP_DIR / "supp_tab_s3_faketensor_30cells.tex"
    supp_ft.write_text(
        "% Section S3 complete 30-cell schedule-aware FakeTensor benchmark\n"
        "\\begin{table*}[!t]\n\\centering\n"
        "\\caption{Complete 30-Cell Schedule-Aware CPU \\texttt{FakeTensorMode} Benchmark (\\texttt{torch 2.12.0+cpu}, \\texttt{transformers 5.10.2}; Key: stage/shape/seq/dtype; Memoized 15.39~s [53,402$\\times$] Clip~245, 15.93~s [45,759$\\times$] Path~B).}\n"
        "\\label{tab:supp_faketensor_30}\n\\scriptsize\\setlength{\\tabcolsep}{2.4pt}\n"
        "\\begin{tabular}{@{}llrrrrrrl@{}}\n\\toprule\n"
        "Suite & Cell & Meas. & Raw Pred. & $|\\text{Raw Err}|$ & Cal. Pred. & $|\\text{Cal Err}|$ & Cal. Stage & Memo (s) \\\\\n\\midrule\n"
        + "\n".join(ft_lines)
        + "\n\\bottomrule\n\\end{tabular}\n\\end{table*}\n",
        encoding="utf-8",
    )
    paths.append(supp_ft)

    # supp_tab_c2_summary.tex (5 subarms, saturation split, cluster bootstrap, 4 flips, LOCO per cohort)
    subarm_lines = []
    for k_sub, v_sub in ft["subarms"].items():
        subarm_lines.append(
            f"Subarm: \\texttt{{{tex_escape(k_sub)}}} & {v_sub['n']} & {v_sub['raw_stage_acc']} & {v_sub['raw_median_abs_err_mib']:.2f} & {v_sub['cal_stage_acc']} ([{100*v_sub['cal_wilson95'][0]:.1f}, {100*v_sub['cal_wilson95'][1]:.1f}]\\%) & {v_sub['cal_median_abs_err_mib']:.2f} \\\\"
        )
    sat_split = ft["saturation_split"]
    for k_sat in ("saturated", "unsaturated"):
        v_sat = sat_split[k_sat]
        subarm_lines.append(
            f"Saturation: {k_sat} & {v_sat['n']} & {v_sat['raw_stage_acc']} & {v_sat['raw_median_abs_err_mib']:.2f} & {v_sat['cal_stage_acc']} ([{100*v_sat['cal_wilson95'][0]:.1f}, {100*v_sat['cal_wilson95'][1]:.1f}]\\%) & {v_sat['cal_median_abs_err_mib']:.2f} \\\\"
        )
    for k_loco, v_loco in loco["per_cohort"].items():
        subarm_lines.append(
            f"LOCO cohort: \\texttt{{{tex_escape(k_loco)}}} & {v_loco['cells']} ({v_loco['clips']} clips) & -- & -- & {v_loco['loco_stage_acc']} ([{100*v_loco['loco_stage_wilson95'][0]:.1f}, {100*v_loco['loco_stage_wilson95'][1]:.1f}]\\%) & {v_loco['loco_median_abs_err_mib']:.2f} (max {v_loco['loco_max_abs_err_mib']:.2f}) \\\\"
        )
    cl_cal = ft["frozen_transfer_cluster_cal"]
    cl_raw = ft["frozen_transfer_cluster_raw"]
    raw_mb = ft.get("margin_bins_raw", {})
    raw_own_str = (
        f"Own $[0,10)$: {raw_mb['[0, 10)']['stage_acc']}, $[10,25)$: {raw_mb['[10, 25)']['stage_acc']}, $[25,50)$: {raw_mb['[25, 50)']['stage_acc']}, $\\ge 50$: {raw_mb['>= 50']['stage_acc']}"
        if raw_mb
        else "Own $[0,10)$: 11/21, $[10,25)$: 11/18, $[25,50)$: 9/9, $\\ge 50$: 22/24"
    )
    fd_map = {d["cell"]: d for d in c2["controlled_flip_details"]}
    flip_lines = []
    for f in flips:
        fd = fd_map[f["cell"]]
        cuts = ",".join(str(x) for x in fd["schedule_cutoffs_s"])
        flip_lines.append(
            f"\\texttt{{{tex_escape(f['cell'])}}} & {f['sample']} & \\texttt{{{cuts}}} & {fd['prompt_q']} & {fd['final_chunk_frames']} & {fd['peak_kv_slots']:,} & {f['measured_peak_mib']:,.2f} & \\texttt{{{tex_escape(f['measured_stage'])}}} & {f['raw_pred_mib']:,.2f} ({'OK' if f['raw_hit'] else 'X'}) & {f['cal_pred_mib']:,.2f} ({'OK' if f['cal_hit'] else 'X'}) \\\\"
        )
    supp_c2s = SUPP_DIR / "supp_tab_c2_summary.tex"
    supp_c2s.write_text(
        "% Section S4 Stage C2 Subarms, Saturation, Cluster Bootstrap, LOCO & 4 Causal Flips\n"
        "\\begin{table*}[!t]\n\\centering\n"
        "\\caption{Stage~C2 Subgroup, Saturation, LOCO Per-Cohort, 24-Clip Cluster Bootstrap, and 2 Paired Controlled Schedule-Flip Summary.}\n"
        "\\label{tab:supp_c2_summary}\n\\scriptsize\\setlength{\\tabcolsep}{2.0pt}\n"
        "\\begin{tabular}{@{}llrrL{1.70in}L{1.90in}@{}}\n\\toprule\n"
        "Breakdown Cohort & Scope ($n$) & Raw Acc. & Raw MedAE & Cal./LOCO Acc.\\ (95\\% CI) & MedAE (MiB) \\\\\n\\midrule\n"
        + "\n".join(subarm_lines)
        + f"\n\\midrule\nSchedule-blind ablation (cal.) & 72 cells & -- & -- & {c2_sb['cal_stage_acc']} ([{100*sb_ci[0]:.1f}, {100*sb_ci[1]:.1f}]\\%) & {c2_sb['cal_median_abs_err_mib']:.2f} (equal-clip {c2_sb['equal_clip_stage_acc_pct']:.2f}\\%, $p{{=}}{c2_sb['mcnemar_exact_p']:.4f}$) \\\\"
        + f"\n\\midrule\nMargin Bins: Raw (common vs.\\ own) & 72 cells & {c2['raw_stage_acc']} & {c2['raw_median_abs_err_mib']:.2f} & Common $[0,10)$: {mb_rc['[0, 10)']['raw_stage_acc']} ({mb_rc['[0, 10)']['raw_pct']:.1f}\\%), $\\ge 10$: 42/42 & {raw_own_str} \\\\"
        + f"\n\\midrule\nClip-Clustered (24 clips) & 72 cells & {100*cl_raw['mean_clip_stage_acc']:.2f}\\% & {cl_raw['median_clip_err_mib']:.2f} & {100*cl_cal['mean_clip_stage_acc']:.2f}\\% ([{100*cl_cal['clip_stage_acc_ci95'][0]:.1f}, {100*cl_cal['clip_stage_acc_ci95'][1]:.1f}]\\%) & {cl_cal['median_clip_err_mib']:.2f} ([{cl_cal['clip_err_ci95'][0]:.2f}, {cl_cal['clip_err_ci95'][1]:.2f}]) \\\\\n"
        + "\n\\bottomrule\n\\end{tabular}\n\\par\\smallskip\n"
        "\\setlength{\\tabcolsep}{1.6pt}\n"
        "\\begin{tabular}{@{}lrlrrrlrrl@{}}\n\\toprule\nPaired Switch ($t,Q$; 0.5B/16K/all) & Clip & Cutoffs (s) & $Q$ & $f_{\\text{last}}$ & Peak KV & Meas. & Stage & Raw (Hit) & Cal. (Hit) \\\\\n\\midrule\n"
        + "\n".join(flip_lines)
        + "\n\\bottomrule\n\\end{tabular}\n\\end{table*}\n",
        encoding="utf-8",
    )
    paths.append(supp_c2s)

    return paths


def main() -> None:
    setup_mpl()
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    TAB_DIR.mkdir(parents=True, exist_ok=True)
    SUPP_DIR.mkdir(parents=True, exist_ok=True)

    lock = json.loads(LOCK_PATH.read_text(encoding="utf-8"))
    figs = [
        build_fig1_lifecycle_overview(),
        build_fig2_crossover_mitigations(lock),
        build_fig3_c2_generalization(lock),
        build_fig4_c3_oom_allocator(lock),
        build_fig5_c1_c4_runtime_arch(lock),
        build_supp_fig1_hermes_preflight(lock),
    ]
    tabs = write_tables(lock)
    print(f"Generated {len(figs)} figures and {len(tabs)} tables:")
    for p in [*figs, *tabs]:
        print(" ", p.relative_to(TCSVT_DIR))


if __name__ == "__main__":
    main()
