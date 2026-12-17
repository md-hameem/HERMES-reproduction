"""Generate IEEE TCSVT vector figures, main booktabs tables, and extended supplementary tables."""

from __future__ import annotations

import json
import pathlib
import math

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np

TCSVT_DIR = pathlib.Path(__file__).resolve().parents[1]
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
        "xtick.labelsize": 7.5,
        "ytick.labelsize": 7.5,
        "legend.fontsize": 7.5,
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
    """7.16 x 2.10 in double-col architectural timeline comparing legacy 4.45 vs 4.57.1."""
    fig, ax = plt.subplots(figsize=(7.16, 2.10))
    fig.subplots_adjust(left=0.008, right=0.992, top=0.98, bottom=0.02)
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 40)
    ax.axis("off")

    stages = [
        ("1. Vision\nTower", 0.8, 14.2, C_BLUE, "25a + 2a ViT\n(no vision capture)"),
        ("2. Projector\n& Pool", 16.8, 13.0, C_AMBER, "2x2 grid pool\n$\\rightarrow\\, d_{\\mathrm{model}}$"),
        ("3. Chunk\nPrefill", 31.6, 19.2, C_ORANGE, "4.45: +4qV FP32\n+tuple KV; 4.57:\n-4qV, Dynamic"),
        ("4. KV\nCompress", 52.6, 14.8, C_SKY, "FIFO evict;\n31,744 RoPE reset"),
        ("5. QA\nPrefill", 69.2, 13.0, C_PURPLE, "Prompt + Q\ninto KV"),
        ("6. QA\nDecode", 84.0, 15.0, C_GREEN, "4.45: 3x KV\n4.57: Dyn. Cache"),
    ]

    pers = patches.FancyBboxPatch(
        (0.8, 1.5), 98.2, 6.4, boxstyle="round,pad=0.3",
        facecolor="#F2F2F2", edgecolor=C_GRAY, linewidth=0.9
    )
    ax.add_patch(pers)
    ax.text(
        49.9, 4.7,
        "Persistent State: Weights $W$ + KV Cache ($\\kappa B$) + RoPE Buffers ($(L-1)\\times$ legacy vs. $1\\times$ shared / dynamic)",
        ha="center", va="center", fontsize=7.6, fontweight="bold", color=C_DARK
    )

    ax.annotate(
        "", xy=(1.2, 31.8), xytext=(67.0, 31.8),
        arrowprops=dict(arrowstyle="<->", color=C_GRAY, lw=1.0, ls="--")
    )
    ax.text(
        34.1, 34.4,
        "Per-Chunk Streaming Loop ($F$ frames, $q = 196F / 256F$ tokens, FIFO capacity $B$)",
        ha="center", va="center", fontsize=7.8, color=C_DARK, fontweight="bold"
    )

    ax.annotate(
        "", xy=(69.8, 31.8), xytext=(98.6, 31.8),
        arrowprops=dict(arrowstyle="<->", color=C_DARK, lw=1.0, ls="-")
    )
    ax.text(84.2, 34.4, "Question Answering", ha="center", va="center", fontsize=7.8, color=C_DARK, fontweight="bold")

    for i, (title, x, w, col, desc) in enumerate(stages):
        box = patches.FancyBboxPatch(
            (x, 10.8), w, 18.4, boxstyle="round,pad=0.28",
            facecolor="white", edgecolor=col, linewidth=1.35
        )
        ax.add_patch(box)
        hdr = patches.FancyBboxPatch(
            (x, 23.0), w, 6.2, boxstyle="round,pad=0.22",
            facecolor=col, edgecolor=col, linewidth=0.8
        )
        ax.add_patch(hdr)
        ax.text(x + w / 2, 26.1, title, ha="center", va="center", fontsize=7.7, color="white", fontweight="bold")
        ax.text(x + w / 2, 16.9, desc, ha="center", va="center", fontsize=7.5, color=C_DARK, linespacing=1.18)
        if i < len(stages) - 1:
            nx = stages[i + 1][1]
            ax.annotate(
                "", xy=(nx - 0.15, 20.0), xytext=(x + w + 0.15, 20.0),
                arrowprops=dict(arrowstyle="->", color=C_DARK, lw=1.1, shrinkA=1, shrinkB=1)
            )

    ax.text(
        50, 38.0,
        "Schedule-Aware Tensor-Lifecycle Stages \u2192 Pre-Replay Peak & Stage Prediction \u2192 Interventions & Allocator Guard",
        ha="center", va="center", fontsize=8.5, fontweight="bold", color=C_DARK
    )

    out = FIG_DIR / "fig1_lifecycle_overview.pdf"
    fig.savefig(out, bbox_inches=None)
    plt.close(fig)
    return out


def build_fig2_crossover_mitigations(lock: dict) -> pathlib.Path:
    """3.50 x 2.65 in single-col compact crossover + mitigation reduction on 7B clip 245 (F=16)."""
    sweep = lock["baseline_32g"]["merged"]["sweep"]
    rows_7b_nat = sorted(
        [r for r in sweep if r["model"] == "7b" and r["arm"] == "native"],
        key=lambda x: x["kv_budget"]
    )
    rows_7b_all = sorted(
        [r for r in sweep if r["model"] == "7b" and r["arm"] == "all"],
        key=lambda x: x["kv_budget"]
    )

    fig, ax = plt.subplots(figsize=(3.50, 2.65))
    fig.subplots_adjust(left=0.175, right=0.965, top=0.885, bottom=0.175)
    budgets = [r["kv_budget"] / 1000.0 for r in rows_7b_all]
    x_pos = np.arange(len(budgets))

    vt = [r["stages_MiB"]["vision_tower"] / 1024.0 for r in rows_7b_all]
    cp = [r["stages_MiB"]["chunk_prefill"] / 1024.0 for r in rows_7b_all]
    qd = [r["stages_MiB"]["qa_decode"] / 1024.0 for r in rows_7b_all]
    meas_all = [r["allocated_mib"] / 1024.0 for r in rows_7b_all]
    meas_nat = [r["allocated_mib"] / 1024.0 for r in rows_7b_nat]

    ax.plot(x_pos, meas_nat, color=C_GRAY, ls=":", marker="X", ms=5.2, label="Meas. (Native 4.45)")
    ax.plot(x_pos, vt, color=C_BLUE, ls="--", marker="^", ms=4.4, label="Pred. Vision Tower (All)")
    ax.plot(x_pos, cp, color=C_ORANGE, ls="-.", marker="s", ms=4.4, label="Pred. Chunk Prefill (All)")
    ax.plot(x_pos, qd, color=C_GREEN, ls="-", marker="o", ms=4.4, label="Pred. QA Decode (All)")
    ax.scatter(x_pos, meas_all, color=C_DARK, marker="*", s=58, zorder=6, label="Meas. Peak (All)")

    ax.annotate(
        "CP \u2192 QD crossover\n($B^* = 8.9$K, 4.45)",
        xy=(1.45, 16.70), xytext=(1.88, 14.28),
        arrowprops=dict(arrowstyle="->", color=C_DARK, lw=0.9),
        fontsize=7.5, color=C_DARK,
        bbox=dict(boxstyle="round,pad=0.22", fc="white", ec=C_GRAY, lw=0.6)
    )

    ax.set_xticks(x_pos)
    ax.set_xticklabels(["0.78K", "4K", "16K", "50K"])
    ax.set_xlabel("FIFO KV Budget $B$ (visual slots)", labelpad=4)
    ax.set_ylabel("Peak Allocated Memory (GiB)", labelpad=4)
    ax.set_title("7B (F=16, Clip 245): Bottleneck Shifts & Mitigations", fontsize=8.5, fontweight="bold", pad=6)
    ax.set_ylim(14.0, 26.3)
    ax.grid(axis="y", linestyle=":", alpha=0.45)
    ax.legend(loc="upper left", frameon=True, framealpha=0.95, fontsize=7.5, handlelength=1.8, borderpad=0.3)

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
    mb = ft["margin_bins_cal"]
    raw_mb = ft["margin_bins_raw"]
    cal_pcts, raw_pcts = [], []
    labels = ["[0,10)", "[10,25)", "[25,50)", "$\\geq 50$"]
    for b in bins_order:
        h, n = map(int, mb[b]["stage_acc"].split("/"))
        cal_pcts.append(100.0 * h / n)
        rh, rn = map(int, raw_mb[b]["stage_acc"].split("/"))
        raw_pcts.append(100.0 * rh / rn)

    xb = np.arange(len(bins_order))
    w = 0.36
    ax2.bar(xb - w / 2, raw_pcts, w, color=C_LIGHT, edgecolor=C_GRAY, hatch="///", label="Raw (53/72)")
    bars_c = ax2.bar(xb + w / 2, cal_pcts, w, color=C_BLUE, edgecolor=C_DARK, label="Cal. (65/72)")
    for i, bar in enumerate(bars_c):
        ax2.text(
            bar.get_x() + bar.get_width() / 2, bar.get_height() + 2.5,
            f"{cal_pcts[i]:.0f}%", ha="center", va="bottom", fontsize=7.5, fontweight="bold", color=C_DARK
        )
    ax2.axhline(54.2, color=C_ORANGE, ls="--", lw=1.0, label="Best base (54.2%)")
    ax2.set_xticks(xb)
    ax2.set_xticklabels(labels, fontsize=7.5)
    ax2.set_yticks([0, 25, 50, 75, 100])
    ax2.set_ylim(0, 162)
    ax2.set_xlim(-0.55, 3.60)
    ax2.set_xlabel("Pred. Margin Bin (MiB)", labelpad=4)
    ax2.set_ylabel("Stage Accuracy (%)", labelpad=4)
    ax2.set_title("(b) Margin Split (42/42 $\\geq 10$ MiB)", fontsize=8.5, fontweight="bold", pad=6)
    ax2.grid(axis="y", linestyle=":", alpha=0.4)
    ax2.legend(loc="upper center", frameon=True, framealpha=0.95, fontsize=7.1, handlelength=1.2, ncol=2, borderpad=0.22, columnspacing=0.5)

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
    ax3.set_title("(c) Schedule-Only Flips (4/4)", fontsize=8.5, fontweight="bold", pad=6)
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
        b_def = ax.bar(x, def_res, w, color=C_ORANGE, edgecolor=C_DARK)
        b_exp = ax.bar(x + w, exp_res, w, color=C_GREEN, edgecolor=C_DARK)

        for i in range(len(cells)):
            if not def_ok[i]:
                ax.text(
                    x[i], def_res[i] + 0.08, "OOM", ha="center", va="bottom",
                    fontsize=7.5, color=C_ORANGE, fontweight="bold", rotation=90
                )
            else:
                ax.text(
                    x[i], def_res[i] + 0.08, "OK", ha="center", va="bottom",
                    fontsize=7.5, color=C_DARK, fontweight="bold"
                )
            if not exp_ok[i]:
                ax.text(
                    x[i] + w, exp_res[i] + 0.08, "OOM", ha="center", va="bottom",
                    fontsize=7.5, color=C_ORANGE, fontweight="bold", rotation=90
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
        ax.set_xlabel("KV Budget & Arm", labelpad=4)
        ax.set_ylabel("Memory (GiB)", labelpad=4)
        ax.set_title(title, fontsize=8.5, fontweight="bold", pad=6)
        ax.grid(axis="y", linestyle=":", alpha=0.4)

    fig.legend(
        legend_handles,
        [
            "Cal. Alloc. Pred.",
            "Default Alloc. (Res.)",
            "Expandable Seg. (Res.)",
            "Pool cap (16 / 24 GiB)",
            "Ctx-adj. standalone usable (-257 MiB)",
        ],
        loc="upper center", bbox_to_anchor=(0.51, 0.99), ncol=3,
        frameon=True, framealpha=0.95, fontsize=7.5, handlelength=1.5, columnspacing=1.1, borderpad=0.3
    )
    out = FIG_DIR / "fig4_c3_oom_allocator.pdf"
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
    ax1.bar(x + w / 2, post_err, w, color=C_BLUE, edgecolor=C_DARK, label="Post-hoc 4.57.1 Diff (-4qV, -2\u03baB)")
    for i in range(len(selected)):
        ax1.text(x[i] - w / 2, naive_err[i] + 75, f"{naive_err[i]:.0f}", ha="center", va="bottom", fontsize=7.5, color=C_GRAY)
        ax1.text(x[i] + w / 2, post_err[i] + 75, f"{post_err[i]:.0f}", ha="center", va="bottom", fontsize=7.5, color=C_DARK, fontweight="bold")
    ax1.set_xticks(x)
    ax1.set_xticklabels([lbl for lbl, _ in selected], fontsize=7.5)
    ax1.set_ylim(0, 6100)
    ax1.set_xlabel("Representative Cross-Runtime / Architecture Cells", labelpad=4)
    ax1.set_ylabel("Peak Error |Pred \u2212 Meas| (MiB)", labelpad=4)
    ax1.set_title("(a) Exact Runtime Diffs Explain 4.57.1 Shift", fontsize=8.5, fontweight="bold", pad=6)
    ax1.grid(axis="y", linestyle=":", alpha=0.4)
    ax1.legend(loc="upper left", frameon=True, framealpha=0.95, fontsize=7.5, handlelength=1.4, borderpad=0.3)

    meas_c4 = [r["measured_peak_mib"] / 1024.0 for r in c4_ph]
    raw_c4 = [r["naive_raw_pred_mib"] / 1024.0 for r in c4_ph]
    adj_c4 = [r["adj_pred_mib"] / 1024.0 for r in c4_ph]

    ax2.plot([1.5, 25.0], [1.5, 25.0], color=C_DARK, ls="--", lw=0.9, label="y = x")
    ax2.scatter(meas_c4, raw_c4, c=C_ORANGE, marker="s", s=26, alpha=0.88, label="Zero-Cal (14/16, 115 MiB)")
    ax2.scatter(meas_c4, adj_c4, c=C_GREEN, marker="o", s=26, edgecolors=C_DARK, linewidths=0.4, label="4.57.1 Diff (16/16)")
    ax2.set_xlim(1.5, 25.0)
    ax2.set_ylim(1.5, 25.0)
    ax2.set_xlabel("Measured Peak (GiB)", labelpad=4)
    ax2.set_ylabel("Predicted Peak (GiB)", labelpad=4)
    ax2.set_title("(b) C4 InternVL3-1B/8B-hf (16 Cells, 4.57.1)", fontsize=8.5, fontweight="bold", pad=6)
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
        r"""\begin{table*}[!t]
\centering
\caption{Unified Execution Matrix Across the Baseline Suite and Path~C Validation on a 32~GiB RTX~4080~SUPER Cloud SKU.}
\label{tab:study_matrix}
\scriptsize
\setlength{\tabcolsep}{4pt}
\begin{tabular}{@{}llllrll@{}}
\toprule
Track / Stage & Backbones & Runtime & Clips / Scope & Cells (Runs) & Bottleneck Span & Outcome / Status \\
\midrule
StreamingBench Replay & OneVision 0.5B & \texttt{4.45.0.dev0} & 498 videos, 2,495 QA & -- (2,495 QA) & FIFO-784 parity & $p=0.439$ (95.71\% agree) \\
Anchor \& Clip-245 Sweep & OneVision 0.5B, 7B & \texttt{4.45.0.dev0} & Clips 453 + 245 & 21 (21) & VT / CP / QD & Raw 16/16; Cal 16/16 \\
Transition Bracket Suite & OneVision 0.5B, 7B & \texttt{4.45.0.dev0} & 6 held-out schedules & 14 (14) & VT / CP / QD & Raw 13/14; Cal 14/14 \\
Interventions \& Latency & OneVision 0.5B, 7B & \texttt{4.45.0.dev0} & 50 QA @ 4K; 5 QA $\times$ 12 & 120 parity pairs & \texttt{all} vs.\ \texttt{native} & 100/100 + 120/120 parity \\
Path~C Stage~C2 (Unseen) & OneVision 0.5B, 7B & \texttt{4.45.0.dev0} & 24 unseen + 2 causal pairs & 76 (152) & VT / CP / QD & Cal 65/72; Flips 4/4 \\
Path~C Stage~C3 (OOM) & OneVision 7B ($F{=}16$) & \texttt{4.45.0.dev0} & Clip 245, 16/24~GiB caps & 17 cfg $\times$ 2 alloc (34) & VT / CP / \texttt{post\_qa} & 10 OK / 24 OOM (0.00 diff) \\
Path~C Stage~C1 (Runtime) & OneVision 0.5B, 7B & \texttt{4.57.1} & Clip 245, $J{=}0$ RoPE & 10 (20) & VT / CP & Naive 7/10; Diff 10/10 \\
Path~C Stage~C4 (Cross-VLM) & InternVL3 1B, 8B (\texttt{bf16}) & \texttt{4.57.1} & Clips 453, 245, 408, 227 & 16 (32) & VT / CP & Zero-cal 14/16; Diff 16/16 \\
\bottomrule
\end{tabular}
\end{table*}
""",
        encoding="utf-8",
    )
    paths.append(tab1)

    # tab2_calibration_mitigations.tex
    anchors = {a["arm"]: a for a in b["merged"]["anchors"]}
    t2_lines = []
    for arm, lbl in [
        ("native", "Native baseline"),
        ("logits16", "\\texttt{logits16} (FP16 visual logits)"),
        ("capture", r"\texttt{capture\_mode} (1-layer ViT)"),
        ("share_rope", r"\texttt{shared\_rope} (24L->1 buffer)"),
        ("all", "\\texttt{all} combined"),
    ]:
        a = anchors[arm]
        t2_lines.append(
            f"{lbl} & {a['allocated_mib']:,.2f} & {a['reserved_mib']:,.0f} & {a['allocated_reduction_pct']:.2f}\\% & \\texttt{{{tex_escape(a['stage'])}}} \\\\"
        )
    tab2 = TAB_DIR / "tab2_calibration_mitigations.tex"
    tab2.write_text(
        r"""\begin{table}[!t]
\centering
\caption{Anchor (0.5B, $F{=}16$, $B{=}784$, Clip~453) Memory Reduction Across Orthogonal Interventions.}
\label{tab:mitigations}
\scriptsize
\setlength{\tabcolsep}{4pt}
\begin{tabular}{@{}lrrrl@{}}
\toprule
Arm & Alloc.\ (MiB) & Res.\ (MiB) & Reduction & Peak Stage \\
\midrule
"""
        + "\n".join(t2_lines)
        + r"""
\midrule
\multicolumn{5}{@{}p{0.96\linewidth}@{}}{\footnotesize Parity: 100/100 exact greedy match (50 QA @ 4K, 0.5B/7B) and 120/120 across 10 pairs $\times$ 12 repeats. Host stream TTFT delta (12 pooled pairs): $-68.64$~ms at 0.5B ($p=0.0024$) and $-211.91$~ms at 7B ($p=0.0010$).} \\
\bottomrule
\end{tabular}
\end{table}
""",
        encoding="utf-8",
    )
    paths.append(tab2)

    # tab3_c2_generalization.tex
    bl = ft["baselines"]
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
    tab3 = TAB_DIR / "tab3_c2_generalization.tex"
    tab3.write_text(
        rf"""\begin{{table}}[!t]
\centering
\caption{{Path~C Stage~C2 Generalization on 72 Unseen Stratified Cells (24 New Clips) vs.\ Preregistered Baselines.}}
\label{{tab:c2_generalization}}
\scriptsize
\setlength{{\tabcolsep}}{{3.5pt}}
\begin{{tabular}}{{@{{}}llrrr@{{}}}}
\toprule
Method / Cohort & Scope ($n$) & Stage Acc.\ (95\% CI) & MedAE (MiB) & MaxAE (MiB) \\
\midrule
Majority class & 72 unseen & {bl['majority_class']['stage_acc']} (31.0--53.2\%) & -- & -- \\
Heuristic stage rule & 72 unseen & {bl['heuristic_stage_rule']['stage_acc']} (42.7--65.2\%) & -- & -- \\
Clip-245 lookup rule & 72 unseen & {bl['clip_245_lookup']['stage_acc']} (41.4--63.9\%) & {bl['clip_245_lookup']['median_abs_err_mib']:.2f} & {bl['clip_245_lookup']['max_abs_err_mib']:.2f} \\
$W{{+}}\kappa B{{+}}\text{{vis.\ logits}}{{+}}\delta$ & 72 unseen & -- & {bl['weights_kv_visual_logits_offset']['median_abs_err_mib']:.2f} & {bl['weights_kv_visual_logits_offset']['max_abs_err_mib']:.2f} \\
\texttt{{FakeTensor}} (1-fwd) & 72 unseen & -- & {bl['faketensor_single_forward']['median_abs_err_mib']:.2f} & {bl['faketensor_single_forward']['max_abs_err_mib']:.2f} \\
\midrule
\textbf{{Ours (Raw, $\delta_s{{=}}0$)}} & 72 unseen & {c2['raw_stage_acc']} ({100*raw_ci[0]:.1f}--{100*raw_ci[1]:.1f}\%) & {c2['raw_median_abs_err_mib']:.2f} & {c2['raw_max_abs_err_mib']:.2f} \\
\textbf{{Ours (Frozen Cal.)}} & 72 unseen & \textbf{{{c2['cal_stage_acc']}}} ({100*cal_ci[0]:.1f}--{100*cal_ci[1]:.1f}\%) & \textbf{{{c2['cal_median_abs_err_mib']:.2f}}} & \textbf{{{c2['cal_max_abs_err_mib']:.2f}}} \\
Ours (Margin $\ge 10$~MiB) & {len(ge10)} unseen & \textbf{{{ge10_hits}/{len(ge10)}}} ({100*max(0,c_ge10-h_ge10):.1f}--{100*min(1,c_ge10+h_ge10):.1f}\%) & {ge10_med:.2f}$^\dagger$ & {ge10_max:.2f} \\
Ours (LOCO, overall) & 72 unseen & {loco['loco_stage_acc']} ({100*loco_ci[0]:.1f}--{100*loco_ci[1]:.1f}\%) & {loco['loco_median_abs_err_mib']:.2f} & {loco['loco_max_abs_err_mib']:.2f} \\
Ours (LOCO, \texttt{{7B/all}}) & 16 unseen & \textbf{{16/16}} (80.6--100\%) & \textbf{{{loco['per_cohort']['7b/all']['loco_median_abs_err_mib']:.2f}}} & {loco['per_cohort']['7b/all']['loco_max_abs_err_mib']:.2f} \\
\midrule
Schedule-only flips & 4 (245/408) & \textbf{{4/4}} (raw \& cal) & {flip_med:.2f} & {flip_max:.2f} \\
\midrule
\multicolumn{{5}}{{@{{}}p{{0.96\linewidth}}@{{}}}}{{\footnotesize $^\dagger$Margin bin MedAEs (Cal): $[0,10)$~MiB $=4.55$ (23/30), $[10,25)=10.49$ (14/14), $[25,50)=29.28$ (5/5), $\ge 50=29.71$ (23/23). Clip-clustered cal.\ mean acc.\ $86.67\%$, median err.\ $7.27$~MiB. On Clip-245/Extra 32G suites, calibrated schedule-aware \texttt{{FakeTensor}} achieves {ft_sa_s['cal_stage_acc']} ({ft_sa_s['cal_median_abs_err_mib']:.2f}~MiB) and {ft_sa_e['cal_stage_acc']} ({ft_sa_e['cal_median_abs_err_mib']:.2f}~MiB) at $\sim 15.4$--$15.9$~s vs.\ $0.29$--$0.35$~ms analytical.}} \\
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
        d_st = f"OK ({d['peak_reserved_mib']:,.0f})" if d["status"] == "ok" else f"OOM (\\texttt{{{tex_escape(str(d['stage_at_oom']))}}})"
        e_st = f"OK ({e['peak_reserved_mib']:,.0f})" if e["status"] == "ok" else f"OOM (\\texttt{{{tex_escape(str(e['stage_at_oom']))}}})"
        pool_fit = "$\\le$Pool" if e["peak_reserved_mib"] <= e["target_pool_cap_mib"] and e["status"] == "ok" else "$>$Pool"
        ctx_fit = "$\\le$Usable" if e["peak_reserved_mib"] <= e["effective_usable_cap_mib"] and e["status"] == "ok" else "$>$Usable"
        c3_lines.append(
            f"{gib}~GiB & {lbl} & {d['cal_peak_mib']:,.1f} & {d_st} & {e_st} ({e['reserved_to_alloc']:.3f}$\\times$) & {pool_fit} / {ctx_fit} \\\\"
        )
    tab4 = TAB_DIR / "tab4_c3_oom_summary.tex"
    tab4.write_text(
        r"""\begin{table*}[!t]
\centering
\caption{Controlled Capacity-Boundary Trials (Stage~C3, 7B, $F{=}16$, Clip~245): Allocator Fragmentation vs.\ CUDA Context Caveat.}
\label{tab:c3_oom}
\scriptsize
\setlength{\tabcolsep}{4pt}
\begin{tabular}{@{}lllrrl@{}}
\toprule
Target Cap & $B$ / Arm & Cal.\ Pred.\ (MiB) & Default Alloc.\ (Stage at OOM) & \texttt{expandable\_segments} (Res., $r/a$) & Pool vs.\ Ctx-Adj.\ Fit \\
\midrule
"""
        + "\n".join(c3_lines)
        + r"""
\midrule
\multicolumn{6}{@{}p{0.96\linewidth}@{}}{\footnotesize \texttt{set\_per\_process\_memory\_fraction} bounds PyTorch's caching pool at 16,384 / 24,576~MiB while the 257.12~MiB CUDA driver context resides outside it (standalone usable cap: 16,126.88 / 24,318.88~MiB). Hence \texttt{kv50000-all} (24,556~MiB res.) clears the 24,576~MiB pool cap, whereas \texttt{kv48000-all} (24,188~MiB res.) clears the standalone context-adjusted 24~GiB ceiling. Repeated boundary pairs ($n{=}8$) varied by 0.00~MiB.} \\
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
\setlength{{\tabcolsep}}{{3.5pt}}
\begin{{tabular}}{{@{{}}llrrr@{{}}}}
\toprule
Suite & Protocol & Stage Acc. & MedAE & MaxAE \\
\midrule
C1: OneVision (10 cells) & Prereg.\ 4.45 Raw & {c1_s['raw_stage_acc']} & {c1_s['raw_median_abs_err_mib']:.2f} & {c1_s['raw_max_abs_err_mib']:.2f} \\
C1: OneVision (10 cells) & Prereg.\ 4.45 Cal. & {c1_s['cal_stage_acc']} & {c1_s['cal_median_abs_err_mib']:.2f} & {c1_s['cal_max_abs_err_mib']:.2f} \\
\textbf{{C1: OneVision (10 cells)}} & \textbf{{Post-Hoc 4.57 Diff ($0$ param)}} & \textbf{{{c1_ph['stage_acc']}}} & \textbf{{{c1_ph['median_abs_err_mib']:.2f}}} & {c1_ph['max_abs_err_mib']:.2f} \\
\midrule
C4: InternVL3 (16 cells) & Prereg.\ Zero-Cal & {c4_s['raw_stage_acc']} & {c4_s['raw_median_abs_err_mib']:.2f} & {c4_s['raw_max_abs_err_mib']:.2f} \\
\textbf{{C4: InternVL3 (16 cells)}} & \textbf{{Post-Hoc 4.57 Diff ($0$ param)}} & \textbf{{{c4_ph['stage_acc']}}} & \textbf{{{c4_ph['median_abs_err_mib']:.2f}}} & {c4_ph['max_abs_err_mib']:.2f} \\
\midrule
\multicolumn{{5}}{{@{{}}p{{0.96\linewidth}}@{{}}}}{{\footnotesize Post-hoc diff removes only $-4qV$ (FP32 logit cast in native \texttt{{chunk\_prefill}}) and $-\kappa B$/$-2\kappa B$ (immutable tuple KV duplication replaced by \texttt{{DynamicCache}}). Remaining \texttt{{chunk\_prefill}} residuals at 16K/50K (+131.1 to +696.6~MiB) reflect unmodeled \texttt{{4.57.1}} mask/per-layer concat scaling.}} \\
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
        "\\begin{longtable}{@{}lcrrlrl@{}}\n"
        "\\caption{Complete C2 Unseen-Clip Generalization Ledger (72 Cells Across 24 Held-Out Clips).}\\\\\n"
        "\\toprule\nCell & Sat. & Meas. (MiB) & Meas. Stage & Cal. (MiB) & Cal. Stage & $|\\text{Err}|$ \\\\\n\\midrule\n\\endfirsthead\n"
        "\\toprule\nCell & Sat. & Meas. (MiB) & Meas. Stage & Cal. (MiB) & Cal. Stage & $|\\text{Err}|$ \\\\\n\\midrule\n\\endhead\n"
        + "\n".join(c2_lines)
        + "\n\\bottomrule\n\\end{longtable}\n",
        encoding="utf-8",
    )
    paths.append(supp_c2)

    # supp_tab_c3_34runs.tex
    supp_c3 = SUPP_DIR / "supp_tab_c3_34runs.tex"
    c3_all_lines = []
    for r in c3["rows"]:
        c3_all_lines.append(
            f"\\texttt{{{tex_escape(r['run_id'])}}} & {r['target_capacity_gib']}G & \\texttt{{{tex_escape(r['allocator_conf'])}}} & {r['status'].upper()} & \\texttt{{{tex_escape(str(r['stage_at_oom'] or '--'))}}} & {r['peak_allocated_mib']:,.2f} & {r['peak_reserved_mib']:,.0f} & {r['reserved_to_alloc']:.3f} \\\\"
        )
    supp_c3.write_text(
        "% Extended C3 34-run OOM & Allocator ledger (Supplementary Material)\n"
        "\\begin{table*}[!t]\n\\centering\n\\caption{Complete 34-Run Stage~C3 OOM and Allocator Trial Matrix.}\n\\scriptsize\n"
        "\\begin{tabular}{@{}lclllrrr@{}}\n\\toprule\nRun ID & Cap & Allocator & Status & Stage at OOM & Alloc. (MiB) & Res. (MiB) & $r/a$ \\\\\n\\midrule\n"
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
        "\\begin{table*}[!t]\n\\centering\n\\caption{Complete C1 and C4 Per-Cell Measurements vs.\\ Preregistered and Post-Hoc 4.57.1 Lifecycle Predictions.}\n\\scriptsize\n"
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
        "\\begin{table}[!t]\n\\centering\n\\caption{Fail-Closed \\texttt{cos\\_cached} Guard Forensics Across Stage~C2 (2 of 152 Workers).}\n\\scriptsize\n"
        "\\setlength{\\tabcolsep}{3pt}\n\\begin{tabular}{@{}lrrrrlrl@{}}\n\\toprule\nWorker & Mismatch Layers & First Layer & Diff Bytes & First Coord & $|\\Delta|$ (1-ULP) & Dtype & Retry \\\\\n\\midrule\n"
        + "\n".join(cos_lines)
        + "\n\\bottomrule\n\\end{tabular}\n\\end{table}\n",
        encoding="utf-8",
    )
    paths.append(supp_cos)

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
    ]
    tabs = write_tables(lock)
    print(f"Generated {len(figs)} figures and {len(tabs)} tables:")
    for p in [*figs, *tabs]:
        print(" ", p.relative_to(TCSVT_DIR))


if __name__ == "__main__":
    main()
