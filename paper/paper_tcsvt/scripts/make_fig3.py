"""Rebuild IEEE TCSVT Figure 3 (C2 72-Cell Signed Errors, Margin Bins & Paired Switches)."""

from __future__ import annotations

import json
import pathlib
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

SCRIPTS_DIR = pathlib.Path(__file__).resolve().parent
TCSVT_DIR = SCRIPTS_DIR.parent
sys.path.insert(0, str(SCRIPTS_DIR))

from tcsvt_plot_style import (
    CHARCOAL,
    GRID_GRAY,
    PLUM,
    SAGE_TEAL,
    SLATE_BLUE,
    SLATE_GRAY,
    SOFT_BLUE,
    TERRACOTTA,
    setup_tcsvt_mpl,
    style_axes,
    subtle_legend,
    hatch_bar,
)

LOCK_PATH = TCSVT_DIR / "path_c_numbers_lock.json"
OUT_PDF = TCSVT_DIR / "figures/fig3_c2_generalization.pdf"

STAGE_STYLE = {
    "vision_tower": (SLATE_BLUE, "o", "VT"),
    "chunk_prefill": (TERRACOTTA, "s", "CP"),
    "qa_decode": (SAGE_TEAL, "^", "QD"),
}

SUBARMS = [
    ("0.5b-f8-kv4000-all", "0.5B\nF8\n4K\n(24)"),
    ("0.5b-f16-kv16000-all", "0.5B\nF16\n16K\n(24)"),
    ("0.5b-f16-kv16000-native", "0.5B\nnative\n16K\n(8)"),
    ("7b-f16-kv8000-all", "7B\nF16\n8K\n(8)"),
    ("7b-f16-kv9500-all", "7B\nF16\n9.5K\n(8)"),
]


def _subarm_key(cell: str) -> str:
    return cell.split("-", 1)[1]


def build_fig3() -> pathlib.Path:
    setup_tcsvt_mpl()
    lock = json.loads(LOCK_PATH.read_text(encoding="utf-8"))
    c2 = lock["c2_unseen_generalization"]
    ft = c2["frozen_transfer_analysis"]
    rows = c2["rows"]

    fig = plt.figure(figsize=(7.16, 3.12))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.40, 1.13, 0.97], wspace=0.42)
    fig.subplots_adjust(left=0.083, right=0.985, top=0.75, bottom=0.28)

    ax1 = fig.add_subplot(gs[0, 0])
    ax2 = fig.add_subplot(gs[0, 1])
    ax3 = fig.add_subplot(gs[0, 2])

    # -------------------------------------------------------------------------
    # Panel (a): 72 Unseen Cells Signed Error by Subarm (Hollow Misses)
    # -------------------------------------------------------------------------
    medae = float(c2["cal_median_abs_err_mib"])
    ax1.axhspan(-medae, medae, color=SOFT_BLUE, alpha=0.58, zorder=0)
    ax1.axhline(0.0, color=SLATE_GRAY, ls="--", lw=0.9, zorder=1)

    grouped: dict[str, list[dict]] = {key: [] for key, _ in SUBARMS}
    for r in rows:
        grouped[_subarm_key(r["cell"])].append(r)

    for idx, (skey, _) in enumerate(SUBARMS):
        sub_rows = sorted(grouped[skey], key=lambda x: x["cal_pred_mib"] - x["measured_peak_mib"])
        n_sub = len(sub_rows)
        # Deterministic wider horizontal spread so all 7 hollow miss markers stay distinct
        order = [((i * 7 + 3) % n_sub) for i in range(n_sub)]
        xs = np.linspace(-0.27, 0.27, n_sub)
        signed_vals = []
        miss_slot = 0
        n_miss = sum(r["measured_stage"] != r["cal_pred_stage"] for r in sub_rows)
        miss_offsets = np.linspace(-0.39, 0.39, n_miss) if n_miss > 1 else [0.]
        for pos_i, r in enumerate(sub_rows):
            s_err = float(r["cal_pred_mib"] - r["measured_peak_mib"])
            signed_vals.append(s_err)
            st = r["measured_stage"]
            col, mk, _ = STAGE_STYLE[st]
            hit = (r["measured_stage"] == r["cal_pred_stage"])
            if hit:
                x_pt = idx + float(xs[order[pos_i]])
                ax1.scatter(
                    [x_pt], [s_err], color=col, marker=mk, s=26,
                    edgecolors="white", linewidths=0.45, alpha=0.90, zorder=4,
                )
            else:
                x_pt = idx + float(miss_offsets[miss_slot])
                miss_slot += 1
                ax1.scatter(
                    [x_pt], [s_err], facecolors="white", edgecolors="#B83B2A",
                    marker=mk, s=43, linewidths=1.35, zorder=5,
                )
        med_s = float(np.median(signed_vals))
        ax1.hlines(med_s, idx - 0.24, idx + 0.24, colors=CHARCOAL, lw=1.7, zorder=4)

    handles_a = [
        Line2D([0], [0], marker="o", ls="None", color=SLATE_BLUE, ms=5.2, mec="white", mew=0.45, label="VT hit"),
        Line2D([0], [0], marker="s", ls="None", color=TERRACOTTA, ms=5.0, mec="white", mew=0.45, label="CP hit"),
        Line2D([0], [0], marker="^", ls="None", color=SAGE_TEAL, ms=5.2, mec="white", mew=0.45, label="QD hit"),
        Line2D([0], [0], marker="o", ls="None", mfc="white", mec="#B83B2A", mew=1.25, ms=5.4, label="Miss (7/72)"),
        Patch(facecolor=SOFT_BLUE, edgecolor="none", alpha=0.75, label=f"±{medae:.2f} band"),
    ]
    ax1.set_xticks(range(len(SUBARMS)))
    ax1.set_xticklabels([lbl for _, lbl in SUBARMS], fontsize=9.0, linespacing=1.25)
    ax1.set_xlim(-0.56, len(SUBARMS) - 0.44)
    ax1.set_ylim(-58.0, 32.0)
    ax1.set_ylabel("Cal. Pred. \u2212 Meas. (MiB)")
    fig.text(0.075,0.975,"(a) 72 cells: signed errors",fontsize=10,weight="bold",va="top")
    style_axes(ax1, grid_axis="y")
    subtle_legend(
        ax1, handles=handles_a, loc="lower left", bbox_to_anchor=(-.06,1.03), ncol=2, frameon=False,
        fontsize=9.0, columnspacing=0.55, borderpad=0.22, labelspacing=0.16, handletextpad=0.30,
    )

    # -------------------------------------------------------------------------
    # Panel (b): Common Cal.-Margin Bins + Prior & Schedule-Blind Baselines
    # -------------------------------------------------------------------------
    mb_common = c2["margin_bins_raw_on_cal_bins"]
    bins_order = [
        ("[0, 10)", "0–10\n(30)"),
        ("[10, 25)", "10–25\n(14)"),
        ("[25, 50)", "25–50\n(5)"),
        (">= 50", "≥50\n(23)"),
    ]
    raw_pcts = [float(mb_common[k]["raw_pct"]) for k, _ in bins_order]
    cal_pcts = [float(mb_common[k]["cal_pct"]) for k, _ in bins_order]
    raw_strs = [str(mb_common[k]["raw_stage_acc"]) for k, _ in bins_order]
    cal_strs = [str(mb_common[k]["cal_stage_acc"]) for k, _ in bins_order]

    x_b = np.arange(len(bins_order))
    w_b = 0.35
    raw_bars = ax2.bar(
        x_b - w_b / 2, raw_pcts, width=w_b,
        color=GRID_GRAY, edgecolor=SLATE_GRAY, linewidth=0.8,
        zorder=3, label="Raw (hatched)",
    )
    ax2.bar(
        x_b + w_b / 2, cal_pcts, width=w_b,
        color=SLATE_BLUE, edgecolor=CHARCOAL, linewidth=0.8,
        zorder=3, label="Cal.",
    )

    heur_str = ft["baselines"]["heuristic_stage_rule"]["stage_acc"]
    h_num, h_den = (int(x) for x in heur_str.split("/"))
    heur_pct = 100.0 * h_num / h_den
    sb_ab = c2["schedule_blind_ablation"]
    blind_pct = float(sb_ab["cal_pct"])

    ax2.axhline(heur_pct, color=TERRACOTTA, ls=(0, (4, 2)), lw=1.25, zorder=4,
                label="Heuristic")
    ax2.axhline(70.83, color=SLATE_GRAY, ls="-.", lw=1.15, zorder=4,
                label="Overall oracle")
    ax2.axhline(blind_pct, color=PLUM, ls=":", lw=1.6, zorder=4,
                label="Sched.-blind")

    # Counts are above the maximum bar height, away from baseline strokes.
    ax2.text(x_b[0], 130, raw_strs[0] + "\n" + cal_strs[0], ha="center", va="top",
             fontsize=9, linespacing=1.25, color=CHARCOAL)
    for i in range(1, len(bins_order)):
        ax2.text(x_b[i], 105, cal_strs[i], ha="center", va="bottom",
                 fontsize=9, fontweight="bold", color=CHARCOAL)
    ax2.set_xticks(x_b)
    ax2.set_xticklabels([lbl for _, lbl in bins_order], fontsize=9.0, linespacing=1.25)
    ax2.set_yticks([0, 25, 50, 75, 100])
    ax2.set_xlim(-0.55, 3.55)
    ax2.set_ylim(0, 140)
    ax2.set_xlabel("Cal. margin (MiB)\nUpper edge excluded")
    ax2.set_ylabel("Stage accuracy (%)")
    fig.text(0.48,0.975,"(b) Margin bins (42/42 ≥ 10)",fontsize=10,weight="bold",va="top",ha="center")
    style_axes(ax2, grid_axis="y")
    subtle_legend(
        ax2, loc="lower left", bbox_to_anchor=(-.13,1.025), ncol=2, frameon=False,
        fontsize=9.0, columnspacing=0.6, handlelength=2.1,
        borderpad=0.25, labelspacing=0.16, handletextpad=0.30,
    )

    for bar in raw_bars:
        hatch_bar(ax2, bar, spacing_pt=4.5, color=SLATE_GRAY)

    # -------------------------------------------------------------------------
    # Panel (c): 2 Paired Switches (4/4 Endpoints Slope Graph)
    # -------------------------------------------------------------------------
    flip_rows = {r["cell"]: r for r in ft["controlled_schedule_flip_summary"]["rows"]}
    m245_cp = float(flip_rows["ctrl1-245-0.5b-f16-kv16000-all-cp"]["measured_peak_mib"])
    m245_qd = float(flip_rows["ctrl1-245-0.5b-f16-kv16000-all-qd"]["measured_peak_mib"])
    m408_cp = float(flip_rows["ctrl2-408-0.5b-f16-kv16000-all-cp"]["measured_peak_mib"])
    m408_qd = float(flip_rows["ctrl2-408-0.5b-f16-kv16000-all-qd"]["measured_peak_mib"])
    c_cp = float(flip_rows["ctrl1-245-0.5b-f16-kv16000-all-cp"]["cal_pred_mib"])
    c_qd = float(flip_rows["ctrl1-245-0.5b-f16-kv16000-all-qd"]["cal_pred_mib"])

    # Plot Cal. Pred. shared dashed trajectory centered at x = 0, 1
    ax3.plot([0.0, 1.0], [c_cp, c_qd], color=SLATE_GRAY, ls="--", lw=1.4, zorder=3)
    ax3.scatter([0.0], [c_cp], facecolors="white", edgecolors=TERRACOTTA, marker="s",
                s=46, linewidths=1.35, zorder=4)
    ax3.scatter([1.0], [c_qd], facecolors="white", edgecolors=SAGE_TEAL, marker="^",
                s=52, linewidths=1.35, zorder=4)

    # Plot Clip 245 (x - 0.08) & Clip 408 (x + 0.08) cleanly separated in color & grayscale
    ax3.plot([-0.08, 0.92], [m245_cp, m245_qd], color=CHARCOAL, ls="-", lw=1.7, zorder=4)
    ax3.scatter([-0.08], [m245_cp], color=TERRACOTTA, marker="s", s=46,
                edgecolors="white", linewidths=0.7, zorder=6)
    ax3.scatter([0.92], [m245_qd], color=SAGE_TEAL, marker="^", s=54,
                edgecolors="white", linewidths=0.7, zorder=6)

    ax3.plot([0.08, 1.08], [m408_cp, m408_qd], color="#3B6EA5", ls="-.", lw=1.55, zorder=4)
    ax3.scatter([0.08], [m408_cp], color=TERRACOTTA, marker="s", s=46,
                edgecolors="white", linewidths=0.7, zorder=6)
    ax3.scatter([1.08], [m408_qd], color=SAGE_TEAL, marker="^", s=54,
                edgecolors="white", linewidths=0.7, zorder=6)

    d245 = m245_qd - m245_cp
    d408 = m408_qd - m408_cp
    dpred = c_qd - c_cp
    ax3.text(
        0.5, 2405.0,
        f"Meas. +{d245:.1f}/+{d408:.1f}\nPred. +{dpred:.2f}",
        fontsize=9.0, fontweight="bold", color=CHARCOAL, ha="center", va="top",
        linespacing=1.25,
        zorder=7,
    )

    handles_c = [
        Line2D([0], [0], color=CHARCOAL, ls="-", lw=1.7, label="Meas. 245"),
        Line2D([0], [0], color="#3B6EA5", ls="-.", lw=1.55, label="Meas. 408"),
        Line2D([0], [0], color=SLATE_GRAY, ls="--", lw=1.4, label="Cal. pred."),
    ]
    ax3.set_xticks([0, 1])
    ax3.set_xticklabels(["CP sched.\n(Q=11)", "QD sched.\n(Q=161)"], fontsize=9.0, linespacing=1.25)
    ax3.set_xlim(-0.36, 1.36)
    ax3.set_ylim(2365, 2505)
    ax3.set_yticks([2430, 2460, 2490])
    ax3.set_xlabel("Schedule (0.5B, 16K)")
    ax3.set_ylabel("Peak alloc. (MiB)")
    fig.text(0.83,0.975,"(c) (t, Q) switches",fontsize=10,weight="bold",va="top",ha="center")
    style_axes(ax3, grid_axis="y")
    subtle_legend(
        ax3, handles=handles_c, loc="lower left", bbox_to_anchor=(0,1.025), frameon=False,
        fontsize=9.0, borderpad=0.20, labelspacing=0.16, handlelength=2.1, handletextpad=0.35,
    )

    OUT_PDF.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PDF, bbox_inches=None)
    plt.close(fig)
    return OUT_PDF


if __name__ == "__main__":
    pdf_path = build_fig3()
    print(f"Generated {pdf_path} ({pdf_path.stat().st_size} B)")
