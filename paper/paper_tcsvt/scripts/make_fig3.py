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
    MUTED_GRAY,
    PLUM,
    SAGE_TEAL,
    SLATE_BLUE,
    SLATE_GRAY,
    SOFT_BLUE,
    TERRACOTTA,
    setup_tcsvt_mpl,
    style_axes,
    subtle_legend,
)

LOCK_PATH = TCSVT_DIR / "path_c_numbers_lock.json"
OUT_PDF = TCSVT_DIR / "figures/fig3_c2_generalization.pdf"

STAGE_STYLE = {
    "vision_tower": (SLATE_BLUE, "o", "VT"),
    "chunk_prefill": (TERRACOTTA, "s", "CP"),
    "qa_decode": (SAGE_TEAL, "^", "QD"),
}

SUBARMS = [
    ("0.5b-f8-kv4000-all", "0.5B\nF8/4K\n(24)"),
    ("0.5b-f16-kv16000-all", "0.5B\nF16/16K\n(24)"),
    ("0.5b-f16-kv16000-native", "0.5B nat.\n16K\n(8)"),
    ("7b-f16-kv8000-all", "7B\nF16/8K\n(8)"),
    ("7b-f16-kv9500-all", "7B\n9.5K\n(8)"),
]


def _subarm_key(cell: str) -> str:
    return cell.split("-", 1)[1]


def build_fig3() -> pathlib.Path:
    setup_tcsvt_mpl()
    lock = json.loads(LOCK_PATH.read_text(encoding="utf-8"))
    c2 = lock["c2_unseen_generalization"]
    ft = c2["frozen_transfer_analysis"]
    rows = c2["rows"]

    fig = plt.figure(figsize=(7.16, 2.75))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.38, 1.16, 0.90], wspace=0.33)
    fig.subplots_adjust(left=0.070, right=0.988, top=0.870, bottom=0.225)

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
                x_pt = idx + (-0.28 + 0.19 * (miss_slot % 4))
                miss_slot += 1
                ax1.scatter(
                    [x_pt], [s_err], facecolors="white", edgecolors="#B83B2A",
                    marker=mk, s=40, linewidths=1.35, zorder=5,
                )
        med_s = float(np.median(signed_vals))
        ax1.hlines(med_s, idx - 0.24, idx + 0.24, colors=CHARCOAL, lw=1.7, zorder=4)

    handles_a = [
        Line2D([0], [0], marker="o", ls="None", color=SLATE_BLUE, ms=5.2, mec="white", mew=0.45, label="VT hit"),
        Line2D([0], [0], marker="s", ls="None", color=TERRACOTTA, ms=5.0, mec="white", mew=0.45, label="CP hit"),
        Line2D([0], [0], marker="^", ls="None", color=SAGE_TEAL, ms=5.2, mec="white", mew=0.45, label="QD hit"),
        Line2D([0], [0], marker="o", ls="None", mfc="white", mec="#B83B2A", mew=1.25, ms=5.4, label="Stage miss (7/72)"),
        Patch(facecolor=SOFT_BLUE, edgecolor="none", alpha=0.75, label=f"\u00b1{medae:.2f} MiB MedAE"),
    ]
    ax1.set_xticks(range(len(SUBARMS)))
    ax1.set_xticklabels([lbl for _, lbl in SUBARMS], fontsize=8.0, linespacing=1.02)
    ax1.set_xlim(-0.56, len(SUBARMS) - 0.44)
    ax1.set_ylim(-58.0, 32.0)
    ax1.set_ylabel("Cal. Pred. \u2212 Meas. (MiB)")
    ax1.set_title(f"(a) 72 Cells: Signed Error (MedAE {medae:.2f})", pad=7)
    style_axes(ax1, grid_axis="y")
    subtle_legend(
        ax1, handles=handles_a, loc="upper right", ncol=2,
        fontsize=7.8, columnspacing=0.55, borderpad=0.22, labelspacing=0.18, handletextpad=0.30,
    )

    # -------------------------------------------------------------------------
    # Panel (b): Common Cal.-Margin Bins + Prior & Schedule-Blind Baselines
    # -------------------------------------------------------------------------
    mb_common = c2["margin_bins_raw_on_cal_bins"]
    bins_order = [
        ("[0, 10)", "[0,10)\n(n=30)"),
        ("[10, 25)", "[10,25)\n(n=14)"),
        ("[25, 50)", "[25,50)\n(n=5)"),
        (">= 50", "\u226550\n(n=23)"),
    ]
    raw_pcts = [float(mb_common[k]["raw_pct"]) for k, _ in bins_order]
    cal_pcts = [float(mb_common[k]["cal_pct"]) for k, _ in bins_order]
    raw_strs = [str(mb_common[k]["raw_stage_acc"]) for k, _ in bins_order]
    cal_strs = [str(mb_common[k]["cal_stage_acc"]) for k, _ in bins_order]

    x_b = np.arange(len(bins_order))
    w_b = 0.35
    ax2.bar(
        x_b - w_b / 2, raw_pcts, width=w_b,
        color=GRID_GRAY, edgecolor=SLATE_GRAY, linewidth=0.8, hatch="///",
        zorder=3, label=f"Raw ({c2['raw_stage_acc']})",
    )
    ax2.bar(
        x_b + w_b / 2, cal_pcts, width=w_b,
        color=SLATE_BLUE, edgecolor=CHARCOAL, linewidth=0.8,
        zorder=3, label=f"Cal. ({c2['cal_stage_acc']})",
    )

    heur_str = ft["baselines"]["heuristic_stage_rule"]["stage_acc"]
    h_num, h_den = (int(x) for x in heur_str.split("/"))
    heur_pct = 100.0 * h_num / h_den
    sb_ab = c2["schedule_blind_ablation"]
    blind_pct = float(sb_ab["cal_pct"])

    ax2.axhline(heur_pct, color=TERRACOTTA, ls=(0, (6, 2.5)), lw=1.25, zorder=4,
                label=f"Heur. overall ({heur_pct:.1f}%)")
    ax2.axhline(70.83, color=SLATE_GRAY, ls="-.", lw=1.15, zorder=4,
                label="Per-arm maj. (70.8%)")
    ax2.axhline(blind_pct, color=PLUM, ls=":", lw=1.45, zorder=4,
                label=f"Blind overall ({blind_pct:.1f}%)")

    # k/n counts cleanly above bars with opaque white halos
    ax2.text(x_b[0] - w_b / 2 - 0.03, raw_pcts[0] + 2.4, raw_strs[0],
             ha="center", va="bottom", fontsize=7.8, color=SLATE_GRAY,
             bbox=dict(facecolor="white", edgecolor="none", alpha=0.94, pad=0.7), zorder=5)
    ax2.text(x_b[0] + w_b / 2, cal_pcts[0] + 2.4, cal_strs[0],
             ha="center", va="bottom", fontsize=7.8, fontweight="bold", color=CHARCOAL,
             bbox=dict(facecolor="white", edgecolor="none", alpha=0.94, pad=0.7), zorder=5)
    for i in range(1, len(bins_order)):
        ax2.text(x_b[i], 102.5, cal_strs[i],
                 ha="center", va="bottom", fontsize=7.8, fontweight="bold", color=CHARCOAL, zorder=5)
    ax2.text(2.0, 113.0, "58.3% cov. (42/72)", ha="center", va="bottom",
             fontsize=7.8, style="italic", color=SLATE_BLUE,
             bbox=dict(facecolor="white", edgecolor="none", alpha=0.92, pad=0.6), zorder=5)

    ax2.set_xticks(x_b)
    ax2.set_xticklabels([lbl for _, lbl in bins_order], fontsize=8.0, linespacing=1.05)
    ax2.set_yticks([0, 25, 50, 75, 100])
    ax2.set_xlim(-0.55, 3.55)
    ax2.set_ylim(0, 176)
    ax2.set_xlabel("Common Cal.-Margin Bin (MiB)")
    ax2.set_ylabel("Stage Accuracy (%)")
    ax2.set_title("(b) Common Cal. Bins (42/42 \u2265 10)", pad=7)
    style_axes(ax2, grid_axis="y")
    subtle_legend(
        ax2, loc="upper center", ncol=2,
        fontsize=7.8, columnspacing=0.6, handlelength=1.2,
        borderpad=0.25, labelspacing=0.18, handletextpad=0.30,
    )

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
        1.34, 2436.0,
        f"Meas.: +{d245:.1f} / +{d408:.1f}\nPred.: +{dpred:.2f} MiB",
        fontsize=7.8, fontweight="bold", color=CHARCOAL, ha="right", va="top",
        linespacing=1.08,
        bbox=dict(facecolor="white", edgecolor="none", alpha=0.94, pad=0.9),
        zorder=7,
    )

    handles_c = [
        Line2D([0], [0], color=CHARCOAL, ls="-", lw=1.7, label="Meas. 245 (CP\u2192QD)"),
        Line2D([0], [0], color="#3B6EA5", ls="-.", lw=1.55, label="Meas. 408 (CP\u2192QD)"),
        Line2D([0], [0], color=SLATE_GRAY, ls="--", lw=1.4, label="Cal. Pred. (+45.12)"),
        Line2D([0], [0], marker="s", ls="None", color=TERRACOTTA, ms=4.8, label="CP (Q=11)"),
        Line2D([0], [0], marker="^", ls="None", color=SAGE_TEAL, ms=5.2, label="QD (Q=161)"),
    ]
    ax3.set_xticks([0, 1])
    ax3.set_xticklabels(["CP sched.\n(Q=11)", "QD sched.\n(Q=161)"], fontsize=8.0, linespacing=1.05)
    ax3.set_xlim(-0.36, 1.38)
    ax3.set_ylim(2410, 2522)
    ax3.set_yticks([2420, 2440, 2460, 2480, 2500])
    ax3.set_xlabel("Paired Schedule (0.5B, 16K)")
    ax3.set_ylabel("Peak Alloc. (MiB)")
    ax3.set_title("(c) (t, Q) Switches (4/4)", pad=7)
    style_axes(ax3, grid_axis="y")
    subtle_legend(
        ax3, handles=handles_c, loc="upper left",
        fontsize=7.8, borderpad=0.20, labelspacing=0.16, handlelength=1.25, handletextpad=0.35,
    )

    OUT_PDF.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PDF, bbox_inches=None)
    plt.close(fig)
    return OUT_PDF


if __name__ == "__main__":
    pdf_path = build_fig3()
    print(f"Generated {pdf_path} ({pdf_path.stat().st_size} B)")
