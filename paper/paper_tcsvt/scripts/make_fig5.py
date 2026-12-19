"""Rebuild IEEE TCSVT Figure 5 (All-26-Cell C1/C4 Dumbbell + Split C4 InternVL3 Scatter)."""

from __future__ import annotations

import json
import pathlib
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

SCRIPTS_DIR = pathlib.Path(__file__).resolve().parent
TCSVT_DIR = SCRIPTS_DIR.parent
sys.path.insert(0, str(SCRIPTS_DIR))

from tcsvt_plot_style import (
    CHARCOAL,
    MUTED_GRAY,
    SAGE_TEAL,
    SLATE_GRAY,
    TERRACOTTA,
    setup_tcsvt_mpl,
    style_axes,
    subtle_legend,
)

LOCK_PATH = TCSVT_DIR / "path_c_numbers_lock.json"
OUT_PDF = TCSVT_DIR / "figures/fig5_c1_c4_runtime_arch.pdf"


def build_fig5() -> pathlib.Path:
    setup_tcsvt_mpl()
    lock = json.loads(LOCK_PATH.read_text(encoding="utf-8"))
    c1_ph = lock["c1_modern_runtime"]["post_hoc_457_lifecycle_diff"]["rows"]
    c4_ph = lock["c4_internvl"]["post_hoc_457_lifecycle_diff"]["rows"]

    fig = plt.figure(figsize=(7.16, 2.85))
    outer = fig.add_gridspec(1, 2, width_ratios=[1.18, 1.00], wspace=0.28)
    inner_b = outer[0, 1].subgridspec(1, 2, wspace=0.24)
    fig.subplots_adjust(left=0.088, right=0.986, top=0.865, bottom=0.245)

    ax1 = fig.add_subplot(outer[0, 0])
    ax2_1b = fig.add_subplot(inner_b[0, 0])
    ax2_8b = fig.add_subplot(inner_b[0, 1])

    # -------------------------------------------------------------------------
    # Panel (a): ALL 26 C1 + C4 Cells — Signed Error (Pred. - Meas., MiB)
    # Eliminates cherry-picking by plotting every single cell across 4 cohorts!
    # -------------------------------------------------------------------------
    c1_05 = sorted([r for r in c1_ph if "-0.5b-" in r["cell"]], key=lambda r: r["naive_raw_pred_mib"] - r["measured_peak_mib"])
    c1_7b = sorted([r for r in c1_ph if "-7b-" in r["cell"]], key=lambda r: r["naive_raw_pred_mib"] - r["measured_peak_mib"])
    c4_1b = sorted([r for r in c4_ph if "-1b-" in r["cell"]], key=lambda r: r["naive_raw_pred_mib"] - r["measured_peak_mib"])
    c4_8b = sorted([r for r in c4_ph if "-8b-" in r["cell"]], key=lambda r: r["naive_raw_pred_mib"] - r["measured_peak_mib"])

    cohorts = [
        ("C1\nOV-0.5B", c1_05),
        ("C1\nOV-7B", c1_7b),
        ("C4\nIV3-1B", c4_1b),
        ("C4\nIV3-8B", c4_8b),
    ]

    ax1.axhline(0.0, color=SLATE_GRAY, ls="--", lw=0.9, zorder=1)
    xpos = 0
    tick_centers = []
    tick_labels = []
    for ci, (lbl, grp) in enumerate(cohorts):
        start_x = xpos
        for r in grp:
            err_raw = float(r["naive_raw_pred_mib"] - r["measured_peak_mib"])
            err_adj = float(r["adj_pred_mib"] - r["measured_peak_mib"])
            ax1.plot([xpos, xpos], [err_raw, err_adj], color=MUTED_GRAY, lw=0.95, zorder=2)
            ax1.scatter(
                [xpos], [err_raw], marker="s", s=26,
                facecolors="white", edgecolors=TERRACOTTA, linewidths=1.15, zorder=4,
            )
            ax1.scatter(
                [xpos], [err_adj], marker="o", s=26,
                facecolors=SAGE_TEAL, edgecolors="white", linewidths=0.45, zorder=5,
            )
            xpos += 1
        end_x = xpos - 1
        tick_centers.append(0.5 * (start_x + end_x))
        tick_labels.append(f"{lbl}\n(n={len(grp)})")
        if ci < len(cohorts) - 1:
            ax1.axvline(xpos - 0.1, color="#CBD5E1", ls=":", lw=0.9, zorder=1)
            xpos += 0.8

    ax1.set_xticks(tick_centers)
    ax1.set_xticklabels(tick_labels, fontsize=7.9, linespacing=1.02)
    ax1.set_xlim(-0.7, xpos - 0.3)
    ax1.set_ylim(-1000, 5600)
    ax1.set_yticks([-1000, 0, 1000, 2000, 3000, 4000, 5000])
    ax1.set_xlabel("All 26 C1 + C4 Cells (Sorted Within Cohort)", labelpad=3)
    ax1.set_ylabel("Pred. \u2212 Meas. (MiB)")
    ax1.set_title("(a) All 26 C1/C4 Cells: Signed Error", pad=8)
    style_axes(ax1, grid_axis="y")

    handles_a = [
        Line2D([0], [0], marker="s", ls="None", mfc="white", mec=TERRACOTTA, mew=1.2, ms=5.0,
               label="Auth.-D. 4.45 raw"),
        Line2D([0], [0], marker="o", ls="None", mfc=SAGE_TEAL, mec="white", mew=0.45, ms=5.2,
               label="Retrosp. 4.57.1 diff"),
    ]
    subtle_legend(
        ax1, handles=handles_a, loc="upper left", fontsize=7.9,
        borderpad=0.26, labelspacing=0.22, handlelength=1.25, handletextpad=0.35,
    )

    # -------------------------------------------------------------------------
    # Panel (b): Split C4 InternVL3-1B (10 cells) & InternVL3-8B (6 cells)
    # Deterministic micro-jitter keeps all 16 points visible
    # -------------------------------------------------------------------------
    sub_specs = [
        (ax2_1b, c4_1b, f"1B ({len(c4_1b)} cells)", (1.6, 4.1), (1.6, 5.8), [2, 3, 4], [2, 3, 4, 5], 0.045),
        (ax2_8b, c4_8b, f"8B ({len(c4_8b)} cells)", (14.6, 23.4), (13.4, 24.8), [15, 17, 19, 21, 23], [15, 17, 19, 21, 23], 0.14),
    ]

    for ax_sub, sub_rows, sub_title, xlim, ylim, xticks, yticks, jw in sub_specs:
        d_min = min(xlim[0], ylim[0])
        d_max = min(xlim[1], ylim[1])
        ax_sub.plot([d_min, d_max], [d_min, d_max], color=SLATE_GRAY, ls="--", lw=1.0, zorder=2)

        n_s = len(sub_rows)
        jit = np.linspace(-jw, jw, n_s) if n_s > 1 else np.zeros(1)
        for jdx, r in enumerate(sub_rows):
            xm = float(r["measured_peak_mib"]) / 1024.0 + float(jit[jdx])
            y_old = float(r["naive_raw_pred_mib"]) / 1024.0
            y_new = float(r["adj_pred_mib"]) / 1024.0
            ax_sub.scatter(
                [xm], [y_old], facecolors="white", edgecolors=TERRACOTTA,
                marker="s", s=34, linewidths=1.25, zorder=4,
            )
            ax_sub.scatter(
                [xm], [y_new], facecolors=SAGE_TEAL, edgecolors="white",
                marker="o", s=36, linewidths=0.55, zorder=5,
            )
            if abs(y_old - y_new) > 1.0:
                ax_sub.annotate(
                    "", xy=(xm, y_new), xytext=(xm, y_old),
                    arrowprops=dict(arrowstyle="-|>", color=MUTED_GRAY, lw=0.95, shrinkA=4, shrinkB=4),
                    zorder=3,
                )
                if r["cell"] == "iv3-245-1b-f16-kv784-native":
                    ax_sub.text(xm - 0.10, 0.5 * (y_old + y_new), "784 nat.", fontsize=7.8,
                                color=SLATE_GRAY, ha="right", va="center", zorder=5)
                elif r["cell"] == "iv3-245-8b-f16-kv50000-all":
                    ax_sub.text(xm - 0.25, 21.5, "50K all", fontsize=7.8,
                                color=SLATE_GRAY, ha="right", va="center", zorder=5)

        ax_sub.text(
            0.05, 0.95, sub_title, transform=ax_sub.transAxes,
            fontsize=8.0, fontweight="bold", color="#334155",
            ha="left", va="top", zorder=6,
        )
        ax_sub.set_xlim(*xlim)
        ax_sub.set_ylim(*ylim)
        ax_sub.set_xticks(xticks)
        ax_sub.set_yticks(yticks)
        style_axes(ax_sub, grid_axis="y")

    ax2_1b.set_ylabel("Predicted Peak (GiB)")

    handles_b = [
        Line2D([0], [0], marker="s", ls="None", mfc="white", mec=TERRACOTTA, mew=1.25, ms=4.8,
               label="Auth.-D. (14/16)"),
        Line2D([0], [0], marker="o", ls="None", mfc=SAGE_TEAL, mec="white", mew=0.55, ms=5.2,
               label="Retro. (16/16)"),
        Line2D([0], [0], color=SLATE_GRAY, ls="--", lw=1.0, label="y = x"),
    ]
    subtle_legend(
        ax2_8b, handles=handles_b, loc="lower right",
        fontsize=7.6, borderpad=0.20, labelspacing=0.17, handlelength=1.1, handletextpad=0.28,
    )

    b_pos_1 = ax2_1b.get_position()
    b_pos_2 = ax2_8b.get_position()
    b_mid_x = 0.5 * (b_pos_1.x0 + b_pos_2.x1)
    fig.text(
        b_mid_x, b_pos_1.y1 + 0.025,
        f"(b) C4 InternVL3-1B/8B-hf ({len(c4_ph)} Cells, 4.57.1)",
        fontsize=9.0, fontweight="bold", color=CHARCOAL, ha="center", va="bottom",
    )
    fig.text(
        b_mid_x, 0.058, "Measured Peak (GiB)",
        fontsize=8.5, color=CHARCOAL, ha="center", va="center",
    )

    OUT_PDF.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PDF, bbox_inches=None)
    plt.close(fig)
    return OUT_PDF


if __name__ == "__main__":
    pdf_path = build_fig5()
    print(f"Generated {pdf_path} ({pdf_path.stat().st_size} B)")
