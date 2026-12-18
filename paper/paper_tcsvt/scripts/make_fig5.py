"""Rebuild IEEE TCSVT Figure 5 (C1/C4 Preregistered Transfer vs. Retrospective 4.57.1 Diff)."""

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
    GRID_GRAY,
    MUTED_GRAY,
    SAGE_TEAL,
    SLATE_BLUE,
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

    fig = plt.figure(figsize=(7.16, 2.75))
    outer = fig.add_gridspec(1, 2, width_ratios=[1.02, 1.04], wspace=0.28)
    inner_b = outer[0, 1].subgridspec(1, 2, wspace=0.24)
    fig.subplots_adjust(left=0.082, right=0.986, top=0.87, bottom=0.19)

    ax1 = fig.add_subplot(outer[0, 0])
    ax2_1b = fig.add_subplot(inner_b[0, 0])
    ax2_8b = fig.add_subplot(inner_b[0, 1])

    # -------------------------------------------------------------------------
    # Panel (a): 6 Representative Cells (Prereg. 4.45 Raw vs. Retrosp. 4.57.1 Diff)
    # -------------------------------------------------------------------------
    pick_c1 = {r["cell"]: r for r in c1_ph}
    pick_c4 = {r["cell"]: r for r in c4_ph}
    selected = [
        ("OV 0.5B\n784 nat.", pick_c1["245-0.5b-f16-kv784-native"]),
        ("OV 7B\n784 nat.", pick_c1["245-7b-f16-kv784-native"]),
        ("IV3 1B\n784 nat.", pick_c4["iv3-245-1b-f16-kv784-native"]),
        ("IV3 8B\n784 nat.", pick_c4["iv3-245-8b-f16-kv784-native"]),
        ("OV 7B\n50K all", pick_c1["245-7b-f16-kv50000-all"]),
        ("IV3 8B\n50K all", pick_c4["iv3-245-8b-f16-kv50000-all"]),
    ]
    x = np.arange(len(selected), dtype=float)
    naive_err = [abs(r["naive_raw_pred_mib"] - r["measured_peak_mib"]) for _, r in selected]
    post_err = [float(r["adj_abs_err_mib"]) for _, r in selected]

    w = 0.35
    ax1.bar(
        x - w / 2, naive_err, width=w,
        color=GRID_GRAY, edgecolor=SLATE_GRAY, linewidth=0.8, hatch="///",
        zorder=3, label="Prereg. 4.45 raw",
    )
    ax1.bar(
        x + w / 2, post_err, width=w,
        color=SLATE_BLUE, edgecolor=CHARCOAL, linewidth=0.8,
        zorder=3, label="Retrosp. 0-param 4.57.1 diff",
    )

    for i in range(len(selected)):
        ax1.text(
            x[i] - w / 2, naive_err[i] + 75, f"{naive_err[i]:,.0f}",
            ha="center", va="bottom", fontsize=7.5, color=SLATE_GRAY, zorder=5,
        )
        ax1.text(
            x[i] + w / 2, post_err[i] + 75, f"{post_err[i]:,.0f}",
            ha="center", va="bottom", fontsize=7.5, fontweight="bold", color=CHARCOAL, zorder=5,
        )

    ax1.axvline(3.5, color=MUTED_GRAY, ls=":", lw=1.0, zorder=2)
    ax1.text(1.65, 3150, "FP32 logit removal (\u22124qV)", fontsize=7.8, style="italic",
             color=SLATE_GRAY, ha="center", va="center", zorder=5)
    ax1.text(4.50, 5150, "DynamicCache\n(\u2212\u03bac/\u22122\u03bac)", fontsize=7.8, style="italic",
             color=SLATE_GRAY, ha="center", va="center", linespacing=1.08, zorder=5)

    ax1.set_xticks(x)
    ax1.set_xticklabels([lbl for lbl, _ in selected], fontsize=7.5, linespacing=1.05)
    ax1.set_xlim(-0.55, len(selected) - 0.45)
    ax1.set_ylim(0, 5800)
    ax1.set_yticks([0, 1000, 2000, 3000, 4000, 5000])
    ax1.set_xlabel("Representative Cross-Runtime / Architecture Cells")
    ax1.set_ylabel("Peak Error |Pred. \u2212 Meas.| (MiB)")
    ax1.set_title("(a) C1/C4 Prereg. vs. Retrosp. 4.57.1 Diff", pad=8)
    style_axes(ax1, grid_axis="y")
    subtle_legend(
        ax1, loc="upper left", fontsize=7.6,
        borderpad=0.28, labelspacing=0.24, handlelength=1.45,
    )

    # -------------------------------------------------------------------------
    # Panel (b): Split C4 InternVL3-1B (10 cells) & InternVL3-8B (6 cells)
    # -------------------------------------------------------------------------
    c4_1b = [r for r in c4_ph if "-1b-" in r["cell"]]
    c4_8b = [r for r in c4_ph if "-8b-" in r["cell"]]

    sub_specs = [
        (ax2_1b, c4_1b, f"1B ({len(c4_1b)} cells)", (1.6, 4.1), (1.6, 5.8), [2, 3, 4], [2, 3, 4, 5]),
        (ax2_8b, c4_8b, f"8B ({len(c4_8b)} cells)", (14.6, 23.4), (13.4, 24.8), [15, 17, 19, 21, 23], [15, 17, 19, 21, 23]),
    ]

    for ax_sub, sub_rows, sub_title, xlim, ylim, xticks, yticks in sub_specs:
        d_min = min(xlim[0], ylim[0])
        d_max = min(xlim[1], ylim[1])
        ax_sub.plot([d_min, d_max], [d_min, d_max], color=SLATE_GRAY, ls="--", lw=1.0, zorder=2)

        meas = [float(r["measured_peak_mib"]) / 1024.0 for r in sub_rows]
        raw_p = [float(r["naive_raw_pred_mib"]) / 1024.0 for r in sub_rows]
        adj_p = [float(r["adj_pred_mib"]) / 1024.0 for r in sub_rows]

        ax_sub.scatter(
            meas, raw_p, facecolors="white", edgecolors=TERRACOTTA,
            marker="s", s=38, linewidths=1.35, zorder=4,
        )
        ax_sub.scatter(
            meas, adj_p, facecolors=SAGE_TEAL, edgecolors="white",
            marker="o", s=40, linewidths=0.65, zorder=5,
        )

        for r, xm, y_old, y_new in zip(sub_rows, meas, raw_p, adj_p):
            if abs(y_old - y_new) > 1.0:
                ax_sub.annotate(
                    "", xy=(xm, y_new), xytext=(xm, y_old),
                    arrowprops=dict(arrowstyle="-|>", color=MUTED_GRAY, lw=0.95, shrinkA=4, shrinkB=4),
                    zorder=3,
                )
                if r["cell"] == "iv3-245-1b-f16-kv784-native":
                    ax_sub.text(xm - 0.12, 0.5 * (y_old + y_new), "784 nat.", fontsize=7.5,
                                color=SLATE_GRAY, ha="right", va="center", zorder=5)
                elif r["cell"] == "iv3-245-8b-f16-kv50000-all":
                    ax_sub.text(xm - 0.22, 21.5, "50K all", fontsize=7.5,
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

    # Shared legend for Panel (b) cleanly tucked into open lower-right wedge below y = x
    handles_b = [
        Line2D([0], [0], marker="s", ls="None", mfc="white", mec=TERRACOTTA, mew=1.35, ms=5.0,
               label="Prereg. (14/16)"),
        Line2D([0], [0], marker="o", ls="None", mfc=SAGE_TEAL, mec="white", mew=0.6, ms=5.4,
               label="Retro. (16/16)"),
        Line2D([0], [0], color=SLATE_GRAY, ls="--", lw=1.0, label="y = x"),
    ]
    subtle_legend(
        ax2_8b, handles=handles_b, loc="lower right",
        fontsize=7.3, borderpad=0.22, labelspacing=0.18, handlelength=1.15, handletextpad=0.30,
    )

    # Shared centered title aligned vertically with Panel (a) title, and centered x-label
    b_pos_1 = ax2_1b.get_position()
    b_pos_2 = ax2_8b.get_position()
    b_mid_x = 0.5 * (b_pos_1.x0 + b_pos_2.x1)
    fig.text(
        b_mid_x, b_pos_1.y1 + 0.025,
        f"(b) C4 InternVL3-1B/8B-hf ({len(c4_ph)} Cells, 4.57.1)",
        fontsize=9.0, fontweight="bold", color=CHARCOAL, ha="center", va="bottom",
    )
    fig.text(
        b_mid_x, 0.042, "Measured Peak (GiB)",
        fontsize=8.5, color=CHARCOAL, ha="center", va="center",
    )

    OUT_PDF.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PDF, bbox_inches=None)
    plt.close(fig)
    return OUT_PDF


if __name__ == "__main__":
    pdf_path = build_fig5()
    print(f"Generated {pdf_path} ({pdf_path.stat().st_size} B)")
