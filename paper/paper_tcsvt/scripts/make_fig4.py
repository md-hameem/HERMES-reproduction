"""Rebuild IEEE TCSVT Figure 4 (C3 Controlled 16/24 GiB OOM & Allocator Trials — Headroom Dot/Lollipop)."""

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
    MUTED_GRAY,
    SAGE_TEAL,
    SLATE_BLUE,
    SOFT_AMBER,
    TERRACOTTA,
    setup_tcsvt_mpl,
    style_axes,
)

LOCK_PATH = TCSVT_DIR / "path_c_numbers_lock.json"
OUT_PDF = TCSVT_DIR / "figures/fig4_c3_oom_allocator.pdf"


def build_fig4() -> pathlib.Path:
    setup_tcsvt_mpl()
    lock = json.loads(LOCK_PATH.read_text(encoding="utf-8"))
    c3 = lock["c3_oom_allocator"]
    seen: dict[tuple[int, str, str], dict] = {}
    for r in c3["rows"]:
        k = (int(r["target_capacity_gib"]), r["cell"], r["allocator_conf"])
        if k not in seen:
            seen[k] = r

    eff_16_gib = float(c3["effective_usable_caps_mib"]["16g"]) / 1024.0
    eff_24_gib = float(c3["effective_usable_caps_mib"]["24g"]) / 1024.0
    pool_16_gib = float(c3["pool_caps_mib"]["16g"]) / 1024.0
    pool_24_gib = float(c3["pool_caps_mib"]["24g"]) / 1024.0

    fig = plt.figure(figsize=(7.16, 2.82))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.16, 1.00], wspace=0.28)
    fig.subplots_adjust(left=0.090, right=0.985, top=0.66, bottom=0.20)

    ax1 = fig.add_subplot(gs[0, 0])
    ax2 = fig.add_subplot(gs[0, 1])

    specs = [
        (
            ax1, 16,
            [
                "245-7b-f16-kv784-all", "245-7b-f16-kv2000-all", "245-7b-f16-kv3000-all",
                "245-7b-f16-kv3500-all", "245-7b-f16-kv4000-all", "245-7b-f16-kv784-native",
            ],
            ["784\nall", "2K\nall", "3K\nall", "3.5K\nall", "4K\nall", "784\nnat."],
            pool_16_gib, eff_16_gib, (15.50, 16.52), [15.5, 15.75, 16.0, 16.25],
            "(a) 16 GiB pool (7B, F=16)",
        ),
        (
            ax2, 24,
            [
                "245-7b-f16-kv32000-all", "245-7b-f16-kv45000-all", "245-7b-f16-kv48000-all",
                "245-7b-f16-kv50000-all", "245-7b-f16-kv50000-native",
            ],
            ["32K\nall", "45K\nall", "48K\nall", "50K\nall", "50K\nnat."],
            pool_24_gib, eff_24_gib, (20.20, 25.55), [21, 22, 23, 24, 25],
            "(b) 24 GiB pool (7B, F=16)",
        ),
    ]

    dx = 0.29
    for ax, gib, cells, xlabels, pool_gib, eff_gib, ylim, yticks, title in specs:
        x = np.arange(len(cells), dtype=float)
        cal_vals = [seen[(gib, c, "default")]["cal_peak_mib"] / 1024.0 for c in cells]
        def_res = [seen[(gib, c, "default")]["peak_reserved_mib"] / 1024.0 for c in cells]
        exp_res = [seen[(gib, c, "expandable_segments:True")]["peak_reserved_mib"] / 1024.0 for c in cells]
        def_ok = [seen[(gib, c, "default")]["status"] == "ok" for c in cells]
        exp_ok = [seen[(gib, c, "expandable_segments:True")]["status"] == "ok" for c in cells]

        # 257.12 MiB CUDA context band + Pool cap + Est. standalone lines
        ax.axhspan(eff_gib, pool_gib, color=SOFT_AMBER, alpha=0.82, zorder=0)
        ax.axhline(pool_gib, color=CHARCOAL, ls="-", lw=1.35, zorder=2)
        ax.axhline(eff_gib, color=SLATE_BLUE, ls="--", lw=1.15, zorder=2)

        for i in range(len(cells)):
            # Subtle vertical grouping guide per config
            ax.vlines(x[i], 22.0 if gib == 24 and i > 0 else ylim[0], min(max(cal_vals[i], def_res[i], exp_res[i]), ylim[1]),
                      color="#E2E8F0", lw=0.8, zorder=1)

            # Lollipop stem connecting Cal. Alloc. Pred. -> Exp. Res. (clipped if off-scale)
            y_lo = min(cal_vals[i], def_res[i], exp_res[i])
            y_hi = min(max(cal_vals[i], def_res[i], exp_res[i]), ylim[1] - 0.04)
            ax.plot([x[i], x[i]], [y_lo, y_hi], color=MUTED_GRAY, lw=1.0, zorder=2)

            # 1) Cal. Alloc. Pred. — open slate-blue diamond (off-scale arrow for 18.41 GiB native)
            if gib == 16 and i == len(cells) - 1:
                ax.annotate(
                    "", xy=(x[i] - dx, ylim[1] - 0.055), xytext=(x[i] - dx, 16.08),
                    arrowprops=dict(arrowstyle="-|>", color=SLATE_BLUE, lw=1.3),
                    zorder=5,
                )
                ax.scatter([x[i] - dx], [ylim[1]], marker="D", s=38,
                           facecolors="white", edgecolors=SLATE_BLUE, linewidths=1.3,
                           clip_on=False, zorder=6)
                ax.text(
                    x[i] - dx - 0.42, 16.34,
                    f"{cal_vals[i]:.2f} GiB",
                    fontsize=9.0, fontweight="bold", color=SLATE_BLUE,
                    ha="right", va="center", linespacing=1.25,
                    zorder=6,
                )
            else:
                ax.scatter(
                    [x[i] - dx], [cal_vals[i]], marker="D", s=38,
                    facecolors="white", edgecolors=SLATE_BLUE, linewidths=1.3, zorder=5,
                )

            # 2) Default Res. — filled terracotta square (OK) or bold × (censored OOM)
            if def_ok[i]:
                ax.scatter(
                    [x[i]], [def_res[i]], marker="s", s=50,
                    facecolors=TERRACOTTA, edgecolors="#7C2D12", linewidths=0.8, zorder=5,
                )
            else:
                ax.scatter([x[i]], [def_res[i]], marker="x", s=66, color="white", linewidths=2.8, zorder=5)
                ax.scatter([x[i]], [def_res[i]], marker="x", s=50, color=TERRACOTTA, linewidths=1.65, zorder=6)

            # 3) Expandable Res. — solid dark sage-teal circle (OK) or open ×/plus-cross (OOM)
            if exp_ok[i]:
                ax.scatter(
                    [x[i] + dx], [exp_res[i]], marker="o", s=52,
                    facecolors=SAGE_TEAL, edgecolors="#134E43", linewidths=0.8, zorder=6,
                )
            else:
                ax.scatter([x[i] + dx], [exp_res[i]], marker="o", s=58,
                           facecolors="white", edgecolors=SAGE_TEAL, linewidths=1.7, zorder=5)
                ax.scatter([x[i] + dx], [exp_res[i]], marker="x", s=34,
                           color="#B83B2A", linewidths=1.65, zorder=6)

        ax.set_xticks(x)
        ax.set_xticklabels(xlabels, fontsize=9.0, linespacing=1.25)
        ax.set_xlim(-0.55, len(cells) - 0.45)
        ax.set_ylim(*ylim)
        ax.set_yticks(yticks)
        ax.set_xlabel("KV budget and arm")
        ax.set_ylabel("Absolute memory (GiB)")
        ax.set_title(title, pad=6)
        style_axes(ax, grid_axis="y")

    # Reserve the lower-right region of panel (b) for the interpretation.
    ax2.yaxis.get_gridlines()[0].set_visible(False)
    ax2.axhline(21, xmin=0, xmax=0.29, color="#E2E8F0", lw=0.6, zorder=0)
    ax2.text(.98,.16,"48K: 23.62 ≤ 23.75 GiB\n50K: +237 MiB above estimate",
             transform=ax2.transAxes, ha="right", va="center", fontsize=9, color=CHARCOAL)
    # Clean 2-row x 3-col shared figure legend in top margin
    from matplotlib.legend_handler import HandlerTuple
    default_oom = Line2D([0],[0],marker="x",ls="None",color=TERRACOTTA,mew=1.7,ms=7)
    ring = Line2D([0],[0],marker="o",ls="None",mfc="white",mec=SAGE_TEAL,mew=1.7,ms=7)
    cross = Line2D([0],[0],marker="x",ls="None",color="#B83B2A",mew=1.65,ms=5)
    legend_handles = [
        Line2D([0],[0],marker="D",ls="None",mfc="white",mec=SLATE_BLUE,mew=1.3,ms=6),
        Line2D([0],[0],marker="s",ls="None",mfc=TERRACOTTA,mec="#7C2D12",ms=6),
        default_oom,
        Line2D([0],[0],marker="o",ls="None",mfc=SAGE_TEAL,mec="#134E43",ms=6),
        (ring,cross),
        Line2D([0],[0],color=CHARCOAL,lw=1.35,ls="-"),
        Line2D([0],[0],color=SLATE_BLUE,lw=1.15,ls="--"),
        Patch(facecolor=SOFT_AMBER,edgecolor="#CBD5E1"),
    ]
    labels = ["Alloc. prediction","Default OK","Default OOM","Expandable OK","Expandable OOM",
              "Pool cap","Est. standalone","257 MiB context"]
    fig.legend(legend_handles,labels,handler_map={tuple: HandlerTuple(ndivide=1)},
               loc="upper center",bbox_to_anchor=(.5,.995),ncol=4,frameon=False,
               fontsize=9,columnspacing=1.05,handlelength=1.4,handletextpad=.45)
    OUT_PDF.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PDF, bbox_inches=None)
    plt.close(fig)
    return OUT_PDF


if __name__ == "__main__":
    pdf_path = build_fig4()
    print(f"Generated {pdf_path} ({pdf_path.stat().st_size} B)")
