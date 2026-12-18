"""Rebuild IEEE TCSVT Figure 4 (C3 Controlled 16/24 GiB OOM & Allocator Trials)."""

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
    SAGE_TEAL,
    SLATE_BLUE,
    SLATE_GRAY,
    SOFT_AMBER,
    TERRACOTTA,
    setup_tcsvt_mpl,
    style_axes,
)

LOCK_PATH = TCSVT_DIR / "path_c_numbers_lock.json"
OUT_PDF = TCSVT_DIR / "figures/fig4_c3_oom_allocator.pdf"


def _draw_oom_x(ax: plt.Axes, x_pos: float, y_pos: float, color: str) -> None:
    ax.scatter([x_pos], [y_pos], marker="x", s=52, color="white", linewidths=2.8, zorder=5)
    ax.scatter([x_pos], [y_pos], marker="x", s=28, color=color, linewidths=1.55, zorder=6)


def _draw_ok(ax: plt.Axes, x_pos: float, y_pos: float, color: str) -> None:
    ax.text(
        x_pos, y_pos, "OK",
        ha="center", va="bottom", fontsize=7.5, fontweight="bold", color=color,
        bbox=dict(facecolor="white", edgecolor="none", alpha=0.92, pad=0.45),
        zorder=6,
    )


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

    fig = plt.figure(figsize=(7.16, 2.90))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.16, 1.00], wspace=0.19)
    fig.subplots_adjust(left=0.086, right=0.986, top=0.75, bottom=0.19)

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
            pool_16_gib, eff_16_gib, (15.40, 16.52), [15.5, 15.75, 16.0, 16.25],
            "(a) 16 GiB Pool Cap Trials (7B, $F=16$)",
        ),
        (
            ax2, 24,
            [
                "245-7b-f16-kv32000-all", "245-7b-f16-kv45000-all", "245-7b-f16-kv48000-all",
                "245-7b-f16-kv50000-all", "245-7b-f16-kv50000-native",
            ],
            ["32K\nall", "45K\nall", "48K\nall", "50K\nall", "50K\nnat."],
            pool_24_gib, eff_24_gib, (20.20, 25.65), [21, 22, 23, 24, 25],
            "(b) 24 GiB Pool Cap Trials (7B, $F=16$)",
        ),
    ]

    w = 0.255
    for ax, gib, cells, xlabels, pool_gib, eff_gib, ylim, yticks, title in specs:
        x = np.arange(len(cells), dtype=float)
        cal_vals = [seen[(gib, c, "default")]["cal_peak_mib"] / 1024.0 for c in cells]
        def_res = [seen[(gib, c, "default")]["peak_reserved_mib"] / 1024.0 for c in cells]
        exp_res = [seen[(gib, c, "expandable_segments:True")]["peak_reserved_mib"] / 1024.0 for c in cells]
        def_ok = [seen[(gib, c, "default")]["status"] == "ok" for c in cells]
        exp_ok = [seen[(gib, c, "expandable_segments:True")]["status"] == "ok" for c in cells]

        # 257.12 MiB CUDA context band + Pool cap + Standalone usable lines
        ax.axhspan(eff_gib, pool_gib, color=SOFT_AMBER, alpha=0.82, zorder=0)
        ax.axhline(pool_gib, color=CHARCOAL, ls="-", lw=1.35, zorder=4)
        ax.axhline(eff_gib, color=SLATE_BLUE, ls="--", lw=1.15, zorder=4)

        # Bar 1: Cal. Alloc. Pred. (soft gray, fine dots; explicit // break on 784 nat. outlier)
        cal_draw = list(cal_vals)
        outlier_idx = None
        if gib == 16:
            outlier_idx = len(cells) - 1
            cal_draw[outlier_idx] = 16.30  # Capped shaft height with explicit // axis break
        ax.bar(
            x - w, cal_draw, w,
            color=GRID_GRAY, edgecolor=SLATE_GRAY, linewidth=0.75, hatch="...", zorder=2,
        )
        if outlier_idx is not None:
            bx = x[outlier_idx] - w
            # White-backed diagonal break // across upper shaft
            ax.plot([bx - w * 0.60, bx + w * 0.60], [16.145, 16.175], color="white", lw=3.8, zorder=5)
            ax.plot([bx - w * 0.56, bx + w * 0.56], [16.135, 16.165], color=CHARCOAL, lw=0.95, zorder=6)
            ax.plot([bx - w * 0.56, bx + w * 0.56], [16.162, 16.192], color=CHARCOAL, lw=0.95, zorder=6)
            ax.text(
                bx, 16.325, f"{cal_vals[outlier_idx]:.2f}\nGiB",
                ha="center", va="bottom", fontsize=7.6, fontweight="bold", color=CHARCOAL,
                linespacing=0.98,
                bbox=dict(facecolor="white", edgecolor="none", alpha=0.88, pad=0.4),
                zorder=6,
            )

        # Bar 2: Default Alloc. (Res.)
        for i in range(len(cells)):
            if def_ok[i]:
                ax.bar(
                    x[i], def_res[i], w,
                    color=TERRACOTTA, edgecolor="#7C2D12", linewidth=0.85, hatch="///", zorder=3,
                )
                _draw_ok(ax, x[i], def_res[i] + 0.09, "#7C2D12")
            else:
                ax.bar(
                    x[i], def_res[i], w,
                    color="#F3C6B4", edgecolor="#9A3412", linewidth=0.85, linestyle="--", hatch="///", zorder=3,
                )
                y_mark = (max(def_res[i], pool_gib) + 0.048) if gib == 16 else (max(def_res[i], pool_gib) + 0.16)
                _draw_oom_x(ax, x[i], y_mark, "#B83B2A")

        # Bar 3: Expandable Seg. (Res.)
        for i in range(len(cells)):
            if exp_ok[i]:
                ax.bar(
                    x[i] + w, exp_res[i], w,
                    color=SAGE_TEAL, edgecolor="#134E43", linewidth=0.85, zorder=3,
                )
                if gib == 16:
                    y_ok = max(exp_res[i] + 0.035, pool_gib + 0.035)
                else:
                    y_ok = (pool_gib + 0.11) if exp_res[i] >= eff_gib - 0.25 else (exp_res[i] + 0.09)
                _draw_ok(ax, x[i] + w, y_ok, "#134E43")
            else:
                ax.bar(
                    x[i] + w, exp_res[i], w,
                    color="#BCE0D7", edgecolor=SAGE_TEAL, linewidth=0.85, linestyle="--", hatch="xxx", zorder=3,
                )
                y_mark = (max(exp_res[i], pool_gib) + 0.048) if gib == 16 else (max(exp_res[i], pool_gib) + 0.16)
                _draw_oom_x(ax, x[i] + w, y_mark, "#B83B2A")

        ax.set_xticks(x)
        ax.set_xticklabels(xlabels, fontsize=7.8, linespacing=1.05)
        ax.set_xlim(-0.55, len(cells) - 0.45)
        ax.set_ylim(*ylim)
        ax.set_yticks(yticks)
        ax.set_xlabel("KV Budget & Arm (\u00d7 = OOM, censored peak)")
        ax.set_ylabel("Memory (GiB)")
        ax.set_title(title, pad=6)
        style_axes(ax, grid_axis="y")

    # Subtle context callout in Panel (b) upper-left headroom (completely clear of 24 GiB markers)
    ax2.text(
        -0.42, 25.50,
        "48K: standalone OK (23.62 \u2264 23.75 GiB)\n50K: pool OK (+237 MiB > standalone)",
        fontsize=7.5, color=CHARCOAL, ha="left", va="top", linespacing=1.18,
        bbox=dict(facecolor="white", edgecolor="#CBD5E1", lw=0.55, alpha=0.94, pad=2.0),
        zorder=6,
    )

    # Shared 2-row x 3-column figure legend cleanly centered in top margin
    legend_handles = [
        Patch(facecolor=GRID_GRAY, edgecolor=SLATE_GRAY, hatch="...", lw=0.75, label="Cal. Alloc. Pred. (...)"),
        Patch(facecolor=TERRACOTTA, edgecolor="#7C2D12", hatch="///", lw=0.85, label="Default Res. (///; \u00d7 OOM)"),
        Patch(facecolor=SAGE_TEAL, edgecolor="#134E43", lw=0.85, label="Expandable Res. (solid OK; xx/\u00d7 OOM)"),
        Line2D([0], [0], color=CHARCOAL, lw=1.35, ls="-", label="Pool cap (16 / 24 GiB)"),
        Line2D([0], [0], color=SLATE_BLUE, lw=1.15, ls="--", label="Standalone usable (\u2212257 MiB)"),
        Patch(facecolor=SOFT_AMBER, edgecolor="#CBD5E1", linewidth=0.6, alpha=0.85, label="257 MiB CUDA ctx band"),
    ]
    leg = fig.legend(
        handles=legend_handles, loc="upper center", bbox_to_anchor=(0.515, 0.99),
        ncol=3, frameon=True, facecolor="white", framealpha=0.94, edgecolor="#CBD5E1",
        fontsize=7.8, columnspacing=1.0, handlelength=1.55, handletextpad=0.45,
        borderpad=0.32, labelspacing=0.26,
    )
    leg.get_frame().set_linewidth(0.6)

    OUT_PDF.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PDF, bbox_inches=None)
    plt.close(fig)
    return OUT_PDF


if __name__ == "__main__":
    pdf_path = build_fig4()
    print(f"Generated {pdf_path} ({pdf_path.stat().st_size} B)")
