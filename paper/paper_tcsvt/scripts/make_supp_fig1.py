"""Rebuild IEEE TCSVT Supplementary Figure 1 (Stage-Isolated HERMES Preflight)."""

from __future__ import annotations

import json
import pathlib
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.offsetbox import AnnotationBbox, TextArea, VPacker
from matplotlib.patches import Patch

SCRIPTS_DIR = pathlib.Path(__file__).resolve().parent
TCSVT_DIR = SCRIPTS_DIR.parent
REPO_ROOT = TCSVT_DIR.parents[1]
sys.path.insert(0, str(SCRIPTS_DIR))

from tcsvt_plot_style import (
    CHARCOAL,
    SLATE_BLUE,
    SLATE_GRAY,
    TERRACOTTA,
    setup_tcsvt_mpl,
    style_axes,
    subtle_legend,
)

LOCK_PATH = REPO_ROOT / "paper/numbers_lock.json"
OUT_PDF = TCSVT_DIR / "figures/supp_fig1_hermes_preflight.pdf"


def build_supp_fig1() -> pathlib.Path:
    setup_tcsvt_mpl()
    lock = json.loads(LOCK_PATH.read_text(encoding="utf-8"))
    probe = lock["merged"]["probe"]
    by_key = {(s["slots"], s["stage"]): s for s in probe["stages"]}

    stage_keys = ("visual_prefill", "hermes_scoring", "hermes_pruning")
    s4k = [by_key[(4013, k)] for k in stage_keys]
    s50k = [by_key[(50013, k)] for k in stage_keys]

    v4k = [s["peak_allocated_MiB"] / 1024.0 for s in s4k]
    v50k = [s["peak_allocated_MiB"] / 1024.0 for s in s50k]
    pay4_gib = s4k[1]["retained_score_tensor_payload_mib"] / 1024.0
    pay50_mib = s50k[1]["retained_score_tensor_payload_mib"]
    pay50_gib = pay50_mib / 1024.0
    kv_delta_gib = probe["historical_saturated_kv_delta_mib"] / 1024.0

    fig, ax = plt.subplots(figsize=(3.50, 2.75))
    fig.subplots_adjust(left=0.155, right=0.975, bottom=0.165, top=0.885)
    style_axes(ax, grid_axis="y")

    x = np.arange(3)
    w = 0.34
    c_4k_fill = "#C9DDF2"
    c_50k_edge = "#7C2D12"

    ax.bar(
        x - w / 2, v4k, width=w,
        facecolor=c_4k_fill, edgecolor=SLATE_BLUE, linewidth=0.85, zorder=3,
    )
    ax.bar(
        x + w / 2, v50k, width=w,
        facecolor=TERRACOTTA, edgecolor=c_50k_edge, linewidth=0.85, zorder=3,
    )

    # Retained scorer payload overlays inside HERMES Scoring bars (opaque blended tint + full-contrast /// hatch)
    ax.bar(
        [1 - w / 2], [pay4_gib], width=w,
        facecolor="#AFC7E2", edgecolor=CHARCOAL,
        hatch="///", linewidth=0.85, zorder=4,
    )
    ax.bar(
        [1 + w / 2], [pay50_gib], width=w,
        facecolor="#D28061", edgecolor=CHARCOAL,
        hatch="///", linewidth=0.85, zorder=4,
    )

    # Direct bar value annotations (>= 8.0 pt)
    for i, (a_val, b_val) in enumerate(zip(v4k, v50k)):
        ax.text(
            i - w / 2, a_val + 0.24, f"{a_val:.2f}",
            ha="center", va="bottom", fontsize=8.0, color=SLATE_GRAY, zorder=5,
        )
        ax.text(
            i + w / 2, b_val + 0.24, f"{b_val:.2f}",
            ha="center", va="bottom", fontsize=8.0, fontweight="bold", color=CHARCOAL, zorder=5,
        )

    # Explicitly label 4K retained scorer payload (1.00 GiB / 1,028 MiB) as well as 50K
    ax.text(
        1 - w / 2, pay4_gib + 0.16, f"{pay4_gib:.2f}\nGiB",
        ha="center", va="bottom", fontsize=7.8, fontweight="bold", color=CHARCOAL,
        linespacing=0.96,
        bbox=dict(facecolor="white", edgecolor="none", alpha=0.90, pad=0.5),
        zorder=6,
    )

    # Clean 3-line editorial callout pointing into the 8.37 GiB retained scorer payload
    t1 = TextArea(f"{pay50_gib:.2f} GiB retained", textprops=dict(fontsize=8.0, fontweight="bold", color=CHARCOAL))
    t2 = TextArea(f"({pay50_mib:,.0f} MiB)", textprops=dict(fontsize=8.0, color=SLATE_GRAY))
    t3 = TextArea(f"vs. +{kv_delta_gib:.2f} GiB KV growth", textprops=dict(fontsize=8.0, style="italic", color=SLATE_BLUE))
    card = VPacker(children=[t1, t2, t3], align="left", pad=0, sep=1.5)
    ab = AnnotationBbox(
        card,
        xy=(1 + w / 2 - 0.04, pay50_gib * 0.64),
        xybox=(-0.48, 9.75),
        xycoords="data",
        boxcoords="data",
        box_alignment=(0.0, 0.5),
        frameon=True,
        bboxprops=dict(boxstyle="round,pad=0.30", facecolor="white", edgecolor="#CBD5E1", linewidth=0.65, alpha=0.96),
        arrowprops=dict(arrowstyle="-|>", color="#334155", lw=0.9, mutation_scale=9, shrinkA=2, shrinkB=2,
                        connectionstyle="arc3,rad=-0.10"),
        zorder=6,
    )
    ax.add_artist(ab)

    ax.set_title("Isolated Stage Peaks: HERMES (0.5B)", pad=8)
    ax.set_ylabel("Peak Allocated Memory (GiB)")
    ax.set_xticks(x)
    ax.set_xticklabels(["Visual\nPrefill", "HERMES\nScoring", "HERMES\nPruning"])
    ax.set_xlim(-0.54, 2.54)
    ax.set_ylim(0.0, 16.0)
    ax.set_yticks([0, 3, 6, 9, 12])

    legend_handles = [
        Patch(facecolor=c_4k_fill, edgecolor=SLATE_BLUE, linewidth=0.85, label="4K (4,013 slots)"),
        Patch(facecolor=TERRACOTTA, edgecolor=c_50k_edge, linewidth=0.85, label="50K (50,013 slots)"),
        Patch(facecolor="#E2E8F0", edgecolor=CHARCOAL, hatch="///", linewidth=0.85, label="Retained scorer payload"),
    ]
    subtle_legend(
        ax,
        handles=legend_handles,
        loc="upper center",
        ncol=2,
        fontsize=8.0,
        columnspacing=0.85,
        handlelength=1.4,
        handletextpad=0.45,
        borderpad=0.28,
        labelspacing=0.24,
    )

    OUT_PDF.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PDF, bbox_inches=None)
    plt.close(fig)
    print(f"Generated {OUT_PDF} ({OUT_PDF.stat().st_size} B)")
    return OUT_PDF


if __name__ == "__main__":
    build_supp_fig1()
