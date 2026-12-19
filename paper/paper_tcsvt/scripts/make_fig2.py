"""Rebuild IEEE TCSVT Figure 2 (Stage Crossover & Clip Flip) from locked data."""

from __future__ import annotations

import json
import pathlib
import sys
import zipfile
from types import SimpleNamespace

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

SCRIPTS_DIR = pathlib.Path(__file__).resolve().parent
TCSVT_DIR = SCRIPTS_DIR.parent
REPO_ROOT = TCSVT_DIR.parents[1]

sys.path.insert(0, str(SCRIPTS_DIR))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

import streaming_memory_model as smm
from tcsvt_plot_style import (
    CHARCOAL,
    MUTED_GRAY,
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
OUT_PDF = TCSVT_DIR / "figures/fig2_stage_crossover_mitigations.pdf"


def build_fig2() -> pathlib.Path:
    setup_tcsvt_mpl()

    lock = json.loads(LOCK_PATH.read_text(encoding="utf-8"))
    b32 = lock["baseline_32g"]["merged"]
    cal = b32["calibration_offsets_mib"]
    sweep = b32["sweep"]
    rows_7b_nat = sorted([r for r in sweep if r["model"] == "7b" and r["arm"] == "native"], key=lambda x: x["kv_budget"])
    rows_7b_all = sorted([r for r in sweep if r["model"] == "7b" and r["arm"] == "all"], key=lambda x: x["kv_budget"])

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
        np.geomspace(784, 50000, 64).astype(int),
        np.array([784, 4000, 8478, 8904, 9330, 16000, 50000]),
    ]))
    vt_a, cp_a, qd_a = [], [], []
    for bv in b_grid_a:
        st = smm.stage_bytes(SimpleNamespace(model="7b", frames=16, budget=int(bv), arm="all"), s245, p245)
        vt_a.append((st["vision_tower"] / 2**20 + cal["vision_tower"]) / 1024.0)
        cp_a.append((st["chunk_prefill"] / 2**20 + cal["chunk_prefill"]) / 1024.0)
        qd_a.append((st["qa_decode"] / 2**20 + cal["qa_decode"]) / 1024.0)

    idx_star = int(np.where(b_grid_a == 8904)[0][0])
    y_star = 0.5 * (qd_a[idx_star] + cp_a[idx_star])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.16, 2.75))
    fig.subplots_adjust(left=0.078, right=0.985, top=0.875, bottom=0.180, wspace=0.255)

    # -------------------------------------------------------------------------
    # Panel (a): 7B F=16 Clip 245 Crossover + Lemma 1 Worst-Case & Active-MLP Bands
    # -------------------------------------------------------------------------
    ax1.axvspan(650, 8904, color="#FDF6F3", alpha=0.55, zorder=0)
    ax1.axvspan(8904, 62000, color="#F2F9F7", alpha=0.55, zorder=0)
    ax1.axvspan(8359, 9449, color=SOFT_BLUE, alpha=0.55, zorder=1,
                label="Worst-case \u00b126.56 (8.36K\u20139.45K)")
    ax1.axvspan(8478, 9330, color="#B7CFE9", alpha=0.72, zorder=1,
                label="Active MLP (8.48K\u20139.33K)")
    ax1.axvline(8904, color=SLATE_BLUE, ls=":", lw=1.0, zorder=2)

    b_meas = [r["kv_budget"] for r in rows_7b_all]
    ax1.plot(b_meas, [r["allocated_mib"] / 1024.0 for r in rows_7b_nat],
             color=SLATE_GRAY, ls=":", lw=1.5, marker="X", ms=5.4,
             mec="white", mew=0.4, zorder=4, label="Meas. (Native 4.45)")
    ax1.plot(b_grid_a, qd_a, color=SAGE_TEAL, ls="-", lw=1.9, zorder=5,
             label="Pred. QA Decode (All)")
    ax1.plot(b_grid_a, cp_a, color=TERRACOTTA, ls="-.", lw=1.7, zorder=4,
             label="Pred. Chunk Prefill (All)")
    ax1.plot(b_grid_a, vt_a, color=SLATE_BLUE, ls="--", lw=1.6, zorder=3,
             label="Pred. Vision Tower (All)")
    ax1.scatter(b_meas, [r["allocated_mib"] / 1024.0 for r in rows_7b_all],
                color=CHARCOAL, marker="*", s=64, edgecolors="white", linewidths=0.55,
                zorder=6, label="Meas. Peak (All)")

    ax1.text(740, 17.15, "CP-dominant", fontsize=8.0, style="italic",
             color=TERRACOTTA, ha="left", va="center", zorder=5)
    ax1.text(55500, 25.85, "QD-dominant", fontsize=8.0, style="italic",
             color=SAGE_TEAL, ha="right", va="top", zorder=5)

    ax1.annotate(
        "CP \u2192 QD\n($B^* = 8.90$K)",
        xy=(8904, y_star), xytext=(17000, 14.22),
        arrowprops=dict(arrowstyle="-|>", color=CHARCOAL, lw=0.85, shrinkA=2, shrinkB=2),
        fontsize=8.0, color=CHARCOAL, ha="left", va="bottom",
        bbox=dict(boxstyle="round,pad=0.18", fc="white", ec=MUTED_GRAY, lw=0.6, alpha=0.94),
        zorder=7,
    )

    ax1.set_xscale("log")
    ax1.set_xticks([784, 4000, 8904, 16000, 50000])
    ax1.set_xticklabels(["0.78K", "4K", "8.9K", "16K", "50K"])
    ax1.set_xlim(650, 62000)
    ax1.set_ylim(14.0, 26.4)
    ax1.set_xlabel("FIFO KV Budget $B$ (log scale, slots)")
    ax1.set_ylabel("Peak Allocated Memory (GiB)")
    ax1.set_title("(a) 7B ($F=16$, Clip 245): Stage Crossover", pad=7)
    style_axes(ax1, grid_axis="y")
    subtle_legend(ax1, loc="upper left", fontsize=7.6, borderpad=0.24, labelspacing=0.20, handlelength=1.45)

    # -------------------------------------------------------------------------
    # Panel (b): Fixed 0.5B (F=16, All): Clip Flip at 16K
    # -------------------------------------------------------------------------
    s408 = [tuple(x) for x in j408["schedule"]]
    s227 = [tuple(x) for x in j227["schedule"]]
    b_grid_b = np.arange(4001, 22000, 128, dtype=int)
    m408, m227 = [], []
    for bv in b_grid_b:
        st4 = smm.stage_bytes(SimpleNamespace(model="0.5b", frames=16, budget=int(bv), arm="all"), s408, int(j408["prefix"]))
        st2 = smm.stage_bytes(SimpleNamespace(model="0.5b", frames=16, budget=int(bv), arm="all"), s227, int(j227["prefix"]))
        m408.append((st4["qa_decode"] / 2**20 + cal["qa_decode"]) - (st4["chunk_prefill"] / 2**20 + cal["chunk_prefill"]))
        m227.append((st2["qa_decode"] / 2**20 + cal["qa_decode"]) - (st2["chunk_prefill"] / 2**20 + cal["chunk_prefill"]))

    ax2.axhspan(-8.27, 8.27, color=SOFT_BLUE, alpha=0.72, zorder=1,
                label="\u00b18.27 MiB perturb. band")
    ax2.axhline(0.0, color=CHARCOAL, ls="--", lw=0.9, zorder=2)
    ax2.axvline(16.0, color=MUTED_GRAY, ls=":", lw=0.9, ymin=0.45, ymax=1.0, zorder=2)
    ax2.axvline(18.908, color=SLATE_GRAY, ls=":", lw=0.95, ymin=0.45, ymax=1.0, zorder=2)

    ax2.plot(b_grid_b / 1000.0, m408, color=SAGE_TEAL, ls="-", lw=1.9, zorder=4,
             label="Clip 408 ($\\hat{M}_{\\mathrm{QD}}-\\hat{M}_{\\mathrm{CP}}$)")
    ax2.plot(b_grid_b / 1000.0, m227, color=TERRACOTTA, ls="-.", lw=1.7, zorder=4,
             label="Clip 227 ($\\hat{M}_{\\mathrm{QD}}-\\hat{M}_{\\mathrm{CP}}$)")

    meas_408 = a408["stages"]["qa_decode"]["peak_allocated_MiB"] - a408["stages"]["chunk_prefill"]["peak_allocated_MiB"]
    meas_227 = a227["stages"]["qa_decode"]["peak_allocated_MiB"] - a227["stages"]["chunk_prefill"]["peak_allocated_MiB"]

    ax2.scatter([16.0], [meas_408], color=SAGE_TEAL, marker="o", s=54,
                edgecolors="white", linewidths=0.9, zorder=6, label="Clip 408 meas. (16K)")
    ax2.scatter([16.0], [meas_227], facecolors="white", edgecolors=TERRACOTTA,
                marker="^", s=58, linewidths=1.6, zorder=6, label="Clip 227 meas. (16K)")

    ax2.annotate(
        f"Clip 408: +{meas_408:.2f} MiB (QD)",
        xy=(16.0, meas_408), xytext=(4.6, 34.5),
        arrowprops=dict(
            arrowstyle="-|>", color=SAGE_TEAL, lw=0.9,
            shrinkA=2, shrinkB=5, connectionstyle="arc3,rad=0.16",
        ),
        fontsize=8.0, fontweight="bold", color=SAGE_TEAL, ha="left", va="center",
        bbox=dict(boxstyle="round,pad=0.18", fc="white", ec="none", alpha=0.94),
        zorder=7,
    )
    ax2.annotate(
        f"Clip 227: \u2212{abs(meas_227):.2f}\nMiB (CP)",
        xy=(16.15, meas_227), xytext=(16.8, -31.0),
        arrowprops=dict(arrowstyle="-|>", color=TERRACOTTA, lw=0.9, shrinkA=2, shrinkB=4),
        fontsize=8.0, fontweight="bold", color=TERRACOTTA, ha="left", va="center",
        linespacing=1.02,
        bbox=dict(facecolor="white", edgecolor="none", alpha=0.95, pad=1.0),
        zorder=7,
    )
    ax2.text(19.22, 20.5, "$B^*_{227}$\n$=18.9$K", fontsize=8.0, color=SLATE_GRAY,
             ha="left", va="center", linespacing=1.05, zorder=5)

    ax2.set_xlim(4.0, 22.0)
    ax2.set_ylim(-124.0, 54.0)
    ax2.set_xticks([4, 8, 12, 16, 20])
    ax2.set_xlabel("FIFO KV Budget $B$ ($\\times 1,000$ slots)")
    ax2.set_ylabel("QA Decode \u2212 Chunk Prefill (MiB)")
    ax2.set_title("(b) Fixed 0.5B ($F=16$, All): Clip Flip at 16K", pad=7)
    style_axes(ax2, grid_axis="y")
    subtle_legend(ax2, loc="lower right", borderpad=0.26, labelspacing=0.20, handlelength=1.40, fontsize=7.8)

    OUT_PDF.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PDF, bbox_inches=None)
    plt.close(fig)
    return OUT_PDF


if __name__ == "__main__":
    pdf_path = build_fig2()
    print(f"Generated {pdf_path} ({pdf_path.stat().st_size} B)")
