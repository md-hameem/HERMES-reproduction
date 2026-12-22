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

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.16, 3.07))
    fig.subplots_adjust(left=0.090, right=0.985, top=0.65, bottom=0.23, wspace=0.29)

    # -------------------------------------------------------------------------
    # Panel (a): 7B F=16 Clip 245 Crossover + Proposition 1 Slope Bands
    # -------------------------------------------------------------------------
    # Separate brackets sit above the data, with explicitly printed endpoints.
    for left, right, y, label, color in [
        (8359, 9449, 1.065, "Worst-branch (MedAE)", SLATE_BLUE),
        (8478, 9330, 1.17, "MLP [8,478, 9,330]", TERRACOTTA),
    ]:
        transform = ax1.get_xaxis_transform()
        ax1.plot([left,left,right,right],[y-.018,y,y,y-.018],transform=transform,
                 clip_on=False,color=color,lw=1.3)
        ax1.text(0.54,y-.009,label,transform=ax1.transAxes,ha="right",va="center",
                 fontsize=9,color=color)
    ax1.text(0.61, 1.056, "[8,359, 9,449]", transform=ax1.transAxes,
             ha="left", va="center", fontsize=9, color=SLATE_BLUE)
    ax1.axvline(8904, color=SLATE_BLUE, ls=":", lw=1.0, zorder=2)

    b_meas = [r["kv_budget"] for r in rows_7b_all]
    ax1.plot(b_meas, [r["allocated_mib"] / 1024.0 for r in rows_7b_nat],
             color=SLATE_GRAY, ls=":", lw=1.5, marker="X", ms=5.4,
             mec="white", mew=0.4, zorder=4, label="Native meas.")
    ax1.plot(b_grid_a, qd_a, color=SAGE_TEAL, ls="-", lw=1.9, zorder=5,
             label="QD pred., all")
    ax1.plot(b_grid_a, cp_a, color=TERRACOTTA, ls="-.", lw=1.7, zorder=4,
             label="CP pred., all")
    ax1.plot(b_grid_a, vt_a, color=SLATE_BLUE, ls="--", lw=1.6, zorder=3,
             label="VT pred., all")
    ax1.scatter(b_meas, [r["allocated_mib"] / 1024.0 for r in rows_7b_all],
                color=CHARCOAL, marker="*", s=64, edgecolors="white", linewidths=0.55,
                zorder=6, label="All meas.")


    ax1.text(.62,.88,"CP → QD\nB* = 8.90K", transform=ax1.transAxes,
             ha="left",va="center",fontsize=9,color=CHARCOAL)
    ax1.set_xscale("log")
    ax1.set_xticks([784, 4000, 8904, 16000, 50000])
    ax1.set_xticklabels(["784", "4K", "8.9K", "16K", "50K"])
    ax1.get_xticklabels()[3].set_y(-0.06)
    ax1.xaxis.labelpad = 6
    ax1.set_xlim(650, 62000)
    ax1.set_ylim(14.0, 26.4)
    ax1.set_xlabel("FIFO KV budget (log slots)")
    ax1.set_ylabel("Peak Allocated Memory (GiB)")
    fig.text(0.11,0.98,"(a) 7B, F=16, Clip 245: crossover",weight="bold",fontsize=10,va="top")
    style_axes(ax1, grid_axis="y")
    subtle_legend(ax1, loc="lower left", bbox_to_anchor=(0.0, 1.30), ncol=3, frameon=False, columnspacing=1.05, handlelength=1.25, handletextpad=0.3)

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
                label="±8.27 MiB band")
    ax2.axhline(0.0, color=CHARCOAL, ls="--", lw=0.9, zorder=2)
    ax2.axvline(16.0, color=MUTED_GRAY, ls=":", lw=0.9, ymin=0.45, ymax=1.0, zorder=2)
    ax2.axvline(18.908, color=SLATE_GRAY, ls=":", lw=0.95, ymin=0.20, ymax=1.0, zorder=2)

    ax2.plot(b_grid_b / 1000.0, m408, color=SAGE_TEAL, ls="-", lw=1.9, zorder=4,
             label="Clip 408 pred.")
    ax2.plot(b_grid_b / 1000.0, m227, color=TERRACOTTA, ls="-.", lw=1.7, zorder=4,
             label="Clip 227 pred.")

    meas_408 = a408["stages"]["qa_decode"]["peak_allocated_MiB"] - a408["stages"]["chunk_prefill"]["peak_allocated_MiB"]
    meas_227 = a227["stages"]["qa_decode"]["peak_allocated_MiB"] - a227["stages"]["chunk_prefill"]["peak_allocated_MiB"]

    ax2.scatter([16.0], [meas_408], color=SAGE_TEAL, marker="o", s=54,
                edgecolors="white", linewidths=0.9, zorder=6, label="408 meas.")
    ax2.scatter([16.0], [meas_227], facecolors="white", edgecolors=TERRACOTTA,
                marker="^", s=58, linewidths=1.6, zorder=6, label="227 meas.")

    ax2.annotate(
        f"408: +{meas_408:.2f} (QD)",
        xy=(16.0, meas_408), xytext=(5.0, 33.0),
        arrowprops=dict(
            arrowstyle="-|>", color=SAGE_TEAL, lw=0.9,
            shrinkA=2, shrinkB=5, connectionstyle="arc3,rad=0.16",
        ),
        fontsize=9.0, fontweight="bold", color=SAGE_TEAL, ha="left", va="center",
        bbox=dict(boxstyle="round,pad=0.18", fc="white", ec="none", alpha=0.94),
        zorder=7,
    )
    ax2.annotate(
        f"227: −{abs(meas_227):.2f} (CP)",
        xy=(16.15, meas_227), xytext=(12.0, -73.0),
        arrowprops=dict(arrowstyle="-|>", color=TERRACOTTA, lw=0.9, shrinkA=2, shrinkB=4),
        fontsize=9.0, fontweight="bold", color=TERRACOTTA, ha="left", va="center",
        linespacing=1.02,
        bbox=dict(facecolor="white", edgecolor="none", alpha=0.95, pad=1.0),
        zorder=7,
    )
    ax2.text(18.65, -113.0, "B* = 18.9K", fontsize=9.0, color=SLATE_GRAY,
             ha="right", va="center", linespacing=1.25, zorder=5)

    ax2.set_xlim(4.0, 22.0)
    ax2.set_ylim(-124.0, 54.0)
    ax2.set_xticks([4, 8, 12, 16, 20])
    ax2.set_xlabel("FIFO KV budget (K slots)")
    ax2.xaxis.labelpad = 6
    ax2.set_ylabel("QA Decode \u2212 Chunk Prefill (MiB)")
    fig.text(0.60,0.98,"(b) 0.5B, F=16: clip flip at 16K",weight="bold",fontsize=10,va="top")
    style_axes(ax2, grid_axis="y")
    subtle_legend(ax2, loc="lower left", bbox_to_anchor=(0.0, 1.065), ncol=2, frameon=False, columnspacing=0.55, handlelength=1.1, handletextpad=0.3)

    fig.align_xlabels([ax1, ax2])
    OUT_PDF.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PDF, bbox_inches=None)
    plt.close(fig)
    return OUT_PDF


if __name__ == "__main__":
    pdf_path = build_fig2()
    print(f"Generated {pdf_path} ({pdf_path.stat().st_size} B)")
