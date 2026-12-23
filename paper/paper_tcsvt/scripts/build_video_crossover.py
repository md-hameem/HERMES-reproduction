"""Render the CPU-only Clip 84 crossover map from the locked Eq. (S10) replay."""

import json
import statistics
import sys
from itertools import product
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

PAPER = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PAPER.parents[1] / "scripts"))

import part3_g6_final_gpu as g6

CHUNK_SIZES = (4, 8, 12, 16, 24, 32)
BUDGETS = range(3000, 17001)
MODEL_TITLES = {"0.5b": "OneVision-0.5B", "1b": "InternVL3-1B"}
CONTOUR_LABELS = {
    "0.5b": {2000: (10, 6), 2200: (16, 10.5), 2400: (24, 11.2), 2600: (27, 14)},
    "1b": {2000: (4.5, 6.2), 2200: (7, 14), 2400: (13.5, 14),
           2600: (26.6, 5.5), 2800: (23.5, 15.3), 3000: (29.5, 14.2)},
}
VT = "vision_tower"
CP = "chunk_prefill"
BOUNDARY_COLOR = "#005786"
MEASURED_MARKERS = {VT: "o", CP: "^"}


def validate_measurements(rows, summary, predict, offsets):
    observed = {(row["model"], row["frames"], row["budget"]) for row in rows}
    expected = set(product(MODEL_TITLES, (4, 8, 16), (4000, 16000)))
    if len(rows) != len(expected) or observed != expected:
        raise ValueError("Unexpected locked M3 coordinates")

    hits, errors = 0, []
    for row in rows:
        replay = predict(dict(row, arm="all"), offsets)["full_4571"]["cal"]
        if row["sample"] != 84 or replay != row["predictions"]["p1_s10"]["cal"]:
            raise ValueError(f"Calibrated Eq. (S10) replay differs from M3 lock: {row['id']}")
        hits += replay["winner"] == row["winner"]
        errors.append(abs(replay["peak"] - row["attributed_peak_mib"]))
    medae = statistics.median(errors)
    if (len(rows), hits, medae) != (summary["n"], summary["hits"], summary["medae_mib"]):
        raise ValueError("Predicted M3 stage hits or median attributed-peak error differs from lock")
    print(f"M3: {hits}/{len(rows)} stage hits, {medae:.2f} MiB median absolute attributed-peak error")


def sweep(template, predict, offsets):
    contours, crossings = [], []
    for frames in CHUNK_SIZES:
        job = dict(template, frames=frames, arm="all")
        first_cp = None
        peaks = []
        for budget in BUDGETS:
            job["budget"] = budget
            result = predict(job, offsets)["full_4571"]["cal"]
            winner = result["winner"]
            if winner == CP:
                if first_cp is None:
                    first_cp = budget
            elif winner != VT or first_cp is not None:
                raise ValueError(f"Additional winner/transition for {job['model']}, F={frames}, B={budget}")
            peaks.append(result["peak"])
        if first_cp is None or first_cp == BUDGETS.start:
            raise ValueError(f"Expected an interior VT-to-CP transition for {job['model']}, F={frames}")
        contours.append(peaks)
        crossings.append(first_cp)
    print(f"{template['model']} first CP budgets: {dict(zip(CHUNK_SIZES, crossings, strict=True))}")
    return np.array(contours).T, np.array(crossings)


def draw_panel(ax, title, rows, contours, crossings):
    template = rows[0]
    subtitle = f"{template['image_resolution']} px / {template['visual_tokens_per_frame']} tokens per frame"
    ax.set_title(f"{title}\n{subtitle}", loc="left", pad=5)
    labels = CONTOUR_LABELS[template["model"]]
    plotted = ax.contour(CHUNK_SIZES, np.array(BUDGETS) / 1000, contours, levels=list(labels),
                         colors="#777777", linewidths=0.60)
    ax.clabel(plotted, manual=list(labels.values()), fmt="%d", fontsize=7, inline_spacing=3)
    ax.plot(CHUNK_SIZES, crossings / 1000, linestyle="--", color=BOUNDARY_COLOR,
            linewidth=1.4, marker="D", markersize=3.3, zorder=3)
    for row in rows:
        ax.scatter(row["frames"], row["budget"] / 1000, marker=MEASURED_MARKERS[row["winner"]],
                   s=35, facecolors="white", edgecolors="#151515", linewidths=1.15, zorder=4)
    ax.set(xlim=(2.6, 33.4), ylim=(3, 17), xticks=CHUNK_SIZES, yticks=(4, 8, 12, 16),
           xlabel="Chunk size F (frames)")
    ax.spines[["top", "right"]].set_visible(False)


def main():
    m3 = json.loads((PAPER / "final_gpu_lock.json").read_bytes())["m3"]
    predict = g6.p1_predictor()
    offsets = g6.pc.calibration_offsets()
    validate_measurements(m3["rows"], m3["metrics"]["p1_s10"]["cal"], predict, offsets)

    plt.rcParams.update({"pdf.fonttype": 42, "font.family": "DejaVu Sans", "font.size": 8.5,
                         "axes.titlesize": 8.5, "axes.linewidth": 0.65})
    fig, axes = plt.subplots(1, 2, figsize=(7.1, 2.6), sharey=True)
    for ax, (model, title) in zip(axes, MODEL_TITLES.items(), strict=True):
        rows = [row for row in m3["rows"] if row["model"] == model]
        contours, crossings = sweep(rows[0], predict, offsets)
        draw_panel(ax, title, rows, contours, crossings)
    axes[0].set_ylabel("KV budget B (thousand tokens)")

    legend = [Line2D([], [], color=BOUNDARY_COLOR, linestyle="--", marker="D", markersize=3.3,
                     label="Predicted crossover B*"),
              Line2D([], [], color="#777777", linewidth=0.6, label="Peak allocation (MiB)")]
    legend.extend(Line2D([], [], linestyle="none", marker=marker, markerfacecolor="white",
                         markeredgecolor="#151515", markersize=5.3, label=f"Measured {name}")
                  for name, marker in zip(("VT", "CP"), MEASURED_MARKERS.values(), strict=True))
    fig.legend(handles=legend, loc="lower center", bbox_to_anchor=(0.51, 0.018), ncol=4, frameon=False)
    fig.subplots_adjust(left=0.085, right=0.993, bottom=0.27, top=0.84, wspace=0.095)
    fig.savefig(PAPER / "figures/supp_fig2_video_crossover.pdf", dpi=300,
                metadata={"CreationDate": None})
    plt.close(fig)


if __name__ == "__main__":
    main()
