"""Editable Matplotlib vector source for the two-row lifecycle schematic.

The earlier Draw.io source remains available for historical comparison.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Polygon

from tcsvt_plot_style import (
    CHARCOAL, SLATE_BLUE, SLATE_GRAY, TERRACOTTA, SAGE_TEAL, AMBER, PLUM,
    SOFT_BLUE, SOFT_TERRACOTTA, SOFT_TEAL, SOFT_AMBER, SOFT_PLUM, setup_tcsvt_mpl,
)

OUT_PDF = Path(__file__).resolve().parents[1] / "figures/fig1_lifecycle_overview.pdf"
W, H = 7.16 * 72, 3.02 * 72


def build_fig1(*, skip_drawio: bool = False) -> Path:
    if skip_drawio:
        if not OUT_PDF.is_file():
            raise FileNotFoundError(OUT_PDF)
        return OUT_PDF
    setup_tcsvt_mpl()
    fig = plt.figure(figsize=(W / 72, H / 72))
    ax = fig.add_axes([0, 0, 1, 1], xlim=(0, W), ylim=(0, H))
    ax.set_axis_off()

    def box(x, y, w, h, title, body, fill="white", edge=SLATE_GRAY, ls="-", fs=9.0):
        rect = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=3",
                              fc=fill, ec=edge, lw=1.0, linestyle=ls)
        ax.add_patch(rect)
        ax.text(x + w/2, y + h - 8, title, ha="center", va="top",
                fontweight="bold", fontsize=fs, color=CHARCOAL)
        # Separate math-formatted lines so their subscript glyphs retain print size.
        top = y + h - (17.0 if h <= 30 else 18.5)
        for line in body.splitlines():
            size = (10 if h <= 30 else 11.5) if "$" in line else fs
            ax.text(x + w/2, top, line, ha="center", va="top", fontsize=size, color=CHARCOAL)
            top -= 15 if "$" in line and h >= 40 else 11.5

    def arrow(x1, y1, x2, y2, both=False, color=SLATE_GRAY):
        ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="<->" if both else "-|>",
                                    mutation_scale=8, lw=1.0, color=color, shrinkA=0, shrinkB=0))

    ax.text(8, H-9, "(a) Streaming execution loop and persistent GPU state",
            fontsize=10, weight="bold", va="top", color=CHARCOAL)
    widths = [62, 71, 75, 86, 86, 79]
    stages = [
        ("Video", "0.5 fps\nf ≤ F\n" + r"$(t_k,Q_k)$", "white", SLATE_GRAY, ":"),
        ("1 Vision tower", "25a tuple\ncapture drops\nretained tuple", SOFT_BLUE, SLATE_BLUE, "-"),
        ("2 Projector pool", "28a → a\n27a saved", SOFT_BLUE, SLATE_BLUE, "-"),
        ("3 Chunk prefill", "6V(q−1) saved\n" + r"$n_{\mathrm{vis}}=1$" + "\n2Vn live (4.57.1)", SOFT_TERRACOTTA, TERRACOTTA, "-"),
        ("4 Compression", "FIFO; k > r and\n" + r"$\ell_{\mathrm{pre}}-1>31{,}744$" + "\nreset", SOFT_AMBER, AMBER, "--"),
        ("5 QA prefill", "6 QA decode\n16-step cap\nDynCache", SOFT_TEAL, SAGE_TEAL, "-"),
    ]
    x, y, h, gap = 6, 139, 57, 8
    centers = []
    for i, (w, stage) in enumerate(zip(widths, stages, strict=True)):
        if i:
            arrow(x-gap, y+h/2, x, y+h/2)
        box(x, y, w, h, *stage)
        if i:
            centers.append(x+w/2)
        x += w+gap
    state_x, state_y, state_w, state_h = 76, 108, W-82, 19
    ax.add_patch(FancyBboxPatch((state_x,state_y),state_w,state_h,boxstyle="round,pad=0,rounding_size=3",
                               fc="white",ec=SLATE_GRAY,lw=1,linestyle=":"))
    ax.text(state_x+state_w/2,state_y+state_h/2,
            "State: W | KV κc | ρ(c) | RoPE " + r"$4d_hJP$ ($J=L\to1\to0$)" + " | 4.45 tuple / 4.57.1 DynCache",
            fontsize=11.5, ha="center",va="center",color=CHARCOAL)
    for cx in centers:
        arrow(cx, state_y+state_h, cx, y, both=True)
    ax.plot([6,W-6],[104,104],color=SLATE_GRAY,lw=.8,ls="--")
    ax.text(8, 97, "(b) Known-schedule CPU predictor and threshold screen (Algorithm 1)",
            fontsize=10,weight="bold",va="top",color=CHARCOAL)

    by, bh = 29, 47
    boxes = [(6, 80, "Schedule", r"$(t_k,Q_k)$" + "\ngeometry + offsets", "white", SLATE_GRAY, ":"),
             (96, 83, "Replay", "Eqs. (1)–(8)\n< 1 ms CPU", SOFT_BLUE, SLATE_BLUE, "-"),
             (189, 78, "Stage max", r"$\hat M,\ \hat s,\ \Delta_{1,2}$", SOFT_PLUM, PLUM, "-")]
    for x,w,title,body,fc,ec,ls in boxes:
        box(x,by,w,bh,title,body,fc,ec,ls)
    arrow(86,by+bh/2,96,by+bh/2); arrow(179,by+bh/2,189,by+bh/2)
    cx,cy,dx,dy=318,by+bh/2,41,24
    ax.add_patch(Polygon([(cx-dx,cy),(cx,cy+dy),(cx+dx,cy),(cx,cy-dy)],closed=True,
                         fc=SOFT_PLUM,ec=PLUM,lw=1.1))
    ax.text(cx,cy+6,r"$\hat M>$",ha="center",va="center",fontsize=11.5,color=CHARCOAL)
    ax.text(cx,cy-6,"threshold?",ha="center",va="center",fontsize=9,weight="bold",color=CHARCOAL)
    arrow(267,cy,cx-dx,cy)
    ax.text(cx,17,r"$C_{\mathrm{pool}}$ or $C_{\mathrm{usable}}$",ha="center",va="center",fontsize=11.5,color=CHARCOAL)
    outx,outw=382,127
    box(outx,51,outw,30,"Exceeds threshold",r"Flag $\hat s$ and $\hat M$",SOFT_TERRACOTTA,TERRACOTTA,fs=9)
    box(outx,14,outw,28,"Boundary abstain","No safe claim",SOFT_TEAL,SAGE_TEAL,"--",fs=9)
    # Separate decision branches from the labels and boxes.
    arrow(cx+dx,cy+4,outx,67,color=TERRACOTTA)
    arrow(cx+dx,cy-4,outx,28,color=SAGE_TEAL)
    ax.text(366,69,"Yes",ha="center",va="bottom",fontsize=9,color=CHARCOAL)
    ax.text(366,27,"No",ha="center",va="top",fontsize=9,color=CHARCOAL)
    fig.savefig(OUT_PDF, bbox_inches=None)
    plt.close(fig)
    return OUT_PDF


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--skip-drawio",action="store_true",help="Preserve the current PDF.")
    print(build_fig1(skip_drawio=parser.parse_args().skip_drawio))
