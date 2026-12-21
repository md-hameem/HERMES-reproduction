"""Shared editorial visual styling for IEEE TCSVT Matplotlib figures."""

from __future__ import annotations

import matplotlib.pyplot as plt

# Muted editorial, colorblind-safe, grayscale-distinct palette
SLATE_BLUE = "#2B4C7E"
SOFT_BLUE = "#DCE8F5"

TERRACOTTA = "#C4572D"
SOFT_TERRACOTTA = "#FDF1EC"

SAGE_TEAL = "#1F7A68"
SOFT_TEAL = "#EBF6F3"

PLUM = "#5B4B8A"
SOFT_PLUM = "#F4F0F9"

AMBER = "#B86B25"
SOFT_AMBER = "#FEF6E8"

CHARCOAL = "#1E293B"
SLATE_GRAY = "#475569"
MUTED_GRAY = "#94A3B8"
GRID_GRAY = "#E2E8F0"
SPINE_GRAY = "#334155"


def setup_tcsvt_mpl() -> None:
    """Configure strict IEEE TCSVT vector typography and editorial aesthetics."""
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica"],
        "mathtext.fontset": "custom",
        "mathtext.rm": "Arial",
        "mathtext.it": "Arial:italic",
        "mathtext.bf": "Arial:weight=bold",
        "font.size": 9.0,
        "axes.titlesize": 10.0,
        "axes.titleweight": "bold",
        "axes.titlecolor": CHARCOAL,
        "axes.labelsize": 9.0,
        "axes.labelcolor": CHARCOAL,
        "xtick.labelsize": 9.0,
        "ytick.labelsize": 9.0,
        "xtick.color": SPINE_GRAY,
        "ytick.color": SPINE_GRAY,
        "xtick.major.size": 3.0,
        "ytick.major.size": 3.0,
        "xtick.major.width": 0.7,
        "ytick.major.width": 0.7,
        "legend.fontsize": 9.0,
        "axes.linewidth": 0.75,
        "axes.edgecolor": SPINE_GRAY,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "lines.linewidth": 1.6,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "savefig.bbox": "standard",
        "savefig.pad_inches": 0.0,
    })


def style_axes(ax: plt.Axes, *, grid_axis: str = "y") -> None:
    """Apply clean despined TCSVT axes with major-only light gridlines."""
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(SPINE_GRAY)
        ax.spines[side].set_linewidth(0.75)
    ax.minorticks_off()
    ax.tick_params(axis="both", which="major", colors=SLATE_GRAY, length=3.0, width=0.7)
    ax.grid(False, which="both")
    if grid_axis in ("y", "x", "both"):
        ax.grid(True, axis=grid_axis, which="major", color=GRID_GRAY, linestyle="-", linewidth=0.6)


def subtle_legend(ax: plt.Axes, *, frameon: bool = True, **kwargs) -> None:
    """Place a compact legend with subtle translucent backing when needed."""
    defaults = dict(
        frameon=frameon,
        facecolor="white",
        framealpha=0.92,
        edgecolor="#CBD5E1",
        borderpad=0.30,
        labelspacing=0.26,
        handlelength=1.6,
        handletextpad=0.5,
        fontsize=9.0,
    )
    defaults.update(kwargs)
    leg = ax.legend(**defaults)
    if frameon and leg.get_frame() is not None:
        leg.get_frame().set_linewidth(0.6)
    return leg


def hatch_bar(ax, bar, *, spacing_pt=4.5, color=CHARCOAL, linewidth=0.65):
    """Draw finite diagonal strokes inside a bar (no unbounded PDF pattern)."""
    import numpy as np

    x0,y0=bar.get_x(),bar.get_y()
    x1,y1=x0+bar.get_width(),y0+bar.get_height()
    ax.figure.canvas.draw()
    transform=ax.transData
    inv=transform.inverted()
    left,bottom=transform.transform((x0,y0))
    right,top=transform.transform((x1,y1))
    left,right=sorted((left,right))
    bottom,top=sorted((bottom,top))
    step=spacing_pt*ax.figure.dpi/72
    for intercept in np.arange(bottom-right,top-left+step,step):
        xa=max(left,bottom-intercept)
        xb=min(right,top-intercept)
        if xb>xa:
            first=inv.transform((xa,xa+intercept))
            second=inv.transform((xb,xb+intercept))
            ax.plot([first[0],second[0]],[first[1],second[1]],
                    color=color,lw=linewidth,zorder=bar.get_zorder()+.2,
                    solid_capstyle="butt")
