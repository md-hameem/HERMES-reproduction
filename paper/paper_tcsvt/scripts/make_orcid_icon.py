"""Generate pure-vector, font-free ORCID iD badge PDF (IEEE ScholarOne safe)."""

from __future__ import annotations

import pathlib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle, PathPatch
from matplotlib.path import Path

SCRIPTS_DIR = pathlib.Path(__file__).resolve().parent
TCSVT_DIR = SCRIPTS_DIR.parent
OUT_PDF = TCSVT_DIR / "figures/orcid_id.pdf"

ORCID_GREEN = "#A6CE39"


def _d_glyph_path() -> Path:
    """Return compound vector Path for the capital 'D' in the ORCID iD mark (256x256 space)."""
    k = 0.5522847498307936
    x_l = 96.5
    x_mid = 138.0
    y_bot = 62.0
    y_top = 194.0
    y_c = 0.5 * (y_bot + y_top)  # 128.0
    r_out = 0.5 * (y_top - y_bot)  # 66.0
    stroke = 16.5
    x_in_l = x_l + stroke
    y_in_bot = y_bot + stroke
    y_in_top = y_top - stroke
    r_in = r_out - stroke  # 49.5

    # Outer contour (clockwise)
    outer_verts = [
        (x_l, y_bot),
        (x_l, y_top),
        (x_mid, y_top),
        (x_mid + k * r_out, y_top),
        (x_mid + r_out, y_c + k * r_out),
        (x_mid + r_out, y_c),
        (x_mid + r_out, y_c - k * r_out),
        (x_mid + k * r_out, y_bot),
        (x_mid, y_bot),
        (x_l, y_bot),
    ]
    outer_codes = [
        Path.MOVETO,
        Path.LINETO,
        Path.LINETO,
        Path.CURVE4,
        Path.CURVE4,
        Path.CURVE4,
        Path.CURVE4,
        Path.CURVE4,
        Path.CURVE4,
        Path.CLOSEPOLY,
    ]

    # Inner counter (counter-clockwise so nonzero winding carves the hole cleanly)
    inner_verts = [
        (x_in_l, y_in_bot),
        (x_mid, y_in_bot),
        (x_mid + k * r_in, y_in_bot),
        (x_mid + r_in, y_c - k * r_in),
        (x_mid + r_in, y_c),
        (x_mid + r_in, y_c + k * r_in),
        (x_mid + k * r_in, y_in_top),
        (x_mid, y_in_top),
        (x_in_l, y_in_top),
        (x_in_l, y_in_bot),
    ]
    inner_codes = [
        Path.MOVETO,
        Path.LINETO,
        Path.CURVE4,
        Path.CURVE4,
        Path.CURVE4,
        Path.CURVE4,
        Path.CURVE4,
        Path.CURVE4,
        Path.LINETO,
        Path.CLOSEPOLY,
    ]

    verts = np.vstack([outer_verts, inner_verts])
    codes = outer_codes + inner_codes
    return Path(verts, codes)


def build_orcid_icon() -> pathlib.Path:
    """Build exact square pure-vector orcid_id.pdf with zero embedded fonts."""
    fig = plt.figure(figsize=(0.25, 0.25))
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0])
    ax.set_xlim(0.0, 256.0)
    ax.set_ylim(0.0, 256.0)
    ax.set_aspect("equal")
    ax.axis("off")

    # Green circle background
    ax.add_patch(Circle((128.0, 128.0), radius=128.0, facecolor=ORCID_GREEN, edgecolor="none"))

    # Lowercase 'i' dot + stem
    stem_x = 58.0
    stem_w = 16.5
    ax.add_patch(Circle((stem_x + stem_w / 2.0, 185.0), radius=10.5, facecolor="white", edgecolor="none"))
    stem_verts = [
        (stem_x, 62.0),
        (stem_x + stem_w, 62.0),
        (stem_x + stem_w, 158.0),
        (stem_x, 158.0),
        (stem_x, 62.0),
    ]
    stem_codes = [Path.MOVETO, Path.LINETO, Path.LINETO, Path.LINETO, Path.CLOSEPOLY]
    ax.add_patch(PathPatch(Path(stem_verts, stem_codes), facecolor="white", edgecolor="none"))

    # Uppercase 'D'
    ax.add_patch(PathPatch(_d_glyph_path(), facecolor="white", edgecolor="none"))

    OUT_PDF.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PDF, bbox_inches=None, pad_inches=0.0, transparent=True)
    plt.close(fig)
    print(f"Generated {OUT_PDF} ({OUT_PDF.stat().st_size} B)")
    return OUT_PDF


if __name__ == "__main__":
    build_orcid_icon()
