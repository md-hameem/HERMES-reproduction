"""Build or verify IEEE TCSVT Figure 1 (System & Lifecycle Overview from Draw.io)."""

from __future__ import annotations

import argparse
import os
import pathlib
import shutil
import subprocess
import tempfile

SCRIPTS_DIR = pathlib.Path(__file__).resolve().parent
TCSVT_DIR = SCRIPTS_DIR.parent
IN_DRAWIO = TCSVT_DIR / "figures/fig1_lifecycle_overview.drawio"
OUT_PDF = TCSVT_DIR / "figures/fig1_lifecycle_overview.pdf"
TARGET_WIDTH_PT = 7.16 * 72.0  # Exact IEEE double-column width (515.52 pt)


def find_drawio_exe() -> str | None:
    """Locate Draw.io desktop executable if installed locally."""
    env_bin = os.environ.get("DRAWIO_EXE")
    if env_bin and pathlib.Path(env_bin).is_file():
        return env_bin
    for name in ("draw.io", "drawio"):
        found = shutil.which(name)
        if found:
            return found
    candidates = [
        pathlib.Path(r"C:\Program Files\draw.io\draw.io.exe"),
        pathlib.Path(os.environ.get("LOCALAPPDATA", "")) / "Programs" / "draw.io" / "draw.io.exe",
        pathlib.Path("/Applications/draw.io.app/Contents/MacOS/draw.io"),
        pathlib.Path("/usr/bin/drawio"),
    ]
    for c in candidates:
        if c and c.is_file():
            return str(c)
    return None


def build_fig1(*, skip_drawio: bool = False) -> pathlib.Path:
    """Export fig1_lifecycle_overview.drawio via Draw.io and normalize to 7.160 in width."""
    drawio_bin = None if skip_drawio else find_drawio_exe()
    if skip_drawio or drawio_bin is None:
        if not OUT_PDF.is_file():
            raise FileNotFoundError(
                f"Draw.io export skipped/unavailable and {OUT_PDF} does not exist."
            )
        reason = "--skip-drawio" if skip_drawio else "Draw.io executable not found"
        print(f"Preserved existing {OUT_PDF} ({OUT_PDF.stat().st_size} B; {reason})")
        return OUT_PDF

    if not IN_DRAWIO.is_file():
        raise FileNotFoundError(f"Missing source diagram: {IN_DRAWIO}")

    import pymupdf as fitz

    OUT_PDF.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmpdir:
        raw_pdf = pathlib.Path(tmpdir) / "fig1_raw.pdf"
        cmd = [
            drawio_bin,
            "--disable-gpu",
            "--export",
            "--format",
            "pdf",
            "--crop",
            "--border",
            "4",
            "--output",
            str(raw_pdf),
            str(IN_DRAWIO),
        ]
        res = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if res.returncode != 0 or not raw_pdf.is_file():
            raise RuntimeError(
                f"Draw.io export failed (rc={res.returncode}): {res.stderr or res.stdout}"
            )

        src = fitz.open(raw_pdf)
        src_rect = src[0].rect
        scale = TARGET_WIDTH_PT / src_rect.width
        target_h = src_rect.height * scale
        dst = fitz.open()
        page = dst.new_page(width=TARGET_WIDTH_PT, height=target_h)
        page.show_pdf_page(page.rect, src, 0)
        dst.save(OUT_PDF, garbage=4, deflate=True)
        dst.close()
        src.close()

    print(f"Generated {OUT_PDF} ({OUT_PDF.stat().st_size} B)")
    return OUT_PDF


def main() -> None:
    parser = argparse.ArgumentParser(description="Build/verify IEEE TCSVT Figure 1.")
    parser.add_argument(
        "--skip-drawio",
        action="store_true",
        help="Preserve pre-exported fig1_lifecycle_overview.pdf without invoking Draw.io.",
    )
    args = parser.parse_args()
    build_fig1(skip_drawio=args.skip_drawio)


if __name__ == "__main__":
    main()
