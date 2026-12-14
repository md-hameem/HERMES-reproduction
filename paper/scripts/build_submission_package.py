"""Build and compile the flat Neurocomputing Editorial Manager source bundle."""

import os
import re
import shutil
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

PAPER = Path(__file__).resolve().parents[1]
PACKAGE = PAPER / "submission_package"
EM_SOURCE = PACKAGE / "em_source"
EM_ZIP = PACKAGE / "neurocomputing_em_source.zip"
FIGURES = tuple(f"Figure_{i}.pdf" for i in range(1, 8))
TABLES = tuple(path.name for path in sorted((PAPER / "tables").glob("tab[1-7]_*.tex")))
SOURCE_NAMES = {"main.tex", "abstract.tex", "study_values.tex", "references.bib",
                "cas-sc.cls", "cas-common.sty", "elsarticle-num.bst", *FIGURES, *TABLES}
EM_NAMES = SOURCE_NAMES
PREVIEW = PACKAGE / "manuscript_preview.pdf"
LEGACY = {"main.bbl", "main.pdf"}
INPUT = re.compile(r"(\\input\{)([^{}]+)(\})")
GRAPHIC = re.compile(r"(\\includegraphics(?:\[[^\]]*\])?\{)([^{}]+)(\})")


def run(args, cwd=None, env=None):
    return subprocess.run(args, cwd=cwd, env=env, check=True, capture_output=True,
                          encoding="utf-8", errors="replace").stdout


def flat_main():
    source = (PAPER / "main.tex").read_text(encoding="utf-8")

    def flat_input(match):
        name = Path(match[2]).with_suffix(".tex").name
        if name not in SOURCE_NAMES or not (PAPER / Path(match[2]).with_suffix(".tex")).is_file():
            raise ValueError(f"Unrecognized manuscript input: {match[2]}")
        return match[1] + name + match[3]

    mapping = {f"figures/fig{i}.pdf": name for i, name in enumerate(FIGURES, 1)}
    return GRAPHIC.sub(lambda match: match[1] + mapping[match[2]] + match[3],
                       INPUT.sub(flat_input, source))


def prepare_sources(target):
    if len(TABLES) != 7:
        raise ValueError("Expected all seven empirical table inputs")
    style = Path(run(["kpsewhich", "elsarticle-num.bst"]).strip())
    (target / "main.tex").write_text(flat_main(), encoding="utf-8", newline="\n")
    text_sources = [PAPER / name for name in ("abstract.tex", "study_values.tex", "references.bib")]
    for path in [*text_sources, style, *(PAPER / "tables" / name for name in TABLES)]:
        (target / path.name).write_text(path.read_text(encoding="utf-8"), encoding="utf-8", newline="\n")
    for name in ("cas-sc.cls", "cas-common.sty"):
        shutil.copyfile(PAPER / name, target / name)
    for name in FIGURES:
        shutil.copyfile(PAPER / "submission_figures" / name, target / name)


def compile_flat(target):
    # Derive PDF timestamps from the manuscript revision rather than the build clock.
    epoch = PAPER.parent / "deposit-epoch.txt"
    stamp = epoch.read_text().strip() if epoch.is_file() else run(["git", "log", "-1", "--format=%ct", "--", "paper/main.tex",
                 "paper/references.bib"], cwd=PAPER.parent).strip()
    env = dict(os.environ, SOURCE_DATE_EPOCH=stamp, FORCE_SOURCE_DATE="1")
    latex = ["pdflatex", "-interaction=nonstopmode", "-halt-on-error", "main.tex"]
    for command in (latex, ["bibtex", "main"], latex, latex):
        run(command, target, env)
    log = (target / "main.log").read_text(encoding="utf-8", errors="replace")
    bib = (target / "main.blg").read_text(encoding="utf-8", errors="replace")
    errors = re.findall(r"^!", log, re.M)
    warnings = re.findall(r"^(?:LaTeX|Package .*?|Class .*?|pdfTeX.*?) Warning", log, re.M)
    bib_warnings = re.findall(r"^Warning--", bib, re.M)
    unresolved = re.findall(r"undefined|run bibtex", log, re.I)
    overfull = [float(value) for value in re.findall(r"Overfull \\hbox \(([\d.]+)pt", log)]
    summary = (f"{len(errors)} LaTeX errors, {len(warnings)} LaTeX warnings, "
               f"{len(bib_warnings)} BibTeX warnings, {len(unresolved)} unresolved references, "
               f"{sum(value > 2 for value in overfull)} overfull hboxes above 2 pt")
    if errors or warnings or bib_warnings or unresolved or any(value > 2 for value in overfull):
        raise ValueError(summary)
    return summary


def build():
    EM_SOURCE.mkdir(parents=True, exist_ok=True)
    unexpected = {path.name for path in EM_SOURCE.iterdir()
                  if not path.is_file() or path.name not in (EM_NAMES | LEGACY)}
    if unexpected:
        raise ValueError(f"Move unexpected files out of em_source before rebuilding: {sorted(unexpected)}")
    with TemporaryDirectory(prefix="em-build-", dir=PACKAGE) as work:
        target = Path(work)
        prepare_sources(target)
        summary = compile_flat(target)
        with ZipFile(target / EM_ZIP.name, "w", ZIP_DEFLATED) as zipped:
            for name in sorted(EM_NAMES):
                zipped.writestr(ZipInfo(name), (target / name).read_bytes(), ZIP_DEFLATED)
        for name in sorted(EM_NAMES):
            (target / name).replace(EM_SOURCE / name)
        (target / "main.pdf").replace(PREVIEW)
        for name in LEGACY:
            (EM_SOURCE / name).unlink(missing_ok=True)
        (target / EM_ZIP.name).replace(EM_ZIP)
    print(summary)
    print(f"{len(EM_NAMES)} flat files in {EM_ZIP}")


if __name__ == "__main__":
    try:
        build()
    except subprocess.CalledProcessError as error:
        raise SystemExit(f"{error.cmd} failed\n{error.stdout}\n{error.stderr}") from error
