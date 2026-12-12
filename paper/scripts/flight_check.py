"""Check the flat manuscript and its companions before Editorial Manager submission."""

import ast
import json
import re
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory
from xml.etree import ElementTree
from zipfile import ZipFile

from build_submission_package import (EM_NAMES, EM_SOURCE, EM_ZIP, FIGURES, PAPER, PACKAGE,
                                      SOURCE_NAMES, compile_flat, flat_main, prepare_sources, run)

ROOT = PAPER.parent
PLACEHOLDERS = re.compile(
    r"Author Name|example\.org|\bTODO\b|\bTBD\b|\?\?|cite_MISSING|\[INSERT|PENDING_ZENODO_DOI"
    r"|\[AUTHOR NAME(?:\(S\))?\]|\[Confirm|\[NAME OF TOOL / SERVICE\]|\[REASON\]"
    r"|\[Add acknowledgements|\[FULL BIOGRAPHY[^\]]*\]|\[HUMAN ACTION REQUIRED\]|PENDING AUTHOR",
    re.IGNORECASE,
)
WORD_NS = {"w": "http://schemas.openxmlformats.org/wordprocessingml/2006/main"}


def require(condition, detail):
    if not condition:
        raise ValueError(detail)


def docx_paragraphs(path):
    with ZipFile(path) as document:
        require(document.testzip() is None, f"{path.name} failed its CRC check")
        root = ElementTree.fromstring(document.read("word/document.xml"))
    return ["".join(node.text or "" for node in para.findall(".//w:t", WORD_NS))
            for para in root.findall(".//w:body/w:p", WORD_NS)]


def flat_bundle():
    require({p.name for p in EM_SOURCE.iterdir() if p.is_file()} == EM_NAMES
            and not any(p.is_dir() for p in EM_SOURCE.iterdir()), "Unexpected folder layout")
    with ZipFile(EM_ZIP) as bundle:
        require(len(bundle.namelist()) == len(EM_NAMES) and set(bundle.namelist()) == EM_NAMES
                and bundle.testzip() is None, "Bundle contains unexpected paths or bad CRCs")
        require(all(bundle.read(name) == (EM_SOURCE / name).read_bytes() for name in EM_NAMES),
                "ZIP differs from the flat folder")
    require((EM_SOURCE / "main.tex").read_text(encoding="utf-8") == flat_main(),
            "Packaged manuscript differs from flattened source")
    with TemporaryDirectory(prefix="em-audit-") as work:
        target = Path(work)
        prepare_sources(target)
        require(all((target / name).read_bytes() == (EM_SOURCE / name).read_bytes()
                    for name in SOURCE_NAMES), "Packaged source is stale")
        summary = compile_flat(target)
        require((target / "main.bbl").read_bytes() == (EM_SOURCE / "main.bbl").read_bytes(),
                "Rebuilt BibTeX output differs from the bundle")
        rebuilt = run(["pdftotext", "-layout", str(target / "main.pdf"), "-"])
        packaged = run(["pdftotext", "-layout", str(EM_SOURCE / "main.pdf"), "-"])
        require(rebuilt == packaged and "??" not in packaged, "Packaged PDF text differs or has broken refs")
    return summary


def placeholders():
    texts = {name: (EM_SOURCE / name).read_text(encoding="utf-8")
             for name in ("main.tex", "references.bib")}
    texts["cover_letter.md"] = (PACKAGE / "cover_letter.md").read_text(encoding="utf-8")
    texts["vitae.txt"] = (PACKAGE / "vitae.txt").read_text(encoding="utf-8")
    found = [f"{name}: {', '.join(sorted(set(PLACEHOLDERS.findall(text))))}"
             for name, text in texts.items() if PLACEHOLDERS.search(text)]
    require(not found, "; ".join(found))
    return "No blocked tokens in submission text"


def abstract():
    source = (EM_SOURCE / "abstract.tex").read_text(encoding="utf-8")
    lock = json.loads((PAPER / "numbers_lock.json").read_bytes())
    count = len(lock["abstract"].split())
    require(count <= 250 and not re.search(r"\\[a-z]*cite\w*\b", source, re.I),
            f"{count} words or a citation detected")
    return f"{count}/250 words; 0 citations"


def keywords():
    source = (EM_SOURCE / "main.tex").read_text(encoding="utf-8")
    text, = re.findall(r"\\begin\{keyword\}(.*?)\\end\{keyword\}", source, re.S)
    words = [word.strip() for word in text.split(r"\sep") if word.strip()]
    require(1 <= len(words) <= 7 and not re.search(r"\b(?:and|of)\b", text, re.I),
            f"{len(words)} keywords or forbidden conjunction/preposition")
    return f"{len(words)} keywords; 0 standalone and/of"


def highlights():
    text = (PACKAGE / "highlights.txt").read_text(encoding="utf-8")
    lines = [line for line in text.splitlines() if line.strip()]
    require(4 <= len(lines) <= 5 and all(line.startswith("- ") for line in lines),
            "Expected 4–5 bullets marked with '- '")
    bullets = [line[2:] for line in lines]
    counts = [len(bullet) for bullet in bullets]
    require(all(0 < count <= 85 for count in counts), f"Character counts: {counts}")
    require(docx_paragraphs(PACKAGE / "highlights.docx") == bullets, "Highlights Word/text mismatch")
    return f"{len(bullets)} bullets: {', '.join(map(str, counts))} characters"


def vitae():
    text = (PACKAGE / "vitae.txt").read_text(encoding="utf-8")
    blocks = [section.splitlines() for section in text.strip().split("\n\n") if section.strip()]
    require(bool(blocks) and all(len(block) >= 2 for block in blocks), "Missing author/bio blocks")
    expected = [line for block in blocks for line in block]
    require(docx_paragraphs(PACKAGE / "vitae.docx") == expected, "Vitae Word/text mismatch")
    counts = [len(" ".join(block[1:]).split()) for block in blocks]
    require(all(count <= 100 for count in counts), f"Bio word counts {counts} exceed 100")
    require(not PLACEHOLDERS.search(text),
            "No confirmed biographies supplied; editable slots are within the length limit")
    return f"{len(blocks)} bios, word counts {counts}"


def figures():
    generator = ast.parse((PAPER / "scripts/build_assets.py").read_text(encoding="utf-8"))
    require(not any(isinstance(node, ast.Attribute) and node.attr == "suptitle"
                    for node in ast.walk(generator)), "Figure generator has an overall title call")
    for name in FIGURES:
        figure = PAPER / "submission_figures" / name
        require(figure.read_bytes() == (EM_SOURCE / name).read_bytes(), f"{name} differs in the bundle")
        fonts = run(["pdffonts", str(figure)]).splitlines()[2:]
        require(bool(fonts) and all(re.search(r"Arial\S*\s+(?:CID )?TrueType\s+\S+\s+yes\b", row)
                                   for row in fonts), f"{name} has missing or non-embedded Arial TrueType fonts")
    return "4/4 standalone PDFs; embedded Arial TrueType; no overall title in frozen generator"


def author_declarations():
    letter = (PACKAGE / "cover_letter.md").read_text(encoding="utf-8")
    expected = [re.sub(r"^(?:# |- )", "", line).replace("**", "")
                for line in letter.splitlines() if line.strip()]
    require(docx_paragraphs(PACKAGE / "cover_letter.docx") == expected, "Cover letter Word/text mismatch")
    digest = re.search(r"10\.5281/zenodo\.\d+\b",
                       (EM_SOURCE / "references.bib").read_text(encoding="utf-8"))
    require(not PLACEHOLDERS.search(letter) and digest is not None,
            "Author approvals, declarations and permanent artifact identifier await confirmation")
    return "Draft markers absent and Zenodo identifier present; confirm actual portal attachments"


def command(*args):
    return run(list(args), cwd=ROOT).strip() or "No differences"


def main():
    checks = [
        ("Flat LaTeX/BibTeX and source ZIP", flat_bundle),
        ("Zero placeholder leaks", placeholders),
        ("Abstract length and citations", abstract),
        ("Keywords", keywords),
        ("Research Highlights", highlights),
        ("Vitae length and completeness", vitae),
        ("Standalone figure fonts and titles", figures),
        ("Author declarations and deposit", author_declarations),
        ("Locked numbers", lambda: command("python", "-B", "scripts/lock_paper_numbers.py", "--check")),
        ("Reproducible assets", lambda: command("python", "-B", "paper/scripts/build_assets.py", "--check")),
        ("Freeze-tag runtime and evidence", lambda: command(
            "git", "diff", "--exit-code", "v1.0-experiments-frozen", "--", "inference", "models",
            "evidence", "scripts/streaming_memory_model.py", ":(glob)**/calibration.json")),
    ]
    passed = True
    print("| Check | Result | Detail |\n|---|---|---|")
    for name, check in checks:
        try:
            result, detail = "PASS", check()
        except (OSError, ValueError, subprocess.CalledProcessError) as error:
            passed = False
            result, detail = "FAIL", str(error)
        detail = " ".join(detail.split()).replace("|", r"\|")
        print(f"| {name} | {result} | {detail} |")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
