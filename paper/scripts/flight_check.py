"""Check the flat manuscript and its companions before Editorial Manager submission."""

import argparse
import ast
import pymupdf
import json
import re
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from xml.etree import ElementTree
from zipfile import ZipFile

from build_submission_package import (EM_NAMES, EM_SOURCE, EM_ZIP, FIGURES, PAPER, PACKAGE,
                                      PREVIEW, SOURCE_NAMES, compile_flat, flat_main, prepare_sources, run)

ROOT = PAPER.parent
PLACEHOLDERS = re.compile(
    r"Author Name|Supervisor Name|\bInstitution\b|STAGE5_PENDING|example\.org|\bTODO\b|\bTBD\b|\?\?|cite_MISSING|\[INSERT|PENDING_ZENODO_DOI"
    r"|\[AUTHOR NAME(?:\(S\))?\]|\[Confirm|\[NAME OF TOOL / SERVICE\]|\[REASON\]"
    r"|\[Add acknowledgements|\[FULL BIOGRAPHY[^\]]*\]|\[HUMAN ACTION REQUIRED\]|PENDING AUTHOR",
    re.IGNORECASE,
)
WORD_NS = {"w": "http://schemas.openxmlformats.org/wordprocessingml/2006/main"}


class MetadataPending(ValueError):
    """Only author-supplied information is missing."""


def require_metadata(condition, detail):
    if not condition:
        raise MetadataPending(detail)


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
        names = [Path(name) for name in bundle.namelist()]
        require(len({p.stem.casefold() for p in names}) == len(names), "Duplicate filename stems")
        require(all(p.suffix.lower() not in {".pdf", ".bbl"} or p.name in FIGURES for p in names),
                "Manuscript PDF or BBL in source bundle")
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
        author = re.search(r"^Author:\s*(.+)$", run(["pdfinfo", "-enc", "UTF-8", str(PREVIEW)]), re.M)
        expected = re.search(r"\\maketitle\s*\\hypersetup\{pdfauthor=\{([^{}]+)\}\}", flat_main())
        require(author and expected and author[1].strip() == expected[1]
                and author[1].isprintable() and not re.search(r"[\u2c20\ufffd\ufeff]", author[1]),
                "Missing, stale or corrupted PDF author metadata")
        rebuilt = run(["pdftotext", "-layout", str(target / "main.pdf"), "-"])
        packaged = run(["pdftotext", "-layout", str(PREVIEW), "-"])
        require(rebuilt == packaged and "??" not in packaged, "Packaged PDF text differs or has broken refs")
        require("Cache budgets alone cannot isolate memory bottlenecks" in packaged
                and "abstract.tex" not in packaged, "CAS failed to render the abstract")
        aux = (target / "main.aux").read_text(encoding="utf-8")
        citations = re.findall(r"\\citation\{([^}]+)\}", aux)
        ordered = list(dict.fromkeys(key for group in citations for key in group.split(",")))
        keys = re.findall(r"\\bibcite\{([^}]+)\}", aux)
        require(len(keys) == 35 and keys == ordered, "Expected 35 references in citation order")
    return summary + ", unique stems, clean preview author, 35 citations in order"


def placeholders():
    texts = {name: (EM_SOURCE / name).read_text(encoding="utf-8")
             for name in ("main.tex", "references.bib")}
    texts["cover_letter.md"] = (PACKAGE / "cover_letter.md").read_text(encoding="utf-8")
    texts["highlights.txt"] = (PACKAGE / "highlights.txt").read_text(encoding="utf-8")
    texts["vitae.txt"] = (PACKAGE / "vitae.txt").read_text(encoding="utf-8")
    if (PACKAGE / "zenodo_upload_manifest.md").is_file():
        texts["zenodo_upload_manifest.md"] = (PACKAGE / "zenodo_upload_manifest.md").read_text(encoding="utf-8")
    for name in ("README.md", "CITATION.cff"):
        texts[name] = (ROOT / name).read_text(encoding="utf-8")
    found = [f"{name}: {', '.join(sorted(set(PLACEHOLDERS.findall(text))))}"
             for name, text in texts.items() if PLACEHOLDERS.search(text)]
    if not found:
        for name in ("README.md", "CITATION.cff", "main.tex", "references.bib", "cover_letter.md"):
            ids = set(re.findall(r"10\.5281/zenodo\.\d+\b", texts[name]))
            require(len(ids) == 1, f"{name} needs the Zenodo version DOI")
            if name == "README.md":
                expected = ids
            require(ids == expected, f"Zenodo DOI mismatch in {name}")
    require_metadata(not found, "; ".join(found))
    return "No blocked tokens in submission text"


def abstract():
    source = (EM_SOURCE / "abstract.tex").read_text(encoding="utf-8")
    paper_source = (PAPER / "abstract.tex").read_text(encoding="utf-8")
    main_source = (EM_SOURCE / "main.tex").read_text(encoding="utf-8")
    lock = json.loads((PAPER / "numbers_lock.json").read_bytes())
    require(source == paper_source and r"\input{abstract}" in (PAPER / "main.tex").read_text(encoding="utf-8"),
            "Compiled abstract differs from paper/abstract.tex")
    # Confirm compiled EM main.tex inlines abstract.tex cleanly or matches lock.
    require(lock["abstract"].split()[:5] == ["Cache", "budgets", "alone", "cannot", "isolate"]
            and "Cache budgets alone cannot isolate" in source, "Abstract text diverges from numbers_lock.json")
    count = len(lock["abstract"].split())
    source_words = len(re.sub(r"\s+", " ", source.strip().splitlines()[-1]).split())
    require(count <= 250 and source_words <= 250 and not re.search(r"\\[a-z]*cite\w*\b", source, re.I),
            f"{count}/{source_words} words or a citation detected")
    return f"{count}/250 words; 0 citations"


def keywords():
    source = (EM_SOURCE / "main.tex").read_text(encoding="utf-8")
    text, = re.findall(r"\\begin\{keywords\}(.*?)\\end\{keywords\}", source, re.S)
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
    require_metadata(not PLACEHOLDERS.search(text),
            "No confirmed biographies supplied; editable slots are within the length limit")
    return f"{len(blocks)} bios, word counts {counts}"


def figures():
    generator = ast.parse((PAPER / "scripts/build_assets.py").read_text(encoding="utf-8"))
    require(not any(isinstance(node, ast.Attribute) and node.attr == "suptitle"
                    for node in ast.walk(generator)), "Figure generator has an overall title call")
    require(not re.search(r"\bType\s+3\b", run(["pdffonts", str(PREVIEW)])),
            "Type 3 font in manuscript preview")
    for name in FIGURES:
        figure = PAPER / "submission_figures" / name
        require(figure.read_bytes() == (EM_SOURCE / name).read_bytes(), f"{name} differs in the bundle")
        fonts = run(["pdffonts", str(figure)]).splitlines()[2:]
        require(bool(fonts) and all(re.search(r"Arial\S*\s+(?:CID )?TrueType\s+\S+\s+yes\b", row)
                                   for row in fonts), f"{name} has missing or non-embedded Arial TrueType fonts")
    # Inspect the actual LaTeX scaling, including the Draw.io subscripts.
    pages = []
    with pymupdf.open(PREVIEW) as pdf:
        for page in pdf:
            spans = [s for block in page.get_text("dict", clip=pymupdf.INFINITE_RECT())["blocks"]
                     for line in block.get("lines", []) for s in line["spans"]
                     if "Arial" in s["font"] and s["text"].strip()]
            if not spans:
                continue
            require(min(s["size"] for s in spans) >= 7.2 and
                    all(page.rect.contains(s["bbox"]) for s in spans),
                    f"Figure text too small or out of bounds on page {page.number + 1}")
            pages.extend(re.findall(r"Figure (\d+):", page.get_text()))
    require(pages == [str(i) for i in range(1, len(FIGURES) + 1)], "Figure captions out of sequence")
    definitions = set(re.findall(r"study@(\w+)\\endcsname", (EM_SOURCE / "study_values.tex").read_text(encoding="utf8")))
    uses = set(re.findall(r"\\StudyValue\{(\w+)\}", "\n".join(
        p.read_text(encoding="utf8") for p in EM_SOURCE.glob("*.tex") if p.name != "study_values.tex")))
    require(definitions == uses, f"Unused or missing study macros: {sorted(definitions ^ uses)}")
    return "7/7 embedded Arial, finished type >= 7.2 pt, ordered captions, zero unused study macros"


def author_declarations():
    letter = (PACKAGE / "cover_letter.md").read_text(encoding="utf-8")
    expected = [re.sub(r"^(?:# |- )", "", line).replace("**", "")
                for line in letter.splitlines() if line.strip()]
    require(docx_paragraphs(PACKAGE / "cover_letter.docx") == expected, "Cover letter Word/text mismatch")
    digest = re.search(r"10\.5281/zenodo\.\d+\b",
                       (EM_SOURCE / "references.bib").read_text(encoding="utf-8"))
    require_metadata(not PLACEHOLDERS.search(letter) and digest is not None,
            "Author approvals, declarations and permanent artifact identifier await confirmation")
    return "Draft markers absent and Zenodo identifier present; confirm actual portal attachments"


def command(*args):
    return run(list(args), cwd=ROOT).strip() or "No differences"


def frozen_runtime():
    tag = "v1.0-experiments-frozen"
    if (ROOT / "deposit-epoch.txt").is_file() and not (ROOT / ".git").exists():
        import hashlib
        code = ROOT / "hermes-v1.0-experiments-frozen-code.zip"
        require(hashlib.sha256(code.read_bytes()).hexdigest() ==
                "de76930205abb9c968d1b6a0c91715304d480953bbf148bc68d9b7af157ed841",
                "Frozen code archive mismatch")
        with ZipFile(code) as bundle:
            require(bundle.comment.decode() == "9ddee8be4bb62327be79731d4977203f4d9dd68c",
                    "Frozen archive commit mismatch")
            for name in bundle.namelist():
                if name.endswith(".py"):
                    require((ROOT / name).read_bytes() == bundle.read(name), f"Changed {name}")
        lock = json.loads((PAPER / "numbers_lock.json").read_bytes())
        for key, record in lock["sources"].items():
            raw = (ROOT / record["path"]).read_bytes()
            if record.get("line_endings") == "LF":
                raw = raw.replace(b"\r\n", b"\n")
            if key == "rope_preregistration":
                entry = raw.decode().split("## 108.", 1)[1].split("\n## ", 1)[0]
                line, = (l for l in entry.splitlines() if l.startswith("**Task A execution status"))
                raw = line.encode()
            require(hashlib.sha256(raw).hexdigest() == record["sha256"], f"Changed {key}")
        return "Tagged code archive, runtime files and locked evidence digests verified"
    require(command("git", "rev-parse", tag + "^{}") == "9ddee8be4bb62327be79731d4977203f4d9dd68c",
            "Experiment tag points at a different commit")
    # Compare every historical evidence path. Permit only the two pinned new receipts.
    lock = json.loads((PAPER / "numbers_lock.json").read_bytes())
    from hashlib import sha256
    additions = set()
    for key in ("session_a", "session_a_receipt"):
        record = lock["sources"][key]
        require(sha256((ROOT / record["path"]).read_bytes()).hexdigest() == record["sha256"], key)
        additions.add("A\t" + record["path"])
    changes = run(["git", "diff", "--name-status", tag, "--", "inference", "models", "evidence",
                   "scripts/streaming_memory_model.py", ":(glob)**/calibration.json"], cwd=ROOT)
    require(set(changes.splitlines()) <= additions, "Frozen evidence or runtime drift")
    return "Frozen paths unchanged, separate Session A digests verified"


def run_checks():
    checks = [
        ("Flat LaTeX/BibTeX and source ZIP", flat_bundle),
        ("Zero placeholder leaks", placeholders),
        ("Abstract length and citations", abstract),
        ("Keywords", keywords),
        ("Research Highlights", highlights),
        ("Vitae length and completeness", vitae),
        ("Standalone figure fonts and titles", figures),
        ("Author declarations and deposit", author_declarations),
        ("Locked numbers", lambda: command(sys.executable, "-B", "scripts/lock_paper_numbers.py", "--check")),
        ("Reproducible assets", lambda: command(sys.executable, "-B", "paper/scripts/build_assets.py", "--check")),
        ("Freeze-tag runtime and evidence", frozen_runtime),
    ]
    results = {}
    for name, check in checks:
        try:
            result, detail = "PASS", check()
        except MetadataPending as error:
            result, detail = "HOLD", str(error)
        except (OSError, ValueError, subprocess.CalledProcessError) as error:
            result, detail = "FAIL", str(error)
        detail = " ".join(detail.split()).replace("|", r"\|")
        results[name] = (result, detail)
    return results


def pending_human_gates():
    notes = []
    vitae_text = (PACKAGE / "vitae.txt").read_text(encoding="utf-8")
    blocks = [s.splitlines() for s in vitae_text.strip().split("\n\n") if s.strip()]
    for block in blocks:
        wc = len(" ".join(block[1:]).split())
        if wc < 35:
            notes.append(f"{block[0]} full bio pending ({wc} words)")
    cff = (ROOT / "CITATION.cff").read_text(encoding="utf-8")
    if "Diwei" not in cff:
        notes.append("CITATION.cff and Ref [35] await v2.1 Zenodo sync")
    photos = [PACKAGE / f"Author{i}_photo.jpg" for i in range(1, len(blocks) + 1)]
    if not all(p.is_file() for p in photos):
        notes.append("Author passport photos pending before EM upload")
    return notes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--strict-preupload", action="store_true",
                        help="Fail if human pre-upload gates (full bios, photos, v2.1 Zenodo sync) are pending")
    args = parser.parse_args()
    results = run_checks()
    print("| Check | Result | Detail |\n|---|---|---|")
    for name, (result, detail) in results.items():
        print(f"| {name} | {result} | {detail} |")
    gates = pending_human_gates()
    for note in gates:
        print(f"[PENDING HUMAN GATE] {note}")
    failed = any(status != "PASS" for status, _ in results.values())
    if args.strict_preupload and gates:
        failed = True
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
