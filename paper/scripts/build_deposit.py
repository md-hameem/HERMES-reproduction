"""Build the two Zenodo ZIPs locally and regenerate the deposit inventory."""
import hashlib
import io
import json
import subprocess
from pathlib import Path
from zipfile import ZipFile, ZipInfo, ZIP_DEFLATED

ROOT = Path(__file__).resolve().parents[2]
PACKAGE = ROOT / "paper/submission_package"
OUT = PACKAGE / "deposit"
TAG = "v1.0-experiments-frozen"
CODE = "hermes-v1.0-experiments-frozen-code.zip"
BUNDLE = "hermes-manuscript-repro-bundle.zip"
PRIMARY = ("parent", "completion", "prepared", "parent_receipt", "completion_receipt")
VIDEO = {".mp4", ".mov", ".avi", ".mkv", ".webm", ".mpeg", ".mpg", ".m4v", ".wmv", ".flv", ".ts"}


def inspect_archive(raw):
    with ZipFile(io.BytesIO(raw)) as z:
        if z.testzip() is not None:
            raise ValueError("Archive CRC error")
        for name in z.namelist():
            ext = Path(name).suffix.lower()
            if ext in VIDEO:
                raise ValueError(name)
            if ext == ".zip":
                inspect_archive(z.read(name))


def main():
    lock = ROOT / "paper/numbers_lock.json"
    sources = json.loads(lock.read_bytes())["sources"]
    OUT.mkdir(exist_ok=True)
    raw = subprocess.check_output(["git", "archive", "--format=zip", TAG, "--", "LICENSE", "README.md",
        "inference", "scripts", "video_qa", "eval", "requirements_cpu.txt", "requirements_kaggle.txt",
        "requirements_llava.txt", "requirements_qwen.txt"], cwd=ROOT)
    if hashlib.sha256(raw).hexdigest() != "de76930205abb9c968d1b6a0c91715304d480953bbf148bc68d9b7af157ed841":
        raise ValueError("Frozen code export differs")
    (OUT / CODE).write_bytes(raw)
    members = {v["path"] for k, v in sources.items() if k not in PRIMARY}
    members.update(p.relative_to(ROOT).as_posix() for p in ROOT.glob("scripts/*path_b*.py")
                   if not p.name.startswith("test_"))
    members.update(["scripts/path_b_matrix.json", "notebooks/executed/2026-12-13_hermes-path-b-v2-32g.ipynb"])
    members.update(["README.md", "LICENSE", "THIRD_PARTY_NOTICES.md", "CITATION.cff", "requirements-cpu.txt",
                    "assets/overview.png", "results/kaggle/streamingbench_50_video_statistics.csv",
                    "scripts/screen_streaming_config.py", "scripts/test_screen_streaming_config.py",
                    "scripts/eval_faketensor_baseline.py", "scripts/prepare_offline.py",
                    "scripts/lock_paper_numbers.py", "scripts/verify_artifact.py"])
    members.update("paper/" + f for f in ("main.tex", "abstract.tex", "study_values.tex", "references.bib",
                   "cas-sc.cls", "cas-common.sty", "OUTLINE.md", "MATH_SPEC.md"))
    for pattern in ("paper/figure_sources/*.*", "paper/figures/*.pdf", "paper/figures/fig1.png", "paper/submission_figures/*.pdf", "paper/tables/*.tex",
                    "paper/scripts/*.py", "paper/submission_package/em_source/*.*",
                    "paper/submission_package/*.docx", "paper/submission_package/manuscript_preview.pdf",
                    "paper/submission_package/neurocomputing_em_source.zip", "paper/submission_package/cover_letter.md",
                    "paper/submission_package/highlights.txt", "paper/submission_package/vitae.txt"):
        members.update(p.relative_to(ROOT).as_posix() for p in ROOT.glob(pattern) if p.is_file())
    stamp = subprocess.check_output(["git", "log", "-1", "--format=%ct", "--",
                                     "paper/main.tex", "paper/references.bib"], cwd=ROOT).strip()
    with ZipFile(OUT / BUNDLE, "w") as z:
        z.writestr(ZipInfo("deposit-epoch.txt"), stamp)
        for name in sorted(members):
            content = (ROOT / name).read_bytes()
            if name == "docs/research_log.md":
                section = content.decode().split("## 108.", 1)[1].split("\n## ", 1)[0]
                timing = next(line for line in content.decode().splitlines() if "per-call medians of" in line)
                content = ("## 108." + section + "\n## 157. CPU timing\n" + timing + "\n").encode()
            z.writestr(ZipInfo(name), content, ZIP_DEFLATED)
    paths = [OUT / CODE, ROOT / sources["session_a"]["path"], *(ROOT / sources[k]["path"] for k in PRIMARY), lock, OUT / BUNDLE]
    rows, sums = [], []
    for path in paths:
        content = path.read_bytes()
        if path.suffix == ".zip":
            inspect_archive(content)
        h = hashlib.sha256(content).hexdigest()
        sums.append(f"{h}  {path.name}")
        rows.append(f"| {path.name} | {len(content):,} | {h} | {path.relative_to(ROOT).as_posix()} |")
    (PACKAGE / "SHA256SUMS.txt").write_text("\n".join(sums)+"\n", encoding="utf8", newline="\n")
    manifest = PACKAGE / "zenodo_upload_manifest.md"
    first, _, rest = manifest.read_text(encoding="utf8").split("<!-- payloads -->")
    manifest.write_text(first + "<!-- payloads -->\n" + "\n".join(rows) + "\n<!-- payloads -->" + rest,
                        encoding="utf8", newline="\n")
    print("\n".join(rows))


if __name__ == "__main__":
    main()
