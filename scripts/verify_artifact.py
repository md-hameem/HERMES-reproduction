"""Offline CPU audit. Exit 0 for verified science, 1 for failures, 2 for strict metadata holds."""
import argparse
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "paper/scripts"))
import flight_check

HUMAN = {"Zero placeholder leaks", "Vitae length and completeness", "Author declarations and deposit"}


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--strict", action="store_true", help="Require all human gates too")
    args = parser.parse_args()
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    lock = json.loads((ROOT / "paper/numbers_lock.json").read_bytes())
    archives = {k: v for k, v in lock["sources"].items() if v["path"].endswith(".zip")}
    failed = False
    print("Archive SHA-256", flush=True)
    for key in sorted(set(archives) | {"parent", "completion", "session_a"}):
        record = archives.get(key)
        ok = record and (ROOT / record["path"]).is_file() and digest(ROOT / record["path"]) == record["sha256"]
        print(f"{key:25} {'PASS' if ok else 'FAIL (missing or changed)'}")
        failed |= not ok
    sums = (ROOT / "paper/submission_package/SHA256SUMS.txt").read_text().splitlines()
    session = archives["session_a"]
    failed |= f"{session['sha256']}  {Path(session['path']).name}" not in sums
    for name in ("paper/numbers_lock.json", "paper/figures/fig1.png"):
        if name.endswith(".json"):
            expected, = [line.split()[0] for line in
                         (ROOT / "paper/submission_package/SHA256SUMS.txt").read_text().splitlines()
                         if line.endswith("  numbers_lock.json")]
        else:
            expected = digest(ROOT / "assets/overview.png")
        ok = digest(ROOT / name) == expected
        print(f"{name:25} {'PASS' if ok else 'FAIL'}")
        failed |= not ok
    for i in range(1, 8):
        suffix = "drawio" if i in (1, 4) else "svg"
        source = ROOT / f"paper/figure_sources/Figure_{i}.{suffix}"
        pdf = ROOT / f"paper/submission_figures/Figure_{i}.pdf"
        ok = source.is_file() and pdf.is_file() and digest(pdf) == digest(ROOT / f"paper/figures/fig{i}.pdf")
        print(f"{source.name:25} {'PASS' if ok else 'FAIL'}")
        failed |= not ok
    # Run the flight suite once. It launches both --check commands with this interpreter.
    subprocess.run([sys.executable, "-B", "scripts/test_screen_streaming_config.py"],
                   cwd=ROOT, check=True)
    results = flight_check.run_checks()
    pending = 0
    for name, (status, detail) in results.items():
        if status == "HOLD" and name in HUMAN:
            pending += 1
        elif status != "PASS":
            failed = True
        print(f"{name:38} {status}  {detail if status == 'FAIL' else ''}".rstrip())
    count = sum(status == "PASS" for status, _ in results.values())
    print(f"Flight {count}/{len(results)} PASS | {pending} pending | Artifact {'FAIL' if failed else 'PASS'}")
    if failed:
        return 1
    return 2 if pending and args.strict else 0


if __name__ == "__main__":
    raise SystemExit(main())
