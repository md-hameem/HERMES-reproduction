"""Verify the flat Zenodo download and materialize the read-only study inputs."""
from hashlib import sha256
from pathlib import Path
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
CODE = "hermes-v1.0-experiments-frozen-code.zip"
BUNDLE = "hermes-manuscript-repro-bundle.zip"
PARENT = "evidence/archives/streaming-memory-32g-2026-12-11/"
CHILD = "evidence/archives/streaming-memory-completion-32g-2026-12-11/"
PAYLOADS = [PARENT + n for n in ("run.zip", "archive.json", "prepared.json")] + [
    "evidence/archives/path-b-32g-2026-12-13/path_b_32g_run.zip",
    CHILD + "completion_run.zip", CHILD + "completion_archive.json", "paper/numbers_lock.json"]


def install(name, raw):
    path = ROOT / name
    if path.resolve() != path.absolute() or not path.resolve().is_relative_to(ROOT):
        raise ValueError(name)
    if path.exists():
        if path.read_bytes() != raw:
            raise ValueError(f"Conflicting file: {name}")
        return
    path.parent.mkdir(exist_ok=True, parents=True)
    with path.open("xb") as output:
        output.write(raw)


def main():
    if (ROOT / ".git").exists() or not (ROOT / "deposit-epoch.txt").is_file():
        raise SystemExit("Extract the companion into a fresh deposit directory.")
    checks = (ROOT / "SHA256SUMS.txt").read_bytes()
    expected = {name: digest for digest, name in
                (line.split() for line in checks.decode().splitlines())}
    if set(expected) != {CODE, BUNDLE, *(Path(p).name for p in PAYLOADS)}:
        raise ValueError("Unexpected deposit inventory")
    for name, digest in expected.items():
        if sha256((ROOT / name).read_bytes()).hexdigest() != digest:
            raise ValueError(f"Bad digest: {name}")
    with ZipFile(ROOT / BUNDLE) as z:
        for name in z.namelist():
            install(name, z.read(name))
    with ZipFile(ROOT / CODE) as z:
        for name in z.namelist():
            if name.endswith(".py"):
                install(name, z.read(name))
    for path in PAYLOADS:
        install(path, (ROOT / Path(path).name).read_bytes())
    install("paper/submission_package/SHA256SUMS.txt", checks)
    print("Verified all deposit payloads and installed offline inputs.")


if __name__ == "__main__":
    main()
