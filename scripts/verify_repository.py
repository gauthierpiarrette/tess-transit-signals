"""Verify the public file inventory, hashes, links and reproduced numerical results.

Run without Python dependencies for inventory checks, from a Git checkout or
an extracted source archive. NumPy is needed only when
--reproduced is supplied. Maintainers can refresh the outer file manifest with
--update-manifest after reviewing intentional changes; the inner frozen
supplement manifest remains untouched.
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
import math
import os
import re
import shutil
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "SHA256SUMS.txt"
ROOT_FILES = {"README.md", "CITATION.cff", "LICENSE", "DATA_LICENSE.txt", "requirements.txt", ".gitignore", ".gitattributes", "SHA256SUMS.txt"}
CODE_FILES = {"scripts/verify_repository.py", ".github/workflows/verify.yml"}
REPORT = "report/Piarrette_Two_TESS_Transit_Signals_v1.1.pdf"
PRIVATE_NAMES = {".env", ".aws", ".ssh", "credentials", "AFTER_PUBLICATION.txt", "ZENODO_UPLOAD.txt", "ZENODO_METADATA.json", "VALIDATION.txt"}
SECRET_PATTERNS = {
    "private key": re.compile(r"-----BEGIN (?:RSA |EC |OPENSSH |DSA )?PRIVATE KEY-----"),
    "GitHub token": re.compile(r"\b(?:gh[pousr]_[A-Za-z0-9]{30,}|github_pat_[A-Za-z0-9_]{40,})\b"),
    "API key": re.compile(r"\bsk-(?:proj-)?[A-Za-z0-9_-]{40,}\b"),
}


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def inventory() -> list[str]:
    # Never use an enclosing repository when this release came from Download ZIP.
    if (ROOT / ".git").exists() and shutil.which("git"):
        result = subprocess.run(["git", "ls-files", "--cached", "--others", "--exclude-standard", "-z"],
                                cwd=ROOT, check=True, capture_output=True)
        return sorted(set(result.stdout.decode().rstrip("\0").split("\0")))
    ignored_dirs = {".git", ".venv", "venv", "__pycache__", ".pytest_cache", ".mypy_cache", ".ruff_cache"}
    generated_dirs = {"build", "reproduced", "refit_output", "supplement/reproduced", "supplement/refit_output",
                      "reproduced_new_sectors", "reextracted", "supplement/reproduced_new_sectors", "supplement/reextracted"}
    ignored_suffixes = (".pyc", ".pyo", ".aux", ".log", ".out", ".fls", ".fdb_latexmk", ".synctex.gz")
    files = []
    for directory, dirs, names in os.walk(ROOT):
        base = Path(directory)
        retained = []
        for name in dirs:
            path = base / name
            rel = path.relative_to(ROOT).as_posix()
            if name in ignored_dirs or rel in generated_dirs or name.endswith(".egg-info"):
                continue
            if path.is_symlink():
                raise ValueError(f"Unexpected directory symlink: {rel}")
            retained.append(name)
        dirs[:] = retained
        for name in names:
            rel = (base / name).relative_to(ROOT).as_posix()
            if name == ".DS_Store" or name.endswith(ignored_suffixes) or rel == "supplement/report.pdf":
                continue
            files.append(rel)
    return sorted(files)


def read_manifest(path: Path) -> dict[str, str]:
    entries = {}
    for line in path.read_text().splitlines():
        sha, name = line.split("  ", 1)
        if not re.fullmatch(r"[a-f0-9]{64}", sha) or name in entries:
            raise ValueError(f"Invalid checksum entry in {path.name}")
        if Path(name).is_absolute() or ".." in Path(name).parts:
            raise ValueError(f"Unsafe path in {path.name}")
        entries[name] = sha
    return entries


def check_scope(files: list[str]) -> None:
    inner = read_manifest(ROOT / "supplement/SHA256SUMS.txt")
    allowed = ROOT_FILES | CODE_FILES | {REPORT, "supplement/SHA256SUMS.txt"} | {f"supplement/{p}" for p in inner}
    unexpected = set(files) - allowed
    required = allowed - {"SHA256SUMS.txt"}
    missing = required - set(files)
    if unexpected or missing:
        raise ValueError(f"Unexpected files: {sorted(unexpected)}; missing files: {sorted(missing)}")
    for name in files:
        path = ROOT / name
        if path.is_symlink() or not path.is_file():
            raise ValueError(f"Expected a regular file: {name}")
        if PRIVATE_NAMES.intersection(path.relative_to(ROOT).parts):
            raise ValueError(f"Private file in public inventory: {name}")
        if path.suffix in {".fits", ".pdf", ".png"}:
            continue
        content = path.read_text()
        for label, pattern in SECRET_PATTERNS.items():
            if pattern.search(content):
                raise ValueError(f"Possible {label} in {name}; value withheld")
        if re.search(r"/(?:Users|home)/[A-Za-z0-9_.-]+/", content):
            raise ValueError(f"Local author path in {name}")
        if path.suffix == ".py":
            ast.parse(content, filename=name)
        if path.suffix == ".json":
            json.loads(content)
    for name, expected in inner.items():
        if digest(ROOT / "supplement" / name) != expected:
            raise ValueError(f"Frozen supplement has changed: {name}")
    readme = (ROOT / "README.md").read_text()
    for link in re.findall(r"\]\(([^)]+)\)", readme):
        if "://" in link or link.startswith(("mailto:", "#")):
            continue
        if not (ROOT / link.split("#", 1)[0]).exists():
            raise ValueError(f"Broken README link: {link}")
    if not (ROOT / REPORT).read_bytes().startswith(b"%PDF-"):
        raise ValueError("Report is not a PDF")


def compare_json(expected, actual, path="root") -> None:
    if isinstance(expected, dict):
        if not isinstance(actual, dict) or expected.keys() != actual.keys():
            raise ValueError(f"JSON keys differ at {path}")
        for key in expected:
            compare_json(expected[key], actual[key], f"{path}.{key}")
    elif isinstance(expected, list):
        if not isinstance(actual, list) or len(expected) != len(actual):
            raise ValueError(f"JSON list differs at {path}")
        for i, (left, right) in enumerate(zip(expected, actual)):
            compare_json(left, right, f"{path}[{i}]")
    elif isinstance(expected, (int, float)) and not isinstance(expected, bool):
        if not isinstance(actual, (int, float)) or not math.isclose(expected, actual, rel_tol=1e-9, abs_tol=1e-8):
            raise ValueError(f"Numerical result differs at {path}")
    elif expected != actual:
        raise ValueError(f"Value differs at {path}")


def check_reproduction(directory: Path) -> None:
    import numpy as np

    reference = ROOT / "supplement/derived"
    count = 0
    for path in sorted(reference.iterdir()):
        actual = directory / path.name
        if path.suffix == ".json":
            compare_json(json.loads(path.read_text()), json.loads(actual.read_text()), path.name)
        elif path.suffix == ".csv":
            if path.read_text().splitlines()[0] != actual.read_text().splitlines()[0]:
                raise ValueError(f"CSV columns differ: {path.name}")
            np.testing.assert_allclose(np.loadtxt(actual, delimiter=",", skiprows=1),
                                       np.loadtxt(path, delimiter=",", skiprows=1), rtol=1e-9, atol=1e-8,
                                       err_msg=path.name)
        elif path.suffix == ".tex":
            if path.read_text() != actual.read_text():
                raise ValueError(f"Formatted table differs: {path.name}")
        else:
            continue
        count += 1
    print(f"PASS: {count} reproduced numerical files match the frozen reference (within stated tolerances).")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--update-manifest", action="store_true")
    parser.add_argument("--reproduced", type=Path)
    args = parser.parse_args()
    files = inventory()
    check_scope(files)
    payload = [p for p in files if p != "SHA256SUMS.txt"]
    if args.update_manifest:
        MANIFEST.write_text("".join(f"{digest(ROOT / p)}  {p}\n" for p in payload))
        print(f"Updated outer manifest for {len(payload)} reviewed public files.")
    expected = read_manifest(MANIFEST)
    if set(expected) != set(payload):
        raise ValueError("Public file inventory differs from outer manifest")
    for name, sha in expected.items():
        if digest(ROOT / name) != sha:
            raise ValueError(f"Public file hash differs: {name}")
    print(f"PASS: {len(payload)} public files; both manifests; scope; source syntax; JSON; README links; credential-pattern scan.")
    if args.reproduced:
        check_reproduction(args.reproduced)


if __name__ == "__main__":
    main()
