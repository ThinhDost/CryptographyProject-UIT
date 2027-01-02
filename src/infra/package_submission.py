"""
Clean Submission ZIP Packager (Defense-in-Depth Artifact Packaging)
Responsible: TV3 (Infra, Robustness & Post-Quantum Cryptography Engineer)

Creates a clean, reproducible project submission archive containing source code,
tests, Docker configuration, documentation, and audited Evidence Corpora while
strictly excluding private keys (``signing.key``, ``*.key``, ``*.pem``),
credentials (``.env``, ``team-hub/``), virtual environments (``.venv/``),
cached datasets, and temporary runtime state (``checkpoint/``, ``output/``).
"""
from __future__ import annotations

import argparse
import hashlib
import zipfile
from pathlib import Path
from typing import Dict, List, Set, Tuple

INCLUDED_ROOT_FILES: Set[str] = {
    "README.md",
    "requirements.txt",
    "pytest.ini",
    "docker-compose.yml",
    ".gitignore",
    "sfl.cmd",
}

INCLUDED_ROOT_DIRS: Set[str] = {
    "src",
    "tests",
    "docker",
    "scripts",
    "experiments",
    "models",
    "evidence",
    "docs",
    "slides",
}

EXCLUDED_DIR_NAMES: Set[str] = {
    ".git",
    ".venv",
    "venv",
    "env",
    "__pycache__",
    ".pytest_cache",
    "team-hub",
    "output",
    "checkpoint",
    "checkpoints",
    "data",
    "tmp",
    "scratch",
}

EXCLUDED_SUFFIXES: Set[str] = {
    ".key",
    ".pem",
    ".p12",
    ".pfx",
    ".pyc",
    ".pyo",
    ".lock",
    ".log",
    ".sqlite",
    ".sqlite3",
    ".npz",
    ".zip",
}

EXCLUDED_EXACT_NAMES: Set[str] = {
    ".env",
    "signing.key",
    "exampleL2.py",
    "examplePQC.py",
    "ANTIGRAVITY_HANDOFF.md",
}


def is_excluded(rel_path: Path) -> bool:
    """Return True if a repository-relative path must never enter a submission archive."""
    parts = set(rel_path.parts)
    if parts & EXCLUDED_DIR_NAMES:
        return True
    name = rel_path.name
    if name in EXCLUDED_EXACT_NAMES or name.startswith(".env."):
        return True
    if rel_path.suffix.lower() in EXCLUDED_SUFFIXES:
        return True
    return False


def collect_submission_files(repo_root: Path) -> List[Path]:
    """Collect sorted repository-relative paths eligible for a clean submission ZIP."""
    repo_root = repo_root.resolve()
    selected: List[Path] = []

    for root_file in sorted(INCLUDED_ROOT_FILES):
        candidate = repo_root / root_file
        if candidate.is_file():
            rel = candidate.relative_to(repo_root)
            if not is_excluded(rel):
                selected.append(rel)

    for dir_name in sorted(INCLUDED_ROOT_DIRS):
        base = repo_root / dir_name
        if not base.is_dir():
            continue
        for item in sorted(base.rglob("*")):
            if not item.is_file():
                continue
            rel = item.relative_to(repo_root)
            if not is_excluded(rel):
                selected.append(rel)

    return selected


def build_submission_zip(repo_root: Path, output_zip: Path) -> Dict[str, object]:
    """Package allowlisted project files into a clean ZIP archive and return archive stats."""
    repo_root = repo_root.resolve()
    output_zip = output_zip.resolve()
    files = collect_submission_files(repo_root)
    if not files:
        raise ValueError(f"No eligible project files found under {repo_root}")

    output_zip.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(output_zip, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for rel in files:
            zf.write(repo_root / rel, arcname=rel.as_posix())

    sha256_hex = hashlib.sha256(output_zip.read_bytes()).hexdigest()
    return {
        "output_zip": str(output_zip),
        "file_count": len(files),
        "size_bytes": output_zip.stat().st_size,
        "sha256": sha256_hex,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Package a clean, secret-free submission ZIP.")
    parser.add_argument("--root", type=Path, default=Path("."))
    parser.add_argument("--output", type=Path, default=Path("output/NT219-SecureFL-submission.zip"))
    parser.add_argument("--dry-run", action="store_true", help="List files without writing a ZIP archive.")
    args = parser.parse_args()

    if args.dry_run:
        files = collect_submission_files(args.root)
        print(f"Tổng số tệp sẽ đóng gói (dry-run): {len(files)}")
        for rel in files:
            print(f"  + {rel.as_posix()}")
        return 0

    stats = build_submission_zip(args.root, args.output)
    print(f"Đã đóng gói thành công: {stats['output_zip']}")
    print(f"Số tệp: {stats['file_count']} | Dung lượng: {stats['size_bytes']} bytes | SHA-256: {stats['sha256']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
