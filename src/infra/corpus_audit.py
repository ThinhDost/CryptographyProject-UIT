"""
Evidence Corpus Auditor & Provenance Indexer (Flow F14 / Touchpoint T8)
Responsible: TV3 (Infra, Robustness & Post-Quantum Cryptography Engineer)

Audits all 6 official Evidence Corpora under ``evidence/``:
- D1: Participants & Dataset Partitioning (``d1_participants``)
- D2: Local Training Dynamics (``d2_local_training``)
- D3: SecAgg+ Masking & Dropout Recovery (``d3_secagg``)
- D6: Privacy Inversion Attacks — DLG SSIM/PSNR (``d6_privacy_attacks``)
- D7: Poisoning Robustness & Validation Gate (``d7_robustness_poisoning``)
- D8: PQC ML-DSA-65 Provenance & Anti-Rollback (``d8_pqc_provenance``)

Design invariants:
1. Strict JSON validation rejecting IEEE-754 ``NaN``, ``Infinity``, ``-Infinity``.
2. Recursive detection of ``null`` fields so incomplete measurements are never hidden.
3. Explicit separation of ``synthetic`` control records vs ``real`` MedMNIST runs.
4. SHA-256 content hashing and atomic index persistence via ``FileLock`` + ``os.replace``.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import subprocess
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from filelock import FileLock

from src.infra.corpus_recorder import verify_hash_chain

CORPUS_FOLDERS: Dict[str, str] = {
    "D1": "d1_participants",
    "D2": "d2_local_training",
    "D3": "d3_secagg",
    "D6": "d6_privacy_attacks",
    "D7": "d7_robustness_poisoning",
    "D8": "d8_pqc_provenance",
}


def _reject_non_finite_constant(token: str) -> Any:
    """Strict JSON constant hook that rejects NaN / Infinity / -Infinity."""
    raise ValueError(f"Non-finite JSON constant detected: {token}")


def _scan_value(value: Any, path: str, null_paths: List[str], non_finite_paths: List[str]) -> None:
    """Recursively scan parsed JSON objects for null or non-finite numeric values."""
    if value is None:
        null_paths.append(path)
        return
    if isinstance(value, float) and not math.isfinite(value):
        non_finite_paths.append(path)
        return
    if isinstance(value, dict):
        for key, item in value.items():
            child_path = f"{path}.{key}" if path else str(key)
            _scan_value(item, child_path, null_paths, non_finite_paths)
    elif isinstance(value, list):
        for idx, item in enumerate(value):
            _scan_value(item, f"{path}[{idx}]", null_paths, non_finite_paths)


def _normalize_records(parsed: Any) -> List[Dict[str, Any]]:
    """Normalize a JSON file payload (object or list of objects) into a list of records."""
    if isinstance(parsed, dict):
        return [parsed]
    if isinstance(parsed, list) and all(isinstance(item, dict) for item in parsed):
        return parsed
    raise ValueError("Evidence JSON must be a JSON object or a list of JSON objects.")


def _classify_source(records: List[Dict[str, Any]]) -> str:
    """Classify whether records come from synthetic controls, real runs, or mixed sources."""
    if not records:
        return "empty"
    has_synthetic = False
    has_real = False
    for record in records:
        src = str(record.get("input_source", "")).lower()
        if src.startswith("synthetic"):
            has_synthetic = True
        else:
            has_real = True
    if has_synthetic and has_real:
        return "mixed"
    return "synthetic" if has_synthetic else "real"


def _extract_round_ids(records: List[Dict[str, Any]]) -> List[int]:
    """Collect sorted unique integer round_id values from evidence records."""
    rounds = set()
    for record in records:
        raw = record.get("round_id", record.get("round"))
        if type(raw) is int:
            rounds.add(raw)
    return sorted(rounds)


def get_git_commit(repo_root: Path) -> str:
    """Return short HEAD commit hash if inside a Git repo, otherwise 'unknown'."""
    try:
        completed = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=str(repo_root),
            capture_output=True,
            text=True,
            timeout=5,
            check=True,
        )
        return completed.stdout.strip() or "unknown"
    except Exception:
        return "unknown"


def audit_json_file(file_path: Path, base_dir: Path) -> Dict[str, Any]:
    """Audit a single JSON evidence file for integrity, schema quality, and provenance."""
    raw_bytes = file_path.read_bytes()
    sha256_hex = hashlib.sha256(raw_bytes).hexdigest()
    rel_path = file_path.relative_to(base_dir).as_posix()

    null_paths: List[str] = []
    non_finite_paths: List[str] = []
    errors: List[str] = []
    records: List[Dict[str, Any]] = []

    hash_chain_status = "UNHASHED"
    try:
        parsed = json.loads(raw_bytes.decode("utf-8"), parse_constant=_reject_non_finite_constant)
        records = _normalize_records(parsed)
        _scan_value(records, "", null_paths, non_finite_paths)
        if any("entry_hash" in rec or "prev_hash" in rec for rec in records):
            chain_ok, chain_errors = verify_hash_chain(records)
            hash_chain_status = "VALID" if chain_ok else "BROKEN"
            errors.extend(chain_errors)
    except Exception as exc:
        errors.append(str(exc))

    valid = len(errors) == 0 and len(non_finite_paths) == 0
    return {
        "path": rel_path,
        "sha256": sha256_hex,
        "size_bytes": len(raw_bytes),
        "valid": valid,
        "hash_chain_status": hash_chain_status,
        "record_count": len(records),
        "round_ids": _extract_round_ids(records),
        "data_origin": _classify_source(records) if valid else "invalid",
        "null_fields": null_paths,
        "non_finite_fields": non_finite_paths,
        "errors": errors,
    }


def audit_evidence_tree(evidence_dir: Path, repo_root: Optional[Path] = None) -> Dict[str, Any]:
    """Audit all 6 official Evidence Corpora and return a structured index document."""
    evidence_dir = evidence_dir.resolve()
    root = repo_root.resolve() if repo_root is not None else evidence_dir.parent

    corpora_summary: Dict[str, Dict[str, Any]] = {}
    total_files = 0
    total_records = 0
    invalid_files: List[str] = []
    files_with_nulls: List[str] = []

    for corpus_id, folder_name in CORPUS_FOLDERS.items():
        folder = evidence_dir / folder_name
        json_files = sorted(folder.glob("*.json")) if folder.exists() else []
        entries = [audit_json_file(path, evidence_dir) for path in json_files]

        total_files += len(entries)
        total_records += sum(item["record_count"] for item in entries)
        for item in entries:
            if not item["valid"]:
                invalid_files.append(item["path"])
            if item["null_fields"]:
                files_with_nulls.append(item["path"])

        origins = {item["data_origin"] for item in entries if item["valid"]}
        if not entries:
            status = "MISSING"
        elif any(not item["valid"] for item in entries):
            status = "INVALID"
        elif "real" in origins or "mixed" in origins:
            status = "REAL_PRESENT"
        else:
            status = "SYNTHETIC_ONLY"

        corpora_summary[corpus_id] = {
            "folder": folder_name,
            "status": status,
            "file_count": len(entries),
            "record_count": sum(item["record_count"] for item in entries),
            "files": entries,
        }

    return {
        "schema_version": "1.0",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "git_commit": get_git_commit(root),
        "audit_passed": len(invalid_files) == 0,
        "summary": {
            "total_corpora": len(CORPUS_FOLDERS),
            "corpora_with_files": sum(1 for c in corpora_summary.values() if c["file_count"] > 0),
            "corpora_with_real_data": sum(1 for c in corpora_summary.values() if c["status"] == "REAL_PRESENT"),
            "corpora_synthetic_only": sum(1 for c in corpora_summary.values() if c["status"] == "SYNTHETIC_ONLY"),
            "total_json_files": total_files,
            "total_records": total_records,
            "invalid_files": invalid_files,
            "files_with_null_fields": files_with_nulls,
        },
        "corpora": corpora_summary,
    }


def write_index_atomic(index_doc: Dict[str, Any], output_path: Path) -> Path:
    """Persist the Evidence Index JSON atomically with cross-process file locking."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(index_doc, indent=2, ensure_ascii=False, allow_nan=False)
    with FileLock(str(output_path) + ".lock"):
        with tempfile.NamedTemporaryFile(dir=str(output_path.parent), delete=False) as temp:
            temp_name = temp.name
        try:
            with open(temp_name, "w", encoding="utf-8") as handle:
                handle.write(payload)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temp_name, output_path)
        finally:
            if os.path.exists(temp_name):
                os.unlink(temp_name)
    return output_path


def format_audit_report(index_doc: Dict[str, Any]) -> str:
    """Format a concise human-readable Vietnamese audit table for terminal inspection."""
    lines = [
        "========================================================================",
        f"  KIỂM TOÁN 6 BỘ EVIDENCE CORPUS  |  Commit: {index_doc['git_commit']}",
        "========================================================================",
        f"{'Corpus':<8} {'Thư mục':<26} {'Trạng thái':<16} {'Tệp':>5} {'Bản ghi':>8}",
        "------------------------------------------------------------------------",
    ]
    for cid, info in index_doc["corpora"].items():
        lines.append(
            f"{cid:<8} {info['folder']:<26} {info['status']:<16} "
            f"{info['file_count']:>5} {info['record_count']:>8}"
        )
    summary = index_doc["summary"]
    lines.extend([
        "------------------------------------------------------------------------",
        f"Tổng cộng: {summary['total_json_files']} tệp JSON | {summary['total_records']} bản ghi | "
        f"Dữ liệu thật: {summary['corpora_with_real_data']}/6 | Chỉ synthetic: {summary['corpora_synthetic_only']}/6",
        f"Trạng thái toàn vẹn JSON (không lỗi cú pháp, không NaN/Inf): "
        f"{'ĐẠT' if index_doc['audit_passed'] else 'KHÔNG ĐẠT'}",
        "========================================================================",
    ])
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description="Audit all 6 Evidence Corpora and generate evidence/INDEX.json.")
    parser.add_argument("--evidence-dir", type=Path, default=Path("evidence"))
    parser.add_argument("--output", type=Path, default=Path("evidence/INDEX.json"))
    parser.add_argument("--strict", action="store_true", help="Exit with code 1 if any JSON file is invalid.")
    args = parser.parse_args()

    index_doc = audit_evidence_tree(args.evidence_dir)
    write_index_atomic(index_doc, args.output)
    print(format_audit_report(index_doc))
    print(f"Đã ghi chỉ mục kiểm toán tại: {args.output}")
    if args.strict and not index_doc["audit_passed"]:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
