"""
Evidence Corpus Recorder Module (with Tamper-Evident SHA-256 Hash-Chain & Anchoring)
Responsible: TV3 (Infra, Robustness & Post-Quantum Cryptography Engineer)

Manages and validates structured scientific evidence records across 6 official Corpora:
- D1: Participants & Dataset Partitioning
- D2: Local Training Dynamics
- D3: SecAgg+ Masking & Dropout Recovery Latency
- D6: Privacy Inversion Attacks (DLG SSIM/PSNR)
- D7: Poisoning Robustness & Validation Gate (ASR / L2 Clipping)
- D8: PQC Provenance, Manifest Signatures & Setup Metrics
"""
from __future__ import annotations

import hashlib
import json
import os
import tempfile
from datetime import datetime, timezone
from typing import Any, Dict, FrozenSet, List, Optional, Tuple

from filelock import FileLock

CORPUS_DIRECTORY_MAP = {
    "D1": "evidence/d1_participants/corpus_d1_participants.json",
    "D2": "evidence/d2_local_training/corpus_d2_local_training.json",
    "D3": "evidence/d3_secagg/corpus_d3_secagg.json",
    "D6": "evidence/d6_privacy_attacks/corpus_d6_privacy_attacks.json",
    "D7": "evidence/d7_robustness_poisoning/corpus_d7_robustness_poisoning.json",
    "D8": "evidence/d8_pqc_provenance/corpus_d8_pqc_provenance.json",
}

GENESIS_HASH: str = "0" * 64
CHAIN_FIELDS: FrozenSet[str] = frozenset({"prev_hash", "entry_hash"})


def compute_entry_hash(entry: Dict[str, Any], prev_hash: str) -> str:
    """Compute SHA-256(prev_hash || '|' || canonical_json(entry_without_chain_fields))."""
    body = {k: v for k, v in entry.items() if k not in CHAIN_FIELDS}
    canonical = json.dumps(body, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)
    return hashlib.sha256(f"{prev_hash}|{canonical}".encode("utf-8")).hexdigest()


def verify_hash_chain(
    records: List[Dict[str, Any]],
    *,
    expected_head_hash: Optional[str] = None,
) -> Tuple[bool, List[str]]:
    """
    Verify integrity of a hash-chained evidence record list.
    Detects 1-byte tampering, row deletion, row reordering, and full-chain
    recomputation (when compared against an external ``expected_head_hash`` anchor).
    """
    errors: List[str] = []
    expected_prev = GENESIS_HASH

    for idx, record in enumerate(records):
        if "prev_hash" not in record or "entry_hash" not in record:
            errors.append(f"Record #{idx} is missing prev_hash or entry_hash.")
            continue
        if record["prev_hash"] != expected_prev:
            errors.append(
                f"Record #{idx} prev_hash mismatch: expected {expected_prev[:12]}..., "
                f"got {str(record['prev_hash'])[:12]}..."
            )
        recomputed = compute_entry_hash(record, expected_prev)
        if record["entry_hash"] != recomputed:
            errors.append(
                f"Record #{idx} entry_hash tampered: expected {recomputed[:12]}..., "
                f"got {str(record['entry_hash'])[:12]}..."
            )
        expected_prev = str(record["entry_hash"])

    if expected_head_hash is not None:
        actual_head = records[-1]["entry_hash"] if records and "entry_hash" in records[-1] else GENESIS_HASH
        if actual_head != expected_head_hash:
            errors.append(
                f"Head hash anchor mismatch: expected {expected_head_hash[:12]}..., "
                f"got {str(actual_head)[:12]}..."
            )

    return len(errors) == 0, errors


class CorpusRecorder:
    """Manages the persistence of experimental evidence JSON corpora."""

    def __init__(self, base_dir: str = ".", *, enable_hash_chain: bool = False) -> None:
        self.base_dir = base_dir
        self.enable_hash_chain = enable_hash_chain

    def get_corpus_path(self, corpus_id: str) -> str:
        """Resolve absolute or relative path for a given corpus identifier."""
        rel_path = CORPUS_DIRECTORY_MAP.get(corpus_id.upper())
        if not rel_path:
            raise ValueError(f"Unknown Corpus ID: {corpus_id}. Allowed: {list(CORPUS_DIRECTORY_MAP.keys())}")
        return os.path.join(self.base_dir, rel_path)

    def record_entry(self, corpus_id: str, entry: Dict[str, Any]) -> str:
        """
        Record a single JSON evidence record into the specified corpus file.
        Automatically timestamps the entry if not already present, and links
        ``prev_hash`` / ``entry_hash`` when ``enable_hash_chain=True``.
        """
        file_path = self.get_corpus_path(corpus_id)
        os.makedirs(os.path.dirname(file_path), exist_ok=True)

        # Mỗi tiến trình giữ khóa từ lúc đọc đến khi thay thế tệp.
        # Dữ liệu cũ hỏng sẽ báo lỗi để người chạy có thể kiểm tra.
        entry = dict(entry)
        entry.setdefault("timestamp", datetime.now(timezone.utc).isoformat())
        with FileLock(file_path + ".lock"):
            records = self.load_corpus(corpus_id)
            if self.enable_hash_chain:
                if records:
                    if "entry_hash" not in records[-1]:
                        raise ValueError("Cannot append hash-chained entry to an unchained corpus.")
                    prev_hash = str(records[-1]["entry_hash"])
                else:
                    prev_hash = GENESIS_HASH
                entry["prev_hash"] = prev_hash
                entry["entry_hash"] = compute_entry_hash(entry, prev_hash)
            records.append(entry)
            payload = json.dumps(records, indent=2, ensure_ascii=False, allow_nan=False)
            with tempfile.NamedTemporaryFile(dir=os.path.dirname(file_path), delete=False) as temp:
                name = temp.name
            try:
                with open(name, "w", encoding="utf-8") as output:
                    output.write(payload)
                    output.flush()
                    os.fsync(output.fileno())
                os.replace(name, file_path)
            finally:
                if os.path.exists(name):
                    os.unlink(name)
        return file_path

    def record_event(self, event: Dict[str, Any]) -> None:
        """Truyền hàm này vào evidence_recorder_fn của chiến lược Flower."""
        corpus_id = event["corpus"].split("_", 1)[0]
        self.record_entry(corpus_id, event)

    def load_corpus(self, corpus_id: str) -> List[Dict[str, Any]]:
        """Load all entries from a specified corpus."""
        file_path = self.get_corpus_path(corpus_id)
        if not os.path.exists(file_path):
            return []
        with open(file_path, "r", encoding="utf-8") as f:
            content = json.load(f)
            if isinstance(content, list):
                return content
            elif isinstance(content, dict):
                return [content]
            raise ValueError("Corpus phải là một đối tượng hoặc danh sách JSON.")

    def export_anchor(
        self,
        corpus_id: str,
        *,
        signing_key: Optional[bytes | bytearray] = None,
    ) -> Dict[str, Any]:
        """Export an external tamper-evident head_hash anchor (optionally ML-DSA-65 signed)."""
        records = self.load_corpus(corpus_id)
        ok, errors = verify_hash_chain(records)
        if not ok:
            raise ValueError(f"Cannot export anchor from broken hash-chain: {errors}")
        head_hash = records[-1]["entry_hash"] if records else GENESIS_HASH
        metadata: Dict[str, Any] = {
            "kind": "EvidenceAnchor",
            "corpus_id": corpus_id.upper(),
            "record_count": len(records),
            "head_hash": head_hash,
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }
        anchor: Dict[str, Any] = {"metadata": metadata}
        if signing_key is not None:
            from src.pqc.mldsa_signer import MLDSASigner

            sig, _ = MLDSASigner().sign_json(metadata, bytes(signing_key))
            anchor["signature"] = sig.hex()
        return anchor
