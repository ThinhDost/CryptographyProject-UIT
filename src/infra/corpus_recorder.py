"""
Evidence Corpus Recorder Module
Responsible: TV3 (Infra, Robustness & Post-Quantum Cryptography Engineer)

Manages and validates structured scientific evidence records across 6 official Corpora:
- D1: Participants & Dataset Partitioning
- D2: Local Training Dynamics
- D3: SecAgg+ Masking & Dropout Recovery Latency
- D6: Privacy Inversion Attacks (DLG SSIM/PSNR)
- D7: Poisoning Robustness & Validation Gate (ASR / L2 Clipping)
- D8: PQC Provenance, Manifest Signatures & Setup Metrics
"""
import os
import json
from datetime import datetime, timezone
from typing import Dict, Any, List, Optional

CORPUS_DIRECTORY_MAP = {
    "D1": "evidence/d1_participants/corpus_d1_participants.json",
    "D2": "evidence/d2_local_training/corpus_d2_local_training.json",
    "D3": "evidence/d3_secagg/corpus_d3_secagg.json",
    "D6": "evidence/d6_privacy_attacks/corpus_d6_privacy_attacks.json",
    "D7": "evidence/d7_robustness_poisoning/corpus_d7_robustness_poisoning.json",
    "D8": "evidence/d8_pqc_provenance/corpus_d8_pqc_provenance.json",
}

class CorpusRecorder:
    """Manages the persistence of experimental evidence JSON corpora."""

    def __init__(self, base_dir: str = ".") -> None:
        self.base_dir = base_dir

    def get_corpus_path(self, corpus_id: str) -> str:
        """Resolve absolute or relative path for a given corpus identifier."""
        rel_path = CORPUS_DIRECTORY_MAP.get(corpus_id.upper())
        if not rel_path:
            raise ValueError(f"Unknown Corpus ID: {corpus_id}. Allowed: {list(CORPUS_DIRECTORY_MAP.keys())}")
        return os.path.join(self.base_dir, rel_path)

    def record_entry(self, corpus_id: str, entry: Dict[str, Any]) -> str:
        """
        Record a single JSON evidence record into the specified corpus file.
        Automatically timestamps the entry if not already present.
        
        Args:
            corpus_id: One of 'D1', 'D2', 'D3', 'D6', 'D7', 'D8'.
            entry: Dictionary containing structured experimental metrics.
            
        Returns:
            str: Path of the updated corpus file.
        """
        file_path = self.get_corpus_path(corpus_id)
        os.makedirs(os.path.dirname(file_path), exist_ok=True)

        if "timestamp" not in entry:
            entry["timestamp"] = datetime.now(timezone.utc).isoformat()

        records: List[Dict[str, Any]] = []
        if os.path.exists(file_path):
            try:
                with open(file_path, "r", encoding="utf-8") as f:
                    content = json.load(f)
                    if isinstance(content, list):
                        records = content
                    elif isinstance(content, dict):
                        records = [content]
            except Exception:
                records = []

        records.append(entry)

        with open(file_path, "w", encoding="utf-8") as f:
            json.dump(records, f, indent=2, ensure_ascii=False)

        return file_path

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
            return []
