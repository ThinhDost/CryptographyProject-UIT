"""Đo CA và ASR cho các checkpoint do nhóm cung cấp trên cùng một bộ kiểm định."""

import argparse
import hashlib
from pathlib import Path

import numpy as np

from src.infra.corpus_recorder import CorpusRecorder
from src.robustness.evaluation_harness import ValidationGate, load_heldout


def compare(reference: Path, candidates: list[Path], heldout: Path, run: Path) -> None:
    run.mkdir(parents=True, exist_ok=False)
    reference_weights = np.load(reference, allow_pickle=False)
    clean, trigger = load_heldout(heldout)
    gate = ValidationGate(reference_weights, clean, trigger)
    recorder = CorpusRecorder(str(run))
    data_hash = hashlib.sha256(heldout.read_bytes()).hexdigest()
    for path in candidates:
        weights = np.load(path, allow_pickle=False)
        passed, metrics = gate(weights)
        recorder.record_entry("D7", {"event": "ablation_evaluation", "checkpoint": path.name,
                              "model_hash": hashlib.sha256(weights.astype("<f4").tobytes()).hexdigest(),
                              "reference_checkpoint": reference.name, "validation_hash": data_hash,
                              "passes_gate": passed, **metrics})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", required=True, type=Path)
    parser.add_argument("--candidates", required=True, nargs="+", type=Path)
    parser.add_argument("--heldout", required=True, type=Path)
    parser.add_argument("--run", required=True, type=Path)
    args = parser.parse_args()
    compare(args.reference, args.candidates, args.heldout, args.run)
