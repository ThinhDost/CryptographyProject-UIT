"""Generate retained synthetic evidence for TV1 protocol contract checks."""

from __future__ import annotations

import hashlib
import subprocess
from typing import Any

import numpy as np

from src.common.config import TOTAL_MODEL_PARAMS
from src.crypto.pairwise_masking import SecAggMasker
from src.federation._compat.evidence_compat import EVIDENCE_SOURCE, record_event
from src.federation._compat.gate_compat import CHECK_AGGREGATE_SOURCE, VALIDATION_GATE_SOURCE
from src.federation._compat.pqc_compat import PQC_SOURCE
from src.federation.server import SecAggServer


def _commit_hash() -> str:
    try:
        return subprocess.run(
            ["git", "rev-parse", "HEAD"],
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def _deltas() -> dict[int, np.ndarray]:
    deltas: dict[int, np.ndarray] = {}
    for idx, value in ((1, 0.10), (2, 0.20), (3, 0.30)):
        delta = np.zeros(TOTAL_MODEL_PARAMS, dtype=np.float32)
        delta[idx - 1] = value
        deltas[idx] = delta
    return deltas


def _run_case(
    round_id: int,
    case: str,
    masking_cohort: list[int],
    submitted_clients: list[int],
    dropped_before_upload: list[int],
    dropped_after_upload: list[int],
) -> dict[str, Any]:
    maskers = {idx: SecAggMasker(client_idx=idx) for idx in (1, 2, 3)}
    public_keys = {idx: masker.pk_bytes for idx, masker in maskers.items()}
    for masker in maskers.values():
        masker.establish_pairwise_seeds(public_keys)

    deltas = _deltas()
    server = SecAggServer(np.zeros(TOTAL_MODEL_PARAMS, dtype=np.float32))
    server.start_round(round_id)
    for idx in dropped_before_upload:
        server.report_client_dropout(idx)
    for idx in submitted_clients:
        masked = maskers[idx].compute_masked_vector(deltas[idx], masking_cohort)
        server.receive_masked_update(
            idx,
            masked,
            float(np.linalg.norm(deltas[idx].astype(np.float64))),
            masking_cohort,
        )
    for idx in dropped_after_upload:
        server.report_client_dropout(idx)

    if len(server.active_cohort) >= server.t:
        live = server.begin_unmasking()
        owners = [idx for idx in submitted_clients]
        self_shares = {
            owner: maskers[owner].generate_self_seed_shares() for owner in owners
        }
        for submitter in live:
            server.submit_unmasking_shares(
                submitter,
                self_seed_shares={
                    owner: self_shares[owner][submitter - 1]
                    for owner in owners
                },
            )
    result = server.perform_secure_aggregation()
    reference_aggregate = sum(
        (deltas[idx].astype(np.float64) for idx in submitted_clients),
        start=np.zeros(TOTAL_MODEL_PARAMS, dtype=np.float64),
    )
    evidence = server.get_round_evidence(
        result,
        reference_aggregate=reference_aggregate if result.success else None,
    )
    evidence.update(
        {
            "corpus": "D3_secagg",
            "case": case,
            "data_source": "synthetic",
            "commit_hash": _commit_hash(),
            "dependency_source": {
                "check_aggregate": CHECK_AGGREGATE_SOURCE,
                "CorpusRecorder": EVIDENCE_SOURCE,
            },
        }
    )
    return evidence


def generate_reference_evidence() -> None:
    """Persist all four required reference cases plus D7/D8 control records."""

    for event in (
        _run_case(1, "all_three_clients", [1, 2, 3], [1, 2, 3], [], []),
        _run_case(2, "drop_before_upload", [1, 2], [1, 2], [3], []),
        _run_case(3, "drop_after_upload", [1, 2, 3], [1, 2, 3], [], [3]),
        _run_case(4, "live_below_threshold", [1, 2, 3], [1, 2, 3], [], [2, 3]),
    ):
        record_event(event)

    initial = np.zeros(TOTAL_MODEL_PARAMS, dtype=np.float32)
    candidate = np.ones(TOTAL_MODEL_PARAMS, dtype=np.float64) * 0.001
    server = SecAggServer(initial)
    _admitted, metrics = server.validate_and_maybe_commit(candidate, lambda _model: (False, {"reason": "synthetic reject contract"}))
    record_event(
        {
            "corpus": "D7_robustness",
            "round_id": 1,
            "commit_hash": _commit_hash(),
            "data_source": "synthetic",
            "dependency_source": {"ValidationGate": VALIDATION_GATE_SOURCE, "CorpusRecorder": EVIDENCE_SOURCE},
            **metrics,
        }
    )
    record_event(
        {
            "corpus": "D8_pqc",
            "round_id": 1,
            "commit_hash": _commit_hash(),
            "data_source": "synthetic",
            "dependency_source": {"PQCProvenance": PQC_SOURCE, "CorpusRecorder": EVIDENCE_SOURCE},
            "status": "pending_dependency",
            "signature_bytes": 0,
            "reason": "Synthetic control record; run again with a real ML-DSA-65 key and TV3 recorder",
        }
    )


if __name__ == "__main__":
    generate_reference_evidence()
