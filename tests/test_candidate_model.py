"""TV1-03 candidate admission and rollback tests."""

from __future__ import annotations

import hashlib

import numpy as np
import pytest

from src.common.config import TOTAL_MODEL_PARAMS
from src.federation.server import SecAggServer


pytestmark = pytest.mark.stub_dependency


def _sha(model: np.ndarray) -> str:
    return hashlib.sha256(model.astype(np.float32).tobytes()).hexdigest()


def test_rejected_candidate_does_not_change_model_or_version() -> None:
    initial = np.zeros(TOTAL_MODEL_PARAMS, dtype=np.float32)
    server = SecAggServer(initial)
    candidate = np.ones(TOTAL_MODEL_PARAMS, dtype=np.float64) * 0.001
    before = server.get_global_model().copy()
    before_version = server.version_monotonic

    admitted, metrics = server.validate_and_maybe_commit(candidate, lambda _model: (False, {"reason": "ASR"}))

    assert admitted is False
    np.testing.assert_array_equal(server.get_global_model(), before)
    assert server.version_monotonic == before_version
    assert metrics["decision"] == "REJECT"
    assert metrics["previous_model_hash"] == _sha(before)
    assert metrics["candidate_model_hash"] == _sha(candidate)


def test_admitted_candidate_commits_once_and_increments_version() -> None:
    initial = np.zeros(TOTAL_MODEL_PARAMS, dtype=np.float32)
    server = SecAggServer(initial)
    candidate = np.ones(TOTAL_MODEL_PARAMS, dtype=np.float64) * 0.001

    admitted, metrics = server.validate_and_maybe_commit(candidate, lambda _model: (True, {}))

    assert admitted is True
    np.testing.assert_array_equal(server.get_global_model(), candidate.astype(np.float32))
    assert server.version_monotonic == 2
    assert metrics["decision"] == "ADMIT"
    assert metrics["version_after"] == 2
