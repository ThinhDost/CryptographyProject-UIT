"""TV1-04 strategy wiring tests with deterministic in-process clients."""

from __future__ import annotations

import warnings
from typing import Any

import numpy as np
import pytest

flwr = pytest.importorskip("flwr")
from flwr.common import Code, FitRes, Status, ndarrays_to_parameters, parameters_to_ndarrays

from src.common.config import TOTAL_MODEL_PARAMS
from src.crypto.pairwise_masking import SecAggMasker
from src.federation.strategy import SecAggPlusStrategy


pytestmark = pytest.mark.stub_dependency


class _ClientManager:
    num_available = lambda self: 3

    def sample(self, num_clients: int, min_num_clients: int) -> list[Any]:
        return [object() for _ in range(num_clients)]


def _fit_results() -> list[tuple[Any, FitRes]]:
    maskers = {idx: SecAggMasker(client_idx=idx) for idx in (1, 2, 3)}
    keys = {idx: masker.pk_bytes for idx, masker in maskers.items()}
    for masker in maskers.values():
        masker.establish_pairwise_seeds(keys)

    deltas: dict[int, np.ndarray] = {}
    for idx, value in ((1, 0.10), (2, 0.20), (3, 0.30)):
        delta = np.zeros(TOTAL_MODEL_PARAMS, dtype=np.float32)
        delta[idx - 1] = value
        deltas[idx] = delta

    shares = {
        owner: masker.generate_self_seed_shares()
        for owner, masker in maskers.items()
    }
    names = {
        1: "hospital_bach_mai",
        2: "hospital_cho_ray",
        3: "hospital_hue",
    }
    results = []
    for idx in (1, 2, 3):
        masked = maskers[idx].compute_masked_vector(deltas[idx], [1, 2, 3])
        metrics: dict[str, Any] = {
            "client_id": names[idx],
            "masked_vector_hex": masked.tobytes().hex(),
            "delta_norm": float(np.linalg.norm(deltas[idx].astype(np.float64))),
            "masking_cohort": [1, 2, 3],
            "unmasking_self_seed_shares": {
                owner: {"x": shares[owner][idx - 1].x, "y": shares[owner][idx - 1].y}
                for owner in (1, 2, 3)
            },
            "unmasking_pairwise_seed_shares": {},
        }
        fit = FitRes(
            status=Status(code=Code.OK, message=""),
            parameters=ndarrays_to_parameters([np.zeros(TOTAL_MODEL_PARAMS, dtype=np.float32)]),
            num_examples=1,
            metrics=metrics,  # type: ignore[arg-type]
        )
        results.append((object(), fit))
    return results


def _strategy(**kwargs: Any) -> SecAggPlusStrategy:
    initial = ndarrays_to_parameters([np.zeros(TOTAL_MODEL_PARAMS, dtype=np.float32)])
    return SecAggPlusStrategy(initial_parameters=initial, **kwargs)


def test_f2_uses_manifest_signer_only() -> None:
    signed: list[Any] = []

    def sign_manifest(manifest: Any) -> bytes:
        signed.append(manifest)
        return b"manifest-signature"

    strategy = _strategy(manifest_sign_fn=sign_manifest)
    configured = strategy.configure_fit(1, ndarrays_to_parameters([np.zeros(TOTAL_MODEL_PARAMS, dtype=np.float32)]), _ClientManager())

    assert len(signed) == 1
    assert signed[0].round_id == 1
    assert configured[0][1].config["manifest_signature"] == b"manifest-signature".hex()


def test_f12_reject_returns_old_model_and_does_not_release() -> None:
    releases: list[Any] = []
    strategy = _strategy(
        validation_gate_fn=lambda _candidate: (False, {"reason": "ASR > 5%"}),
        release_sign_fn=lambda *args: releases.append(args) or {"signature": "aa"},
        release_accept_fn=lambda *args: releases.append(args) or 1,
    )
    strategy.secagg_server.start_round(1)
    old = strategy.secagg_server.get_global_model().astype(np.float32).copy()

    returned, metrics = strategy.aggregate_fit(1, _fit_results(), [])

    assert returned is not None
    np.testing.assert_array_equal(parameters_to_ndarrays(returned)[0], old)
    assert metrics["decision"] == "REJECT"
    assert metrics["version_monotonic"] == 1
    assert releases == []


def test_f13_uses_release_domain_and_accepts_after_admit() -> None:
    manifest_calls: list[Any] = []
    release_calls: list[Any] = []
    accepted: list[Any] = []

    strategy = _strategy(
        manifest_sign_fn=lambda manifest: manifest_calls.append(manifest) or b"manifest",
        validation_gate_fn=lambda _candidate: (True, {"reason": "clean"}),
        release_sign_fn=lambda *args: release_calls.append(args) or {"signature": "aabb"},
        release_accept_fn=lambda *args: accepted.append(args) or 2,
    )
    strategy.secagg_server.start_round(1)
    strategy.aggregate_fit(1, _fit_results(), [])

    assert manifest_calls == []
    assert len(release_calls) == 1
    assert len(release_calls[0][0]) == TOTAL_MODEL_PARAMS * 4
    assert release_calls[0][1:] == (1, 2, [1, 2, 3])
    assert len(accepted) == 1
    assert accepted[0][0]["signature"] == "aabb"


def test_f13_accept_failure_restores_pre_release_state() -> None:
    strategy = _strategy(
        validation_gate_fn=lambda _candidate: (True, {}),
        release_sign_fn=lambda *args: {"signature": "aabb"},
        release_accept_fn=lambda *args: (_ for _ in ()).throw(ValueError("tampered")),
    )
    strategy.secagg_server.start_round(1)

    returned, metrics = strategy.aggregate_fit(1, _fit_results(), [])

    assert returned is None
    assert metrics["decision"] == "REJECT"
    assert metrics["version_monotonic"] == 1
    np.testing.assert_array_equal(
        strategy.secagg_server.get_global_model(),
        np.zeros(TOTAL_MODEL_PARAMS, dtype=np.float32),
    )
