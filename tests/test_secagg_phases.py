"""Reference tests for the TV1 SecAgg+ ShareKeys/Unmasking split."""

from __future__ import annotations

import unittest

import numpy as np
import pytest

from src.common.config import TOTAL_MODEL_PARAMS
from src.crypto.pairwise_masking import SecAggMasker
from src.federation.server import RoundPhase, SecAggServer


pytestmark = pytest.mark.stub_dependency


class TestSecAggPhases(unittest.TestCase):
    """Exercise F7-F9 with three in-process clients and no Flower transport."""

    def _new_round(
        self,
        masking_cohort: list[int],
        submitted_clients: list[int],
        deltas: dict[int, np.ndarray],
    ) -> tuple[SecAggServer, dict[int, SecAggMasker], dict[int, list]]:
        maskers = {idx: SecAggMasker(client_idx=idx) for idx in (1, 2, 3)}
        public_keys = {idx: masker.pk_bytes for idx, masker in maskers.items()}
        for masker in maskers.values():
            masker.establish_pairwise_seeds(public_keys)

        server = SecAggServer(np.zeros(TOTAL_MODEL_PARAMS, dtype=np.float32))
        server.start_round(1)
        for idx in submitted_clients:
            masked = maskers[idx].compute_masked_vector(deltas[idx], masking_cohort)
            server.receive_masked_update(
                client_idx=idx,
                masked_vector=masked,
                delta_norm=float(np.linalg.norm(deltas[idx].astype(np.float64))),
                masking_cohort=masking_cohort,
            )

        shares = {
            owner: maskers[owner].generate_self_seed_shares()
            for owner in (1, 2, 3)
        }
        return server, maskers, shares

    @staticmethod
    def _submit_self_shares(
        server: SecAggServer,
        shares: dict[int, list],
        live_clients: list[int],
        owners: list[int],
    ) -> None:
        for submitter in live_clients:
            server.submit_unmasking_shares(
                submitter_idx=submitter,
                self_seed_shares={
                    owner: shares[owner][submitter - 1] for owner in owners
                },
            )

    @staticmethod
    def _deltas() -> dict[int, np.ndarray]:
        result = {}
        for idx, value in ((1, 0.10), (2, 0.20), (3, 0.30)):
            delta = np.zeros(TOTAL_MODEL_PARAMS, dtype=np.float32)
            delta[idx - 1] = value
            result[idx] = delta
        return result

    def test_full_three_clients(self) -> None:
        deltas = self._deltas()
        server, _maskers, shares = self._new_round([1, 2, 3], [1, 2, 3], deltas)

        self.assertFalse(server.has_pre_unmasking_secret_material())
        self.assertEqual(server.round_phase, RoundPhase.MASKED_COLLECTION)
        self.assertFalse(hasattr(server.clients[1], "self_seed_shares"))

        live = server.begin_unmasking()
        self.assertEqual(live, [1, 2, 3])
        self._submit_self_shares(server, shares, live, [1, 2, 3])
        before_model = server.get_global_model().copy()
        before_version = server.version_monotonic
        result = server.perform_secure_aggregation()

        expected_sum = sum(deltas.values())
        self.assertTrue(result.success)
        self.assertEqual(result.contributing_clients, [1, 2, 3])
        np.testing.assert_array_equal(server.get_global_model(), before_model)
        self.assertEqual(server.version_monotonic, before_version)
        np.testing.assert_allclose(
            result.global_model_update,
            expected_sum / 3.0,
            rtol=0,
            atol=1e-6,
        )

    def test_dropout_before_masked_upload(self) -> None:
        deltas = self._deltas()
        server, _maskers, shares = self._new_round([1, 2], [1, 2], deltas)
        server.report_client_dropout(3)

        live = server.begin_unmasking()
        self._submit_self_shares(server, shares, live, [1, 2])
        result = server.perform_secure_aggregation()

        expected_sum = deltas[1] + deltas[2]
        self.assertTrue(result.success)
        self.assertEqual(result.dropped_clients, [3])
        self.assertEqual(result.contributing_clients, [1, 2])
        self.assertEqual(result.norm_bound, 2 * 1.50)
        np.testing.assert_allclose(
            result.global_model_update,
            expected_sum / 2.0,
            rtol=0,
            atol=1e-6,
        )

    def test_dropout_after_masked_upload(self) -> None:
        deltas = self._deltas()
        server, _maskers, shares = self._new_round([1, 2, 3], [1, 2, 3], deltas)
        server.report_client_dropout(3)

        live = server.begin_unmasking()
        self.assertEqual(live, [1, 2])
        self._submit_self_shares(server, shares, live, [1, 2, 3])
        result = server.perform_secure_aggregation()

        expected_sum = sum(deltas.values())
        self.assertTrue(result.success)
        self.assertEqual(result.dropped_clients, [3])
        self.assertEqual(result.contributing_clients, [1, 2, 3])
        self.assertEqual(result.norm_bound, 3 * 1.50)
        np.testing.assert_allclose(
            result.global_model_update,
            expected_sum / 3.0,
            rtol=0,
            atol=1e-6,
        )

    def test_live_clients_below_threshold_stops_round(self) -> None:
        deltas = self._deltas()
        server, _maskers, _shares = self._new_round([1, 2, 3], [1, 2, 3], deltas)
        server.report_client_dropout(2)
        server.report_client_dropout(3)
        before_model = server.get_global_model().copy()
        before_version = server.version_monotonic

        result = server.perform_secure_aggregation()

        self.assertFalse(result.success)
        self.assertIn("Insufficient surviving clients", result.error_message or "")
        np.testing.assert_array_equal(server.get_global_model(), before_model)
        self.assertEqual(server.version_monotonic, before_version)

    def test_one_submitter_cannot_mix_self_and_pairwise_owner(self) -> None:
        deltas = self._deltas()
        server, _maskers, shares = self._new_round([1, 2, 3], [1, 2], deltas)
        server.report_client_dropout(3)
        server.begin_unmasking()

        with self.assertRaises(ValueError):
            server.submit_unmasking_shares(
                submitter_idx=1,
                self_seed_shares={1: shares[1][0]},
                pairwise_seed_shares={(1, 3): shares[1][0]},
            )


if __name__ == "__main__":
    unittest.main()
