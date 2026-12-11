"""
Unit tests for SecAgg+ Pairwise and Double-Masking scheme.
Verifies ECDH key agreement, cancellation without dropout, and dropout unmasking recovery.
"""
import unittest
import numpy as np

from src.common.config import SEED_FIELD_PRIME, TOTAL_MODEL_PARAMS, THRESHOLD_T, NUM_CLIENTS_N
from src.crypto.pairwise_masking import (
    generate_x25519_keypair,
    compute_ecdh_shared_secret,
    derive_pairwise_seed_zp,
    SecAggMasker,
)
from src.crypto.prg import CryptographicPRG
from src.crypto.shamir_math import ShamirMath


class TestPairwiseMasking(unittest.TestCase):
    def test_ecdh_agreement(self):
        # Client 1 and Client 2 establish mutual shared secret
        sk1, pk1 = generate_x25519_keypair()
        sk2, pk2 = generate_x25519_keypair()

        secret_12 = compute_ecdh_shared_secret(sk1, pk2)
        secret_21 = compute_ecdh_shared_secret(sk2, pk1)

        self.assertEqual(secret_12, secret_21, "ECDH shared secrets must be identical")

        seed_12 = derive_pairwise_seed_zp(secret_12, 1, 2)
        seed_21 = derive_pairwise_seed_zp(secret_21, 2, 1)
        self.assertEqual(seed_12, seed_21, "Derived seeds in Z_p must be symmetric")

    def test_three_client_pairwise_cancellation(self):
        """
        Verify that with 3 clients, all pairwise masks cancel out exactly (error = 0.0).
        """
        cohort = [1, 2, 3]
        maskers = {idx: SecAggMasker(client_idx=idx) for idx in cohort}

        # Step 1: Exchange public keys
        public_keys = {idx: m.pk_bytes for idx, m in maskers.items()}
        for idx, m in maskers.items():
            m.establish_pairwise_seeds(public_keys)

        # Check symmetric seeds
        self.assertEqual(maskers[1].pairwise_seeds[2], maskers[2].pairwise_seeds[1])
        self.assertEqual(maskers[1].pairwise_seeds[3], maskers[3].pairwise_seeds[1])
        self.assertEqual(maskers[2].pairwise_seeds[3], maskers[3].pairwise_seeds[2])

        # Step 2: Generate random local updates Delta_i
        np.random.seed(42)
        deltas = {idx: np.random.randn(TOTAL_MODEL_PARAMS).astype(np.float32) for idx in cohort}

        # Step 3: Compute masked updates y_i
        masked_vectors = {idx: maskers[idx].compute_masked_vector(deltas[idx], cohort) for idx in cohort}

        # Verify masked vectors differ significantly from original updates
        for idx in cohort:
            diff_norm = np.linalg.norm(masked_vectors[idx] - deltas[idx])
            self.assertGreater(diff_norm, 10.0, "Masked vector must not leak raw update")

        # Step 4: Sum masked vectors (đã là float64, tích lũy chính xác)
        total_masked = sum(masked_vectors.values())

        # Step 5: Subtract self-masks sum PRG(b_i)
        self_masks_sum = np.zeros(TOTAL_MODEL_PARAMS, dtype=np.float64)
        for idx, m in maskers.items():
            with CryptographicPRG(m.self_seed) as prg:
                self_masks_sum += prg.generate_float_array(TOTAL_MODEL_PARAMS).astype(np.float64)

        unmasked_sum = total_masked - self_masks_sum
        expected_raw_sum = sum(d.astype(np.float64) for d in deltas.values())

        # Step 6: Verify exact cancellation error == 0.0
        max_error = float(np.max(np.abs(unmasked_sum - expected_raw_sum)))
        self.assertEqual(max_error, 0.0, f"Pairwise masks did not cancel cleanly, max_error={max_error}")

    def test_dropout_recovery_math(self):
        """
        Scenario 2 & Week 6 Milestone:
        Client 3 (TW Huế) drops out after sending masked update (or drops before unmasking).
        Surviving clients {1, 2} submit Shamir shares to recover:
        - Self seeds b_1, b_2 of surviving clients.
        - Pairwise seeds s_{13}, s_{23} of dropped client 3.
        Server unmasks and recovers exactly Delta_1 + Delta_2 with 0.0 error!
        """
        cohort = [1, 2, 3]
        maskers = {idx: SecAggMasker(client_idx=idx) for idx in cohort}

        # Setup PK and pairwise seeds
        public_keys = {idx: m.pk_bytes for idx, m in maskers.items()}
        for idx, m in maskers.items():
            m.establish_pairwise_seeds(public_keys)

        deltas = {
            1: np.full(TOTAL_MODEL_PARAMS, 1.25, dtype=np.float32),
            2: np.full(TOTAL_MODEL_PARAMS, 2.50, dtype=np.float32),
            3: np.full(TOTAL_MODEL_PARAMS, 3.75, dtype=np.float32),
        }

        # Clients compute masked vectors
        masked_vectors = {idx: maskers[idx].compute_masked_vector(deltas[idx], cohort) for idx in cohort}

        # Client 3 drops out! Surviving cohort U_live = [1, 2]
        live_cohort = [1, 2]
        dropped_client = 3

        # Server chỉ tập hợp masked vectors từ surviving clients (đã là float64):
        # Y = y_1 + y_2
        Y = masked_vectors[1] + masked_vectors[2]

        # In Y:
        # y_1 = Delta_1 + PRG(s_12) + PRG(s_13) + PRG(b_1)
        # y_2 = Delta_2 - PRG(s_12) + PRG(s_23) + PRG(b_2)
        # Sum = (Delta_1 + Delta_2) + PRG(b_1) + PRG(b_2) + PRG(s_13) + PRG(s_23)
        # Notice s_12 cancelled! s_13 and s_23 remain because y_3 was not received.

        # Clients 1 and 2 generate shares:
        # 1. Shares of their own self seeds
        shares_b1 = maskers[1].generate_self_seed_shares()
        shares_b2 = maskers[2].generate_self_seed_shares()

        # 2. Shares of pairwise seeds with dropped client 3
        shares_s13 = maskers[1].generate_pairwise_seed_shares(peer_idx=3)
        shares_s23 = maskers[2].generate_pairwise_seed_shares(peer_idx=3)

        # Server collects shares from surviving clients (client 1 and client 2)
        # Note: Threshold t = 2, exactly 2 shares from clients 1 and 2 are sufficient!
        shamir = ShamirMath(p=SEED_FIELD_PRIME, t=THRESHOLD_T, n=NUM_CLIENTS_N)

        # Reconstruct self seeds:
        recovered_b1 = shamir.recover_secret([shares_b1[0], shares_b1[1]])
        recovered_b2 = shamir.recover_secret([shares_b2[0], shares_b2[1]])
        self.assertEqual(recovered_b1, maskers[1].self_seed)
        self.assertEqual(recovered_b2, maskers[2].self_seed)

        # Reconstruct pairwise seeds for dropped client 3:
        recovered_s13 = shamir.recover_secret([shares_s13[0], shares_s13[1]])
        recovered_s23 = shamir.recover_secret([shares_s23[0], shares_s23[1]])
        self.assertEqual(recovered_s13, maskers[1].pairwise_seeds[3])
        self.assertEqual(recovered_s23, maskers[2].pairwise_seeds[3])

        # Server unmasks — dùng float64 để đảm bảo triệt tiêu chính xác
        # Subtract PRG(b_1) and PRG(b_2)
        with CryptographicPRG(recovered_b1) as prg:
            Y -= prg.generate_float_array(TOTAL_MODEL_PARAMS).astype(np.float64)
        with CryptographicPRG(recovered_b2) as prg:
            Y -= prg.generate_float_array(TOTAL_MODEL_PARAMS).astype(np.float64)

        # Subtract PRG(s_13) (vì 1 < 3, client 1 đã CỘNG +PRG(s_13))
        with CryptographicPRG(recovered_s13) as prg:
            Y -= prg.generate_float_array(TOTAL_MODEL_PARAMS).astype(np.float64)

        # Subtract PRG(s_23) (vì 2 < 3, client 2 đã CỘNG +PRG(s_23))
        with CryptographicPRG(recovered_s23) as prg:
            Y -= prg.generate_float_array(TOTAL_MODEL_PARAMS).astype(np.float64)

        expected_live_sum = deltas[1].astype(np.float64) + deltas[2].astype(np.float64)
        max_error = float(np.max(np.abs(Y - expected_live_sum)))
        self.assertEqual(max_error, 0.0, f"Dropout unmasking error must be 0.0, got {max_error}")


if __name__ == "__main__":
    unittest.main()
