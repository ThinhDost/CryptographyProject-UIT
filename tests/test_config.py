"""
Unit tests for system configuration and contract definitions.
Topic 23 - Course Project: Secure Federated Learning with SecAgg+, Robustness & PQC ML-DSA-65
Works with both pytest and python's built-in unittest framework.
"""
import unittest
from src.common.config import (
    PRIME_MERSENNE_31,
    THRESHOLD_T,
    NUM_CLIENTS_N,
    TOTAL_MODEL_PARAMS,
    PARAM_VECTOR_BYTES,
    L2_NORM_CLIPPING_BOUND,
    SERVER_AGGREGATE_NORM_MAX,
    HOSPITAL_CLIENTS,
    TOTAL_SAMPLES_NATIONAL,
    PQC_ALGORITHM_NAME,
    ML_DSA_65_PUBLIC_KEY_BYTES,
    ML_DSA_65_SIGNATURE_BYTES,
)

class TestConfigContract(unittest.TestCase):
    def test_mersenne_prime(self):
        # Verify Mersenne prime 2^31 - 1
        self.assertEqual(PRIME_MERSENNE_31, 2147483647)
        # Primality quick check (Fermat test base 2)
        self.assertEqual(pow(2, PRIME_MERSENNE_31 - 1, PRIME_MERSENNE_31), 1)

    def test_threshold_scheme(self):
        self.assertEqual(THRESHOLD_T, 2)
        self.assertEqual(NUM_CLIENTS_N, 3)
        self.assertLessEqual(THRESHOLD_T, NUM_CLIENTS_N)

    def test_toy_cnn_specs(self):
        self.assertEqual(TOTAL_MODEL_PARAMS, 44400)
        self.assertEqual(PARAM_VECTOR_BYTES, 177600)

    def test_robustness_bounds(self):
        self.assertEqual(L2_NORM_CLIPPING_BOUND, 1.50)
        self.assertEqual(SERVER_AGGREGATE_NORM_MAX, 4.50)

    def test_hospital_clients(self):
        self.assertEqual(len(HOSPITAL_CLIENTS), 3)
        self.assertEqual(TOTAL_SAMPLES_NATIONAL, 5856)
        self.assertEqual(HOSPITAL_CLIENTS["client_1"]["samples"], 2400)
        self.assertEqual(HOSPITAL_CLIENTS["client_2"]["samples"], 2400)
        self.assertEqual(HOSPITAL_CLIENTS["client_3"]["samples"], 1056)

    def test_pqc_specs(self):
        self.assertEqual(PQC_ALGORITHM_NAME, "ML-DSA-65")
        self.assertEqual(ML_DSA_65_PUBLIC_KEY_BYTES, 1952)
        self.assertEqual(ML_DSA_65_SIGNATURE_BYTES, 3309)

if __name__ == "__main__":
    unittest.main()
