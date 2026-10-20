"""
Unit tests for CryptographicPRG (AES-256-CTR).
Validates determinism, exact dimensions (44,400 floats), memory zeroization, and zero-error cancellation.
"""
import unittest
import numpy as np

try:
    import torch
    HAS_TORCH = True
except ImportError:
    torch = None
    HAS_TORCH = False

from src.common.config import TOTAL_MODEL_PARAMS, PRIME_MERSENNE_31
from src.crypto.prg import CryptographicPRG, zeroize_bytes, seed_to_key_bytes


class TestCryptographicPRG(unittest.TestCase):
    def test_determinism(self):
        seed = 123456789
        prg1 = CryptographicPRG(seed)
        t1 = prg1.generate_float_array(100)

        prg2 = CryptographicPRG(seed)
        t2 = prg2.generate_float_array(100)

        self.assertTrue(np.array_equal(t1, t2), "Same seed must generate identical arrays")

    def test_distinct_seeds(self):
        prg1 = CryptographicPRG(100)
        t1 = prg1.generate_float_array(100)

        prg2 = CryptographicPRG(200)
        t2 = prg2.generate_float_array(100)

        self.assertFalse(np.array_equal(t1, t2), "Different seeds must generate distinct arrays")

    def test_full_dimension_44400(self):
        prg = CryptographicPRG(42)
        arr = prg.generate_float_array(TOTAL_MODEL_PARAMS)
        self.assertEqual(arr.shape, (TOTAL_MODEL_PARAMS,))
        self.assertEqual(arr.dtype, np.float32)
        # Value bounds [-1.0, 1.0]
        self.assertTrue(np.all(arr >= -1.0))
        self.assertTrue(np.all(arr <= 1.0))

    def test_zero_cancellation(self):
        seed = 987654321
        prg1 = CryptographicPRG(seed)
        v1 = prg1.generate_float_array(TOTAL_MODEL_PARAMS)

        prg2 = CryptographicPRG(seed)
        v2 = prg2.generate_float_array(TOTAL_MODEL_PARAMS)

        diff = v1 - v2
        max_error = float(np.max(np.abs(diff)))
        self.assertEqual(max_error, 0.0, "Identical masks must cancel out with absolute 0.0 error")

    def test_zeroize_bytes(self):
        buf = bytearray(b"\xff" * 32)
        zeroize_bytes(buf)
        self.assertEqual(buf, bytearray(b"\x00" * 32))

    def test_context_manager_zeroize(self):
        with CryptographicPRG(12345) as prg:
            _ = prg.generate_float_array(10)
            self.assertNotEqual(bytes(prg._key_buffer), b"\x00" * 32)
        # After exit, key buffer should be zeroized
        self.assertEqual(bytes(prg._key_buffer), b"\x00" * 32)

    def test_seed_to_key_bytes_range_check(self):
        with self.assertRaises(ValueError):
            seed_to_key_bytes(PRIME_MERSENNE_31 + 10)

    def test_torch_tensor_compatibility(self):
        prg = CryptographicPRG(999)
        tensor = prg.generate_float_tensor(100)
        if HAS_TORCH:
            self.assertEqual(tensor.shape, (100,))
            self.assertEqual(tensor.dtype, torch.float32)
        else:
            self.assertEqual(tensor.shape, (100,))
            self.assertEqual(tensor.dtype, np.float32)


if __name__ == "__main__":
    unittest.main()
