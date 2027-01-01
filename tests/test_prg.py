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

from src.common.config import SEED_FIELD_PRIME, TOTAL_MODEL_PARAMS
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

    def test_uint64_deterministic_shape_and_dtype(self):
        arr = CryptographicPRG(42).generate_uint64_array()
        self.assertEqual(arr.shape, (TOTAL_MODEL_PARAMS,))
        self.assertEqual(arr.dtype, np.uint64)
        np.testing.assert_array_equal(arr, CryptographicPRG(42).generate_uint64_array())
        self.assertFalse(np.array_equal(arr, CryptographicPRG(43).generate_uint64_array()))
        with self.assertRaises(ValueError):
            CryptographicPRG(42).generate_uint64_array(0)

    def test_uint64_covers_the_whole_ring_uniformly(self):
        unit = CryptographicPRG(7).generate_uint64_array() / 2.0**64
        self.assertAlmostEqual(unit.mean(), 0.5, delta=0.02)
        self.assertAlmostEqual(unit.std(), 12**-0.5, delta=0.01)
        self.assertLess(unit.min(), 0.01)
        self.assertGreater(unit.max(), 0.99)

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
            seed_to_key_bytes(SEED_FIELD_PRIME + 1)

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
