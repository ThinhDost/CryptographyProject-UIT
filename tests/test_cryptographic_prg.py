"""
Test case cho CryptographicPRG.

Chạy:   python -m unittest -v tests.test_cryptographic_prg

"""

import os
import unittest

import numpy as np

from src.crypto.cryptographic_prg import CryptographicPRG, DEFAULT_NUM_PARAMS

class TestAESCorrectness(unittest.TestCase):
    def test_nist_sp800_38a_aes256_ctr(self):
        """Known-Answer Test: vector chuẩn NIST SP 800-38A (F.5.5) cho AES-256-CTR."""
        key = bytes.fromhex("603deb1015ca71be2b73aef0857d7781"
                            "1f352c073b6108d72d9810a30914dff4")
        counter = bytes.fromhex("f0f1f2f3f4f5f6f7f8f9fafbfcfdfeff")
        plain = bytes.fromhex("6bc1bee22e409f96e93d7e117393172a")
        cipher = bytes.fromhex("601ec313775789a5b7a7f504bbf3d228")
        expected_keystream = bytes(p ^ c for p, c in zip(plain, cipher))

        prg = CryptographicPRG(key, kdf="raw", nonce=counter)
        self.assertEqual(prg._read(16), expected_keystream)


class TestDeterminism(unittest.TestCase):
    def test_same_seed_same_output(self):
        a = CryptographicPRG("seed").generate()
        b = CryptographicPRG("seed").generate()
        np.testing.assert_array_equal(a, b)

    def test_different_seed_different_output(self):
        a = CryptographicPRG("seed-1").generate()
        b = CryptographicPRG("seed-2").generate()
        self.assertFalse(np.array_equal(a, b))

    def test_different_context_independent(self):
        a = CryptographicPRG("seed", context=b"layer1").generate()
        b = CryptographicPRG("seed", context=b"layer2").generate()
        self.assertFalse(np.array_equal(a, b))

    def test_seed_types_equivalent(self):
        a = CryptographicPRG("abc").generate(100)
        b = CryptographicPRG(b"abc").generate(100)
        np.testing.assert_array_equal(a, b)

    def test_scrypt_deterministic_and_differs_from_hkdf(self):
        a = CryptographicPRG("pw", kdf="scrypt").generate(100)
        b = CryptographicPRG("pw", kdf="scrypt").generate(100)
        c = CryptographicPRG("pw", kdf="hkdf").generate(100)
        np.testing.assert_array_equal(a, b)
        self.assertFalse(np.array_equal(a, c))


class TestSeedHandling(unittest.TestCase):
    def test_short_seed_ok(self):
        self.assertEqual(CryptographicPRG(b"a").generate().shape, (DEFAULT_NUM_PARAMS,))

    def test_long_seed_ok(self):
        self.assertEqual(CryptographicPRG(b"x" * 1000).generate().shape, (DEFAULT_NUM_PARAMS,))

    def test_int_seed_ok(self):
        self.assertEqual(CryptographicPRG(0).generate(10).shape, (10,))
        self.assertEqual(CryptographicPRG(2 ** 300).generate(10).shape, (10,))

    def test_empty_seed_rejected(self):
        with self.assertRaises(ValueError):
            CryptographicPRG(b"")
        with self.assertRaises(ValueError):
            CryptographicPRG("")

    def test_bad_types_rejected(self):
        for bad in (3.14, None, [1, 2], True):
            with self.assertRaises(TypeError):
                CryptographicPRG(bad)
        with self.assertRaises(ValueError):
            CryptographicPRG(-1)

    def test_raw_requires_32_bytes(self):
        with self.assertRaises(ValueError):
            CryptographicPRG(b"short", kdf="raw")
        CryptographicPRG(os.urandom(32), kdf="raw")

    def test_unknown_kdf_rejected(self):
        with self.assertRaises(ValueError):
            CryptographicPRG("s", kdf="md5")

    def test_nonce_only_with_raw(self):
        with self.assertRaises(ValueError):
            CryptographicPRG("s", nonce=bytes(16))


class TestOutputFormat(unittest.TestCase):
    def test_default_44400_float32(self):
        t = CryptographicPRG("s").generate()
        self.assertEqual(t.shape, (44_400,))
        self.assertEqual(t.dtype, np.float32)

    def test_custom_size_and_shape(self):
        prg = CryptographicPRG("s")
        self.assertEqual(prg.generate(1).shape, (1,))
        self.assertEqual(prg.generate(0).shape, (0,))
        self.assertEqual(prg.generate((200, 222)).shape, (200, 222))
        self.assertEqual(prg.generate((2, 3, 4)).shape, (2, 3, 4))

    def test_odd_size_normal(self):
        t = CryptographicPRG("s").generate(7, distribution="normal")
        self.assertEqual(t.shape, (7,))

    def test_no_nan_inf(self):
        for dist in ("uniform", "normal"):
            t = CryptographicPRG("s").generate(100_000, distribution=dist)
            self.assertTrue(np.isfinite(t).all())

    def test_invalid_args(self):
        prg = CryptographicPRG("s")
        with self.assertRaises(ValueError):
            prg.generate(10, distribution="poisson")
        with self.assertRaises(ValueError):
            prg.generate(-5)

    def test_as_torch(self):
        try:
            import torch
        except ImportError:
            self.skipTest("Chưa cài torch")
        t = CryptographicPRG("s").generate(100, as_torch=True)
        self.assertIsInstance(t, torch.Tensor)
        self.assertEqual(t.dtype, torch.float32)


class TestStream(unittest.TestCase):
    def test_successive_calls_differ(self):
        prg = CryptographicPRG("s")
        self.assertFalse(np.array_equal(prg.generate(1000), prg.generate(1000)))

    def test_reset_repeats(self):
        prg = CryptographicPRG("s")
        first = prg.generate(1000)
        prg.generate(500)
        prg.reset()
        np.testing.assert_array_equal(first, prg.generate(1000))

    def test_split_equals_whole(self):
        """Sinh 100 + 200 phần tử liên tiếp == sinh 300 phần tử một lần."""
        whole = CryptographicPRG("s").generate(300)
        prg = CryptographicPRG("s")
        parts = np.concatenate([prg.generate(100), prg.generate(200)])
        np.testing.assert_array_equal(whole, parts)


class TestDistribution(unittest.TestCase):
    def test_uniform_range(self):
        t = CryptographicPRG("s").generate(100_000, low=-1.0, high=1.0)
        self.assertGreaterEqual(t.min(), -1.0)
        self.assertLess(t.max(), 1.0)
        self.assertAlmostEqual(float(t.mean()), 0.0, delta=0.02)

    def test_uniform_custom_range(self):
        t = CryptographicPRG("s").generate(50_000, low=2.0, high=5.0)
        self.assertGreaterEqual(t.min(), 2.0)
        self.assertLess(t.max(), 5.0)

    def test_uniform_histogram_flat(self):
        t = CryptographicPRG("s").generate(100_000, low=0.0, high=1.0)
        hist, _ = np.histogram(t, bins=10, range=(0, 1))
        self.assertTrue((np.abs(hist - 10_000) < 500).all())

    def test_normal_stats(self):
        t = CryptographicPRG("s").generate(200_000, distribution="normal", mean=3.0, std=2.0)
        self.assertAlmostEqual(float(t.mean()), 3.0, delta=0.05)
        self.assertAlmostEqual(float(t.std()), 2.0, delta=0.05)

    def test_no_obvious_correlation(self):
        t = CryptographicPRG("s").generate(100_000, distribution="normal")
        corr = np.corrcoef(t[:-1], t[1:])[0, 1]
        self.assertLess(abs(corr), 0.02)

    def test_bit_balance(self):
        """Keystream thô: tỉ lệ bit 1 phải xấp xỉ 50%."""
        raw = np.frombuffer(CryptographicPRG("s")._read(1_000_000), dtype=np.uint8)
        ones = np.unpackbits(raw).mean()
        self.assertAlmostEqual(float(ones), 0.5, delta=0.002)


if __name__ == "__main__":
    unittest.main(verbosity=2)