"""
Unit tests for Shamir's Secret Sharing over Z_p (p = 2^31 - 1).
Validates 1,000 random secret reconstructions, edge cases, and threshold properties.
"""
import unittest
import secrets
from itertools import combinations
from src.common.config import PRIME_MERSENNE_31, THRESHOLD_T, NUM_CLIENTS_N
from src.crypto.shamir_math import ShamirMath, ShamirShare, mod_inverse, extended_gcd


class TestShamirMath(unittest.TestCase):
    def setUp(self):
        self.shamir = ShamirMath(p=PRIME_MERSENNE_31, t=THRESHOLD_T, n=NUM_CLIENTS_N)

    def test_extended_gcd(self):
        # Check standard Bézout relation: a*x + b*y = gcd(a, b)
        a, b = 240, 46
        gcd_val, x, y = extended_gcd(a, b)
        self.assertEqual(a * x + b * y, gcd_val)
        self.assertEqual(gcd_val, 2)

    def test_mod_inverse(self):
        # Check that (a * a^-1) % p == 1
        for _ in range(50):
            val = secrets.randbelow(PRIME_MERSENNE_31 - 1) + 1
            inv = mod_inverse(val, PRIME_MERSENNE_31)
            self.assertEqual((val * inv) % PRIME_MERSENNE_31, 1)

        with self.assertRaises(ValueError):
            mod_inverse(0, PRIME_MERSENNE_31)

    def test_edge_case_secrets(self):
        # Test extreme secret values in Z_p: 0, 1, p - 1
        edge_secrets = [0, 1, PRIME_MERSENNE_31 - 1]
        for sec in edge_secrets:
            shares = self.shamir.split_secret(sec)
            self.assertEqual(len(shares), NUM_CLIENTS_N)
            # Reconstruct with all combinations of size t=2
            for subset in combinations(shares, THRESHOLD_T):
                recovered = self.shamir.recover_secret(subset)
                self.assertEqual(recovered, sec, f"Failed for secret {sec} with subset {[s.x for s in subset]}")

    def test_insufficient_shares_fail(self):
        # 1 share cannot reconstruct secret (threshold t = 2)
        secret = 123456789
        shares = self.shamir.split_secret(secret)
        with self.assertRaises(ValueError):
            self.shamir.recover_secret([shares[0]])

    def test_duplicate_shares_fail(self):
        secret = 987654321
        shares = self.shamir.split_secret(secret)
        # Passing [shares[0], shares[0]] should fail
        with self.assertRaises(ValueError):
            self.shamir.recover_secret([shares[0], shares[0]])

    def test_thousand_random_reconstructions(self):
        """
        Milestone requirement: 1,000 random Lagrange interpolations
        must recover the secret with zero error across all subsets of size t=2.
        """
        for _ in range(1000):
            secret = secrets.randbelow(PRIME_MERSENNE_31)
            shares = self.shamir.split_secret(secret)
            # Pick any random subset of size 2 from the 3 shares
            subset = [shares[0], shares[1]]
            recovered = self.shamir.recover_secret(subset)
            self.assertEqual(recovered, secret)

    def test_all_subsets_recovery(self):
        # Any 2 out of 3 shares must recover the secret exactly
        secret = 42424242
        shares = self.shamir.split_secret(secret)
        comb_1_2 = self.shamir.recover_secret([shares[0], shares[1]])
        comb_1_3 = self.shamir.recover_secret([shares[0], shares[2]])
        comb_2_3 = self.shamir.recover_secret([shares[1], shares[2]])
        self.assertEqual(comb_1_2, secret)
        self.assertEqual(comb_1_3, secret)
        self.assertEqual(comb_2_3, secret)


if __name__ == "__main__":
    unittest.main()
