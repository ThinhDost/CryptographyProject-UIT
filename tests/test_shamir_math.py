import secrets
import unittest
from itertools import combinations
try:
    from src.crypto.shamir_math import ShamirMath
except ModuleNotFoundError:
    from shamir_math import ShamirMath


class TestShamirMath(unittest.TestCase):
    def setUp(self):
        self.sm = ShamirMath(t=2, n=3)

    def test_prime_is_mersenne31(self):
        self.assertEqual(self.sm.p, 2**31 - 1)

    def test_extended_gcd(self):
        g, x, y = ShamirMath.extended_gcd(240, 46)
        self.assertEqual(g, 2)
        self.assertEqual(240 * x + 46 * y, g)

    def test_mod_inverse(self):
        for a in (1, 2, 12345, self.sm.p - 1, 987654321):
            self.assertEqual(a * self.sm.mod_inverse(a) % self.sm.p, 1)

    def test_inverse_of_zero(self):
        with self.assertRaises(ZeroDivisionError):
            self.sm.mod_inverse(0)

    def test_share_count_and_polynomial(self):
        shares, coeffs = self.sm.make_shares(42)
        self.assertEqual(len(shares), 3)
        self.assertEqual(len(coeffs), 2)          # bậc t-1 = 1
        self.assertEqual(coeffs[0], 42)           # f(0) = S
        for x, y in shares:
            self.assertEqual(y, (coeffs[0] + coeffs[1] * x) % self.sm.p)

    def test_reconstruct_any_pair(self):
        secret = 123456789
        shares, _ = self.sm.make_shares(secret)
        for combo in combinations(shares, 2):
            self.assertEqual(self.sm.reconstruct(list(combo)), secret)

    def test_reconstruct_all_three(self):
        shares, _ = self.sm.make_shares(777)
        self.assertEqual(self.sm.reconstruct(shares), 777)

    def test_not_enough_shares(self):
        shares, _ = self.sm.make_shares(5)
        with self.assertRaises(ValueError):
            self.sm.reconstruct([shares[0]])

    def test_duplicate_x(self):
        shares, _ = self.sm.make_shares(5)
        with self.assertRaises(ValueError):
            self.sm.reconstruct([shares[0], shares[0]])

    def test_edge_secrets(self):
        for s in (0, 1, self.sm.p - 1):
            shares, _ = self.sm.make_shares(s)
            self.assertEqual(self.sm.reconstruct(shares[:2]), s)

    def test_secret_out_of_range(self):
        with self.assertRaises(ValueError):
            self.sm.make_shares(self.sm.p)

    def test_random_secrets(self):
        for _ in range(500):
            s = secrets.randbelow(self.sm.p)
            shares, _ = self.sm.make_shares(s)
            for combo in combinations(shares, 2):
                self.assertEqual(self.sm.reconstruct(list(combo)), s)

    def test_general_threshold(self):
        sm = ShamirMath(t=3, n=5)
        shares, _ = sm.make_shares(2024)
        for combo in combinations(shares, 3):
            self.assertEqual(sm.reconstruct(list(combo)), 2024)


class TestShamirMathExtra(unittest.TestCase):
    """Các test bổ sung: vector cố định, tham số không hợp lệ, tính bảo mật."""

    def test_constructor_validation(self):
        with self.assertRaises(ValueError):
            ShamirMath(t=1, n=3)      # t < 2
        with self.assertRaises(ValueError):
            ShamirMath(t=4, n=3)      # t > n

    def test_horner_evaluate(self):
        sm = ShamirMath(t=3, n=5)
        # f(x) = 1 + 2x + 3x^2  ->  f(2) = 1 + 4 + 12 = 17
        self.assertEqual(sm.evaluate([1, 2, 3], 2), 17)

    def test_known_vector_degree1(self):
        sm = ShamirMath(t=2, n=3)
        # f(x) = 10 + 5x  ->  shares (1, 15), (2, 20), (3, 25)
        self.assertEqual(sm.reconstruct([(1, 15), (2, 20)]), 10)
        self.assertEqual(sm.reconstruct([(2, 20), (3, 25)]), 10)

    def test_known_vector_degree2(self):
        sm = ShamirMath(t=3, n=5)
        # f(x) = 7 + 3x + 2x^2 -> f(1)=12, f(2)=21, f(4)=51
        self.assertEqual(sm.reconstruct([(1, 12), (2, 21), (4, 51)]), 7)

    def test_mod_inverse_small_prime(self):
        sm = ShamirMath(t=2, n=3, p=7)
        self.assertEqual(sm.mod_inverse(3), 5)    # 3*5 = 15 = 1 (mod 7)

    def test_not_enough_shares_t3(self):
        sm = ShamirMath(t=3, n=5)
        shares, _ = sm.make_shares(99)
        with self.assertRaises(ValueError):
            sm.reconstruct(shares[:2])

    def test_tampered_share_gives_wrong_secret(self):
        sm = ShamirMath(t=2, n=3)
        shares, _ = sm.make_shares(555)
        bad = (shares[1][0], (shares[1][1] + 1) % sm.p)
        self.assertNotEqual(sm.reconstruct([shares[0], bad]), 555)

    def test_single_share_reveals_nothing(self):
        # Với 1 share (x, y) bất kỳ, mọi bí mật s đều khả dĩ:
        # luôn tồn tại a1 = (y - s) / x sao cho f(x) = s + a1*x = y.
        sm = ShamirMath(t=2, n=3)
        x, y = sm.make_shares(1234)[0][1]
        for s in (0, 1, 1234, sm.p - 1):
            a1 = (y - s) * sm.mod_inverse(x) % sm.p
            self.assertEqual(sm.evaluate([s, a1], x), y)

    def test_shares_within_field(self):
        sm = ShamirMath(t=2, n=3)
        for _ in range(100):
            shares, _ = sm.make_shares(secrets.randbelow(sm.p))
            for x, y in shares:
                self.assertTrue(0 <= y < sm.p)


if __name__ == "__main__":
    unittest.main(verbosity=2)