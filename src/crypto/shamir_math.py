#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
ShamirMath - Chia sẻ bí mật Shamir (t, n) trên trường nguyên tố Z_p
với p = 2^31 - 1 (số nguyên tố Mersenne M31 = 2147483647).

Gồm:
  1. Thuật toán Euclid mở rộng -> nghịch đảo modulo.
  2. Sinh đa thức ngẫu nhiên f(x) = S + a1*x + ... + a_{t-1}*x^{t-1} (mod p)
     và tạo n mảnh (shares) (i, f(i)), i = 1..n.
  3. Nội suy Lagrange tại x = 0 để khôi phục bí mật S = f(0) (mod p).

Mặc định: t = 2, n = 3  =>  f(x) = S + a1*x (mod p), đa thức bậc 1.
"""

import secrets
from itertools import combinations


class ShamirMath:
    # Số nguyên tố Mersenne: 2^31 - 1
    P = (1 << 31) - 1  # 2147483647

    def __init__(self, t: int = 2, n: int = 3, p: int = None):
        self.p = p if p is not None else self.P
        if not (2 <= t <= n):
            raise ValueError("Yêu cầu 2 <= t <= n")
        if n >= self.p:
            raise ValueError("n phải nhỏ hơn p")
        self.t = t
        self.n = n

    # ------------------------------------------------------------------
    # 1. Euclid mở rộng & nghịch đảo modulo
    # ------------------------------------------------------------------
    @staticmethod
    def extended_gcd(a: int, b: int):
        """
        Trả về (g, x, y) sao cho a*x + b*y = g = gcd(a, b).
        Cài đặt lặp (không đệ quy) để tránh tràn stack.
        """
        old_r, r = a, b
        old_x, x = 1, 0
        old_y, y = 0, 1
        while r != 0:
            q = old_r // r
            old_r, r = r, old_r - q * r
            old_x, x = x, old_x - q * x
            old_y, y = y, old_y - q * y
        return old_r, old_x, old_y

    def mod_inverse(self, a: int) -> int:
        """Nghịch đảo của a modulo p: a * a^{-1} ≡ 1 (mod p)."""
        a %= self.p
        if a == 0:
            raise ZeroDivisionError("0 không có nghịch đảo modulo p")
        g, x, _ = self.extended_gcd(a, self.p)
        if g != 1:
            raise ValueError("a và p không nguyên tố cùng nhau")
        return x % self.p

    # ------------------------------------------------------------------
    # 2. Sinh đa thức ngẫu nhiên và tạo shares
    # ------------------------------------------------------------------
    def generate_polynomial(self, secret: int):
        """
        Sinh hệ số [S, a1, ..., a_{t-1}] của f(x) = S + a1*x + ... (mod p).
        Các a_i được lấy ngẫu nhiên an toàn (secrets) trong [1, p-1];
        a_{t-1} != 0 để đảm bảo đúng bậc t-1.
        """
        if not (0 <= secret < self.p):
            raise ValueError(f"Bí mật phải thuộc [0, {self.p - 1}]")
        coeffs = [secret]
        for _ in range(self.t - 1):
            coeffs.append(secrets.randbelow(self.p - 1) + 1)
        return coeffs

    def evaluate(self, coeffs, x: int) -> int:
        """Tính f(x) mod p bằng sơ đồ Horner."""
        result = 0
        for c in reversed(coeffs):
            result = (result * x + c) % self.p
        return result

    def make_shares(self, secret: int):
        """
        Tạo n mảnh: [(1, f(1)), (2, f(2)), ..., (n, f(n))].
        Trả về (shares, coeffs) - coeffs chỉ để minh hoạ/gỡ lỗi.
        """
        coeffs = self.generate_polynomial(secret)
        shares = [(i, self.evaluate(coeffs, i)) for i in range(1, self.n + 1)]
        return shares, coeffs

    # ------------------------------------------------------------------
    # 3. Nội suy Lagrange tại x = 0
    # ------------------------------------------------------------------
    def reconstruct(self, shares) -> int:
        """
        Khôi phục S = f(0) từ >= t shares khác nhau:
            S = sum_i y_i * prod_{j != i} ( x_j / (x_j - x_i) )  (mod p)
        """
        if len(shares) < self.t:
            raise ValueError(f"Cần ít nhất t = {self.t} mảnh")
        xs = [x for x, _ in shares]
        if len(set(xs)) != len(xs):
            raise ValueError("Các hoành độ x của shares phải khác nhau")

        secret = 0
        for i, (xi, yi) in enumerate(shares):
            num, den = 1, 1
            for j, (xj, _) in enumerate(shares):
                if i == j:
                    continue
                num = (num * (-xj)) % self.p          # (0 - xj)
                den = (den * (xi - xj)) % self.p      # (xi - xj)
            lagrange_i = (num * self.mod_inverse(den)) % self.p
            secret = (secret + yi * lagrange_i) % self.p
        return secret


# ----------------------------------------------------------------------
# Demo & kiểm thử
# ----------------------------------------------------------------------
def main():
    sm = ShamirMath(t=2, n=3)
    print(f"p = 2^31 - 1 = {sm.p}")

    # Kiểm tra Euclid mở rộng / nghịch đảo
    for a in (2, 12345, 987654321):
        inv = sm.mod_inverse(a)
        assert (a * inv) % sm.p == 1
        print(f"inv({a}) = {inv}  ->  a*inv mod p = {(a * inv) % sm.p}")

    # Tạo shares
    secret = 123456789
    shares, coeffs = sm.make_shares(secret)
    print(f"\nBí mật S      = {secret}")
    print(f"Đa thức f(x)  = {coeffs[0]} + {coeffs[1]}*x  (mod p)")
    for s in shares:
        print(f"Share: {s}")

    # Khôi phục từ mọi tổ hợp t = 2 shares
    print("\nKhôi phục:")
    for combo in combinations(shares, sm.t):
        rec = sm.reconstruct(list(combo))
        print(f"  {combo} -> S = {rec}  {'OK' if rec == secret else 'SAI'}")
        assert rec == secret

    # Thử với 1 share (không đủ ngưỡng)
    try:
        sm.reconstruct([shares[0]])
    except ValueError as e:
        print(f"\n1 share -> lỗi như mong đợi: {e}")

    # Kiểm thử ngẫu nhiên
    for _ in range(1000):
        s = secrets.randbelow(sm.p)
        sh, _ = sm.make_shares(s)
        for combo in combinations(sh, sm.t):
            assert sm.reconstruct(list(combo)) == s
    print("Kiểm thử ngẫu nhiên 1000 bí mật: tất cả đều đúng.")


if __name__ == "__main__":
    main()