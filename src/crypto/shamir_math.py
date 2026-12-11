"""
Shamir's Secret Sharing Scheme over Finite Field Z_p (p = 2^31 - 1).
Topic 23 - Course Project: Secure Federated Learning with SecAgg+, Robustness & PQC ML-DSA-65.
Lead Author: TV1 (Crypto Architecture & SecAgg+ Lead).

Nền tảng toán học (Mathematical Foundation):
- Trường hữu hạn Z_p với p = 2^31 - 1 là số nguyên tố Mersenne thứ 8 (M31).
- Đa thức ngẫu nhiên: f(x) = S + a_1*x + a_2*x^2 + ... + a_{t-1}*x^{t-1} (mod p)
  trong đó S là bí mật cần chia, a_k là hệ số ngẫu nhiên trong Z_p.
- Các phần chia: (x_i, y_i) với y_i = f(x_i) (mod p), x_i ∈ {1, 2, ..., n}.
- Nội suy Lagrange tại x = 0 để phục hồi S:
  f(0) = sum_{j=1}^t ( y_j * prod_{m != j} ( -x_m * (x_j - x_m)^(-1) ) ) (mod p)

Dùng cho SecAgg+: Chia seed che giấu (b_i hoặc s_ij) thành n = 3 phần,
chỉ cần t = 2 phần để phục hồi khi có client bỏ cuộc (dropout recovery).
"""
from dataclasses import dataclass
import secrets
from typing import List, Tuple, Sequence

from src.common.config import PRIME_MERSENNE_31, SEED_FIELD_PRIME, THRESHOLD_T, NUM_CLIENTS_N


@dataclass(frozen=True)
class ShamirShare:
    """
    Đại diện cho một phần chia đơn (x, y) trong Z_p.
    - x: chỉ số điểm nội suy (x > 0, thường là 1, 2, 3 tương ứng 3 client)
    - y: giá trị của đa thức f tại điểm x, tức f(x) mod p
    """
    x: int
    y: int

    def __post_init__(self):
        # x phải là số nguyên dương (x=0 chính là giá trị bí mật, không được dùng)
        if self.x <= 0:
            raise ValueError(f"Share x-coordinate must be positive integer, got {self.x}")
        # y phải nằm trong khoảng [0, p-1] của trường Z_p
        if not (0 <= self.y < SEED_FIELD_PRIME):
            raise ValueError(f"Share y-value must be in [0, p-1], got {self.y}")


def extended_gcd(a: int, b: int) -> Tuple[int, int, int]:
    """
    Tính gcd(a, b) và hệ số Bézout (x, y) sao cho: a * x + b * y = gcd(a, b).

    Dùng thuật toán Euclid mở rộng (đệ quy).
    Mục đích: kiểm tra toán học và tính nghịch đảo modular cho nội suy Lagrange.

    Returns:
        Tuple (gcd, x, y) thỏa a*x + b*y = gcd.
    """
    if a == 0:
        # Trường hợp cơ sở: gcd(0, b) = b, hệ số (0, 1)
        return b, 0, 1
    # Gọi đệ quy: gcd(a, b) = gcd(b mod a, a)
    gcd_val, x1, y1 = extended_gcd(b % a, a)
    # Cập nhật hệ số Bézout ngược từ đệ quy
    x = y1 - (b // a) * x1
    y = x1
    return gcd_val, x, y


def mod_inverse(a: int, p: int = PRIME_MERSENNE_31) -> int:
    """
    Tính nghịch đảo nhân modular: a^(-1) mod p.
    Thỏa mãn: (a * mod_inverse(a, p)) % p == 1.

    Dùng trong bước tính hệ số Lagrange: lambda_j = num * denom^(-1) mod p.

    Raises:
        ValueError: Nếu a ≡ 0 (mod p) — không thể tính nghịch đảo của 0.
    """
    a = a % p
    if a == 0:
        raise ValueError("Cannot invert zero in finite field Z_p.")
    # Python 3.8+: pow(a, -1, p) dùng Extended Euclidean Algorithm dưới nền
    return pow(a, -1, p)


class ShamirMath:
    """
    Cài đặt Scheme Chia Sẻ Bí Mật Shamir (t, n) trên trường hữu hạn Z_p.

    Mặc định theo config SecAgg+:
      - Mersenne Prime p = 2^31 - 1
      - Ngưỡng t = 2 (cần ít nhất 2 phần chia để phục hồi)
      - Tổng n = 3 clients (3 bệnh viện)

    Quy trình sử dụng:
      1. split_secret(secret) → trả về n ShamirShare
      2. recover_secret(shares[:t]) → phục hồi lại secret ban đầu
    """

    def __init__(self, p: int = PRIME_MERSENNE_31, t: int = THRESHOLD_T, n: int = NUM_CLIENTS_N):
        if t > n:
            raise ValueError(f"Threshold t ({t}) cannot exceed total shares n ({n})")
        if t < 1:
            raise ValueError(f"Threshold t must be at least 1, got {t}")
        self.p: int = p
        self.t: int = t
        self.n: int = n

    def split_secret(self, secret: int, n: int = None, t: int = None) -> List[ShamirShare]:
        """
        Chia bí mật S thành n phần chia bằng đa thức ngẫu nhiên bậc (t - 1):
        f(x) = S + a_1*x + ... + a_{t-1}*x^{t-1} (mod p)

        Args:
            secret: Số nguyên bí mật trong [0, p - 1].
            n: Số phần chia cần tạo (mặc định self.n = 3).
            t: Ngưỡng tái tạo (mặc định self.t = 2).

        Returns:
            Danh sách n ShamirShare với x-coordinate phân biệt trong {1, 2, ..., n}.
        """
        n = n or self.n
        t = t or self.t

        # Kiểm tra bí mật hợp lệ trong trường Z_p
        if not (0 <= secret < self.p):
            raise ValueError(f"Secret must be in range [0, {self.p - 1}], got {secret}")
        if t > n:
            raise ValueError(f"Threshold t ({t}) cannot exceed n ({n})")

        # Tạo (t - 1) hệ số ngẫu nhiên a_k trong [0, p - 1] bằng CSPRNG (an toàn mã hóa)
        # Phần tử đầu tiên là chính bí mật S (hệ số bậc 0, f(0) = S)
        coefficients: List[int] = [secret] + [secrets.randbelow(self.p) for _ in range(t - 1)]

        shares: List[ShamirShare] = []
        for x in range(1, n + 1):
            # Tính giá trị đa thức tại x bằng phương pháp Horner (tối ưu số phép nhân):
            # f(x) = (...((a_{t-1} * x + a_{t-2}) * x + ...) * x + S) mod p
            y = 0
            for coeff in reversed(coefficients):
                y = (y * x + coeff) % self.p
            shares.append(ShamirShare(x=x, y=y))

        return shares

    def recover_secret(self, shares: Sequence[ShamirShare], t: int = None) -> int:
        """
        Phục hồi bí mật gốc S = f(0) từ ít nhất t phần chia
        bằng phép nội suy Lagrange trong trường Z_p.

        Công thức nội suy Lagrange tại điểm x = 0:
            f(0) = sum_{j=0}^{k-1} y_j * prod_{m != j} ( -x_m / (x_j - x_m) ) mod p

        Args:
            shares: Dãy ít nhất t ShamirShare.
            t: Ngưỡng tái tạo (mặc định self.t = 2).

        Returns:
            Bí mật nguyên S đã phục hồi, nằm trong [0, p - 1].

        Raises:
            ValueError: Nếu ít hơn t phần chia hoặc có x-coordinate trùng nhau.
        """
        t = t or self.t
        if len(shares) < t:
            raise ValueError(f"Insufficient shares to reconstruct secret: got {len(shares)}, required {t}")

        # Chỉ lấy t phần chia đầu tiên để nội suy (đủ để xác định đa thức bậc t-1)
        selected_shares = shares[:t]
        if any(not (0 <= share.y < self.p) for share in selected_shares):
            raise ValueError("Share y-value is outside the configured finite field")
        x_coords = [s.x for s in selected_shares]
        # Đảm bảo không có điểm nội suy trùng nhau (điều kiện nội suy Lagrange hợp lệ)
        if len(set(x_coords)) != len(x_coords):
            raise ValueError(f"Duplicate x-coordinates detected in shares: {x_coords}")

        secret = 0
        for j, share_j in enumerate(selected_shares):
            x_j = share_j.x
            y_j = share_j.y

            # Tính đa thức cơ sở Lagrange tại x=0 cho phần tử thứ j:
            # l_j(0) = prod_{m != j} ( (0 - x_m) / (x_j - x_m) ) mod p
            numerator = 1
            denominator = 1
            for m, share_m in enumerate(selected_shares):
                if m == j:
                    continue  # Bỏ qua chính nó trong tích
                x_m = share_m.x
                numerator = (numerator * (-x_m)) % self.p    # Tử số: (-x_m)
                denominator = (denominator * (x_j - x_m)) % self.p  # Mẫu số: (x_j - x_m)

            # Hệ số Lagrange: lambda_j = tử / mẫu (mod p) = tử * mẫu^(-1) mod p
            lambda_j = (numerator * mod_inverse(denominator, self.p)) % self.p
            # Đóng góp của phần tử thứ j vào tổng: y_j * lambda_j
            term = (y_j * lambda_j) % self.p
            secret = (secret + term) % self.p

        return secret
