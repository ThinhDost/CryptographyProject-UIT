"""
Sơ đồ Pairwise Masking và Double-Masking cho giao thức SecAgg+.
Topic 23 - Course Project: Secure Federated Learning with SecAgg+, Robustness & PQC ML-DSA-65.
Lead Author: TV1 (Crypto Architecture & SecAgg+ Lead).

Nền tảng toán học & Đặc tả giao thức:
- Trao đổi khóa: ECDH trên đường cong Curve25519 (X25519, RFC 7748).
  Bí mật chung: s_{ij} = ECDH(sk_i, pk_j) == ECDH(sk_j, pk_i) (đối xứng).
- Ánh xạ sang Z_p:
  Pairwise seed s_{ij} ∈ Z_p được tính:
  s_{ij} = int.from_bytes(SHA256(s_{ij} || min(i,j) || max(i,j)), 'big') mod p.
- Self-mask seed b_i: Lấy mẫu ngẫu nhiên từ Z_p qua CSPRNG secrets.randbelow(p).
- Quy tắc thứ tự từ điển (Lexicographical Ordering Rule):
  Với tập hợp clients đang hoạt động U:
  y_i = q_i + sum_{j in U, j > i} PRG(s_{ij}) - sum_{j in U, j < i} PRG(s_{ji}) + PRG(b_i)  (mod 2^64)
  với q_i = round(Delta_i * 2^44) mod 2^64 và PRG cho số nguyên đều trên Z_{2^64}.
  Nhờ vậy y_i không phân biệt được với ngẫu nhiên đều (giả định AES-256-CTR là PRG).
- Tính chất triệt tiêu Double-Masking:
  Khi cộng tất cả y_i của các client trong U, các mặt nạ pairwise triệt tiêu nhau:
  sum_{i in U} sum_{j in U, j > i} PRG(s_{ij}) - sum_{i in U} sum_{j in U, j < i} PRG(s_{ji}) == 0.
  → Server chỉ thu được tổng Delta thực, không thấy gradient riêng của từng client.
"""
import hashlib
import secrets
from typing import Dict, List, Tuple, Sequence, Optional
import numpy as np

from cryptography.hazmat.primitives.asymmetric import x25519
from cryptography.hazmat.primitives import serialization

from src.common.config import (
    SEED_FIELD_PRIME,
    SECAGG_QUANTIZATION_SCALE,
    SEED_SECURITY_BITS,
    THRESHOLD_T,
    NUM_CLIENTS_N,
    TOTAL_MODEL_PARAMS,
)
from src.crypto.prg import CryptographicPRG, zeroize_bytes
from src.crypto.shamir_math import ShamirMath, ShamirShare


# |q_i| < 2^60 nên tổng của 3 client vẫn nằm trong int64, không tràn âm thầm.
MAX_QUANTIZABLE_ABS = 2.0**60 / SECAGG_QUANTIZATION_SCALE  # 65.536 mỗi tham số


def quantize_to_uint64(values: np.ndarray, scale: int = SECAGG_QUANTIZATION_SCALE) -> np.ndarray:
    """Mã hóa dấu phẩy tĩnh: round(values * scale), biểu diễn bù hai trong Z_{2^64}."""
    arr = np.asarray(values, dtype=np.float64)
    if not np.isfinite(arr).all():
        raise ValueError("Cannot quantize non-finite values (NaN or Inf)")
    if arr.size and np.abs(arr).max() >= MAX_QUANTIZABLE_ABS:
        raise ValueError(f"Update magnitude must be below {MAX_QUANTIZABLE_ABS:.0f} to be quantized safely")
    return np.rint(arr * scale).astype(np.int64).view(np.uint64)


def dequantize_from_uint64(encoded: np.ndarray, scale: int = SECAGG_QUANTIZATION_SCALE) -> np.ndarray:
    """Giải mã phần tử Z_{2^64} về float64 có dấu. Vector còn mặt nạ phải đi qua hàm này trước khi ép float32."""
    if encoded.dtype != np.uint64:
        raise TypeError(f"Expected np.uint64 array, got {encoded.dtype}")
    return encoded.view(np.int64).astype(np.float64) / scale


def generate_x25519_keypair() -> Tuple[x25519.X25519PrivateKey, bytes]:
    """
    Tạo cặp khóa X25519 mới cho một client.

    Returns:
        (sk, pk_bytes): Private key và 32-byte public key raw.
    X25519 dùng đường cong Curve25519, an toàn và hiệu quả trên CPU.
    """
    sk = x25519.X25519PrivateKey.generate()  # Tạo private key ngẫu nhiên an toàn
    pk_bytes = sk.public_key().public_bytes(
        encoding=serialization.Encoding.Raw,
        format=serialization.PublicFormat.Raw,
    )
    return sk, pk_bytes


def compute_ecdh_shared_secret(
    sk: x25519.X25519PrivateKey,
    peer_pk_bytes: bytes,
) -> bytes:
    """
    Tính bí mật chung ECDH (32 bytes) với khóa công khai X25519 của peer.

    Tính chất: ECDH(sk_i, pk_j) == ECDH(sk_j, pk_i) — đối xứng theo cả 2 phía.
    """
    peer_pk = x25519.X25519PublicKey.from_public_bytes(peer_pk_bytes)
    return sk.exchange(peer_pk)  # Trả về 32-byte shared secret thô


def derive_pairwise_seed_zp(
    shared_secret_bytes: bytes,
    client_a_idx: int,
    client_b_idx: int,
    p: int = SEED_FIELD_PRIME,
) -> int:
    """
    Ánh xạ xác định ECDH shared secret thô và chỉ số client đã sắp xếp
    thành seed trong Z_p (0 <= seed < p).

    Sắp xếp chỉ số (min, max) đảm bảo:
    derive(sk_a, pk_b, a, b) == derive(sk_b, pk_a, b, a) — tính đối xứng bắt buộc.
    """
    # Sắp xếp để đảm bảo tính đối xứng: bất kể ai gọi hàm trước
    min_idx, max_idx = sorted([client_a_idx, client_b_idx])
    # Context string với domain separation để tránh reuse giữa các cặp client
    context = f"SecAggPlus:PairwiseSeed:{min_idx}:{max_idx}".encode("utf-8")
    # Hash shared_secret + context → 32 bytes → ánh xạ vào Z_p
    digest = hashlib.sha256(shared_secret_bytes + context).digest()
    seed_zp = int.from_bytes(digest, byteorder="big") % p
    return seed_zp


class SecAggMasker:
    """
    Thực hiện Double-Masking trên vector cập nhật mô hình cục bộ Delta_i.
    Quản lý pairwise seeds s_{ij} và self-seed b_i, và tạo Shamir shares
    cho cả hai loại seed phục vụ dropout recovery.

    Quy trình sử dụng (Flow F6):
      1. Khởi tạo: generate_x25519_keypair()
      2. Trao đổi pk_bytes với tất cả peer
      3. establish_pairwise_seeds(peer_public_keys) → tính s_{ij} cho mỗi peer
      4. compute_masked_vector(delta, active_cohort) → tạo y_i che giấu
      5. generate_self_seed_shares() / generate_pairwise_seed_shares() → chia seed
      6. zeroize() sau khi hoàn tất round
    """

    def __init__(
        self,
        client_idx: int,
        p: int = SEED_FIELD_PRIME,
        t: int = THRESHOLD_T,
        n: int = NUM_CLIENTS_N,
        param_dimension: int = TOTAL_MODEL_PARAMS,
    ):
        """
        Args:
            client_idx: Định danh client 1-indexed (1 <= client_idx <= n).
            p: Modulo của trường hữu hạn Z_p (Mersenne prime).
            t: Ngưỡng Shamir (mặc định 2 — đủ để phục hồi khi có 1 dropout).
            n: Tổng số client trong cohort (mặc định 3 bệnh viện).
            param_dimension: Số tham số mô hình (mặc định 44,400 của ToyCNN).
        """
        if not (1 <= client_idx <= n):
            raise ValueError(f"client_idx must be in range [1, {n}], got {client_idx}")

        self.client_idx: int = client_idx
        self.p: int = p
        self.t: int = t
        self.n: int = n
        self.param_dimension: int = param_dimension

        # Module Shamir SSS để chia seed thành n phần (dùng khi recovery)
        self.shamir = ShamirMath(p=p, t=t, n=n)

        # Tạo self-seed b_i ngẫu nhiên trong Z_p — dùng CSPRNG an toàn
        if self.p > (1 << SEED_SECURITY_BITS):
            self.self_seed: int = secrets.randbits(SEED_SECURITY_BITS) | (1 << (SEED_SECURITY_BITS - 1))
        else:
            self.self_seed = secrets.randbelow(self.p)

        # Tạo cặp khóa ECDH X25519 (sk bí mật, pk_bytes chia sẻ với peers)
        self.sk, self.pk_bytes = generate_x25519_keypair()

        # Kho lưu trữ pairwise seeds: peer_idx → seed_in_zp
        self.pairwise_seeds: Dict[int, int] = {}

    def establish_pairwise_seeds(
        self,
        peer_public_keys: Dict[int, bytes],
    ) -> None:
        """
        Tính pairwise shared seed với tất cả peer clients qua ECDH.

        Mỗi seed s_{ij} được tính từ ECDH(sk_i, pk_j) → hash → mod p.
        Kết quả đối xứng: client i và client j sẽ tính ra cùng seed s_{ij}.

        Args:
            peer_public_keys: Từ điển peer_idx → 32-byte X25519 public key.
        """
        for peer_idx, peer_pk_bytes in peer_public_keys.items():
            if peer_idx == self.client_idx:
                continue  # Bỏ qua bản thân
            # Bước 1: ECDH trao đổi khóa → shared secret thô 32 bytes
            raw_ecdh = compute_ecdh_shared_secret(self.sk, peer_pk_bytes)
            # Bước 2: Ánh xạ shared secret vào Z_p với context domain separation
            seed_zp = derive_pairwise_seed_zp(raw_ecdh, self.client_idx, peer_idx, self.p)
            self.pairwise_seeds[peer_idx] = seed_zp

    def compute_masked_vector(
        self,
        delta: np.ndarray,
        active_cohort: Sequence[int],
    ) -> np.ndarray:
        """
        Áp dụng double-masking SecAgg+ vào Delta_i trên Z_{2^64} (Flow F6):
        y_i = q_i + PRG(b_i) + sum_{j > i} PRG(s_{ij}) - sum_{j < i} PRG(s_{ji})  (mod 2^64)
        với q_i là Delta_i mã hóa dấu phẩy tĩnh (quantize_to_uint64).

        Quy tắc dấu (Lexicographical Ordering):
          - Nếu client_idx < peer_idx: CỘNG PRG(s_{ij}) vào y_i
          - Nếu client_idx > peer_idx: TRỪ PRG(s_{ji}) khỏi y_i
        Điều này đảm bảo khi cộng tất cả y_i: tất cả pairwise masks sẽ triệt tiêu.

        Args:
            delta: Mảng NumPy float32 của cập nhật mô hình (chiều param_dimension).
            active_cohort: Danh sách chỉ số client đang hoạt động trong round hiện tại.

        Returns:
            y_i: Mảng NumPy uint64 của cập nhật đã che giấu.
        """
        if len(delta) != self.param_dimension:
            raise ValueError(f"Delta dimension mismatch: expected {self.param_dimension}, got {len(delta)}")

        y_i = quantize_to_uint64(delta)
        with np.errstate(over="ignore"):  # tràn số là phép modulo 2^64 có chủ đích
            # Bước 1: self-mask +PRG(b_i) — che giấu riêng của chính client này
            with CryptographicPRG(self.self_seed) as prg_self:
                y_i += prg_self.generate_uint64_array(self.param_dimension)

            # Bước 2: pairwise masks theo thứ tự từ điển
            for peer_idx in active_cohort:
                if peer_idx == self.client_idx:
                    continue  # Bỏ qua bản thân

                if peer_idx not in self.pairwise_seeds:
                    raise KeyError(f"Pairwise seed for peer {peer_idx} not established")

                with CryptographicPRG(self.pairwise_seeds[peer_idx]) as prg_pair:
                    mask_pair = prg_pair.generate_uint64_array(self.param_dimension)
                if self.client_idx < peer_idx:
                    # Index nhỏ hơn: CỘNG mặt nạ pairwise (sẽ bị trừ bởi peer lớn hơn)
                    y_i += mask_pair
                else:
                    # Index lớn hơn: TRỪ mặt nạ pairwise (để bù trừ với peer nhỏ hơn)
                    y_i -= mask_pair
        return y_i

    def generate_self_seed_shares(self) -> List[ShamirShare]:
        """
        Chia self-seed b_i thành n Shamir shares trong Z_p.

        Mục đích (Flow F9 - Dropout Recovery):
        Nếu client này TỒN TẠI sau round, server dùng các share này
        để phục hồi b_i và trừ PRG(b_i) khỏi tổng che giấu.
        """
        return self.shamir.split_secret(self.self_seed, n=self.n, t=self.t)

    def generate_pairwise_seed_shares(self, peer_idx: int) -> List[ShamirShare]:
        """
        Chia pairwise seed s_{ij} thành n Shamir shares trong Z_p.

        Mục đích (Flow F9 - Dropout Recovery):
        Nếu peer_idx BỎ CUỘC, server dùng các share này từ clients còn lại
        để phục hồi s_{ij} và trừ/cộng PRG(s_{ij}) ra khỏi tổng.

        Args:
            peer_idx: Chỉ số client peer đã hoặc có thể bỏ cuộc.
        """
        if peer_idx not in self.pairwise_seeds:
            raise KeyError(f"Pairwise seed for peer {peer_idx} not found")
        seed = self.pairwise_seeds[peer_idx]
        return self.shamir.split_secret(seed, n=self.n, t=self.t)

    def zeroize(self) -> None:
        """
        Xóa self-seed và tất cả pairwise seeds đã lưu trữ (Flow F14).
        Gọi sau khi hoàn tất round để bảo mật bộ nhớ.
        """
        self.self_seed = 0  # Ghi đè self-seed bằng 0
        for peer_idx in list(self.pairwise_seeds.keys()):
            self.pairwise_seeds[peer_idx] = 0  # Ghi đè từng pairwise seed
