"""
cryptographic_prg.py - Thư viện PRG mật mã học dựa trên AES-256-CTR.

Chỉ chứa lớp CryptographicPRG (không có hàm main). Dùng ở bất kỳ file nào khác bằng:

    from cryptographic_prg import CryptographicPRG
    prg = CryptographicPRG("seed-bat-ky")
    tensor = prg.generate(44_400)          # 44.400 tham số float32

Kiểm thử: chạy file test_cryptographic_prg.py

Yêu cầu:  pip install cryptography numpy   (torch là tùy chọn)
"""

import math
from typing import Optional, Sequence, Union

import numpy as np
from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.ciphers import Cipher, algorithms, modes
from cryptography.hazmat.primitives.kdf.hkdf import HKDF
from cryptography.hazmat.primitives.kdf.scrypt import Scrypt

__all__ = ["CryptographicPRG", "DEFAULT_NUM_PARAMS"]

DEFAULT_NUM_PARAMS = 44_400
KEY_SIZE = 32            # AES-256
NONCE_SIZE = 16          # khối đếm CTR của AES
_CHUNK = 1 << 24         # đọc keystream tối đa 16 MiB mỗi lần để tiết kiệm RAM

SeedType = Union[bytes, bytearray, str, int]
Shape = Union[int, Sequence[int]]


def _seed_to_bytes(seed: SeedType) -> bytes:
    if isinstance(seed, bool):
        raise TypeError("Seed phải là bytes, str hoặc int.")
    if isinstance(seed, (bytes, bytearray)):
        return bytes(seed)
    if isinstance(seed, str):
        return seed.encode("utf-8")
    if isinstance(seed, int):
        if seed < 0:
            raise ValueError("Seed kiểu int phải >= 0.")
        return seed.to_bytes(max(1, (seed.bit_length() + 7) // 8), "big")
    raise TypeError("Seed phải là bytes, str hoặc int.")


class CryptographicPRG:
    def __init__(self, seed: SeedType, context: bytes = b"", kdf: str = "hkdf",
                 nonce: Optional[bytes] = None):
        """
        seed    : độ dài bất kỳ (>= 1 byte), kiểu bytes / str / int.
        context : nhãn phân tách; khác context => luồng ngẫu nhiên độc lập.
        kdf     : "hkdf"   - nhanh, seed đã có entropy tốt.
                  "scrypt" - chậm có chủ đích, dùng cho mật khẩu / seed ngắn.
                  "raw"    - dùng nguyên seed làm khóa (đúng 32 byte);
                             có thể tự đặt nonce 16 byte (dùng cho test vector).
        """
        self._seed = _seed_to_bytes(seed)
        if len(self._seed) == 0:
            raise ValueError("Seed không được rỗng.")
        if nonce is not None and kdf != "raw":
            raise ValueError("Chỉ được tự đặt nonce khi kdf='raw'.")
        self._context = bytes(context)
        self._key, self._nonce = self._derive(self._seed, self._context, kdf, nonce)
        self.reset()

    # ---------------- Kéo dài / chuẩn hóa seed ----------------
    @staticmethod
    def _derive(seed: bytes, context: bytes, kdf: str, nonce: Optional[bytes]):
        total = KEY_SIZE + NONCE_SIZE
        if kdf == "hkdf":
            okm = HKDF(algorithm=hashes.SHA256(), length=total, salt=None,
                       info=b"CryptographicPRG|" + context).derive(seed)
            return okm[:KEY_SIZE], okm[KEY_SIZE:]
        if kdf == "scrypt":
            okm = Scrypt(salt=b"CryptographicPRG|" + context, length=total,
                         n=2 ** 15, r=8, p=1).derive(seed)
            return okm[:KEY_SIZE], okm[KEY_SIZE:]
        if kdf == "raw":
            if len(seed) != KEY_SIZE:
                raise ValueError("kdf='raw' yêu cầu seed đúng 32 byte.")
            if nonce is None:
                nonce = HKDF(hashes.SHA256(), NONCE_SIZE, None,
                             b"nonce|" + context).derive(seed)
            if len(nonce) != NONCE_SIZE:
                raise ValueError("Nonce phải dài đúng 16 byte.")
            return seed, bytes(nonce)
        raise ValueError("kdf phải là 'hkdf', 'scrypt' hoặc 'raw'.")

    # ---------------- Keystream AES-256-CTR ----------------
    def reset(self):
        """Quay về đầu luồng: generate() sẽ lặp lại đúng chuỗi ban đầu."""
        self._enc = Cipher(algorithms.AES(self._key), modes.CTR(self._nonce)).encryptor()

    def _read(self, n_bytes: int) -> bytes:
        """Lấy n_bytes kế tiếp của keystream (đọc theo khối để không tốn RAM)."""
        parts, remaining = [], n_bytes
        while remaining > 0:
            step = min(remaining, _CHUNK)
            parts.append(self._enc.update(bytes(step)))   # 0 XOR keystream = keystream
            remaining -= step
        return b"".join(parts)

    # ---------------- Byte -> float32 ----------------
    def _uniform(self, n: int, open_zero: bool = False) -> np.ndarray:
        u32 = np.frombuffer(self._read(n * 4), dtype="<u4")
        m = (u32 >> 8).astype(np.float64)        # 24 bit cao = độ chính xác float32
        if open_zero:
            m += 1.0                             # khoảng (0, 1] để tránh log(0)
        return (m * 2.0 ** -24).astype(np.float32)

    # ---------------- API chính ----------------
    def generate(self, shape: Shape = DEFAULT_NUM_PARAMS, distribution: str = "uniform",
                 low: float = -1.0, high: float = 1.0, mean: float = 0.0,
                 std: float = 1.0, as_torch: bool = False):
        """
        shape : số nguyên (vd 44400) hoặc tuple (vd (200, 222)).
        distribution: "uniform" -> [low, high) ; "normal" -> N(mean, std^2).
        Trả về numpy float32 (hoặc torch.Tensor nếu as_torch=True).
        """
        shape = (shape,) if isinstance(shape, int) else tuple(shape)
        if any(d < 0 for d in shape):
            raise ValueError("shape không được có chiều âm.")
        n = math.prod(shape)

        if distribution == "uniform":
            out = low + (high - low) * self._uniform(n)
        elif distribution == "normal":
            pairs = (n + 1) // 2
            u = self._uniform(2 * pairs, open_zero=True).astype(np.float64)
            u1, u2 = u[:pairs], u[pairs:]
            r = np.sqrt(-2.0 * np.log(u1))
            z = np.concatenate([r * np.cos(2 * np.pi * u2), r * np.sin(2 * np.pi * u2)])
            out = mean + std * z[:n]
        else:
            raise ValueError("distribution phải là 'uniform' hoặc 'normal'.")

        out = np.ascontiguousarray(out, dtype=np.float32).reshape(shape)
        if as_torch:
            import torch
            return torch.from_numpy(out)
        return out