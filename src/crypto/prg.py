"""
CryptographicPRG (phiên bản động): PRG dựa trên AES-256-CTR.

- Seed có độ dài BẤT KỲ (bytes / str / int) -> được "kéo dài/nén" thành khóa
  AES-256 (32 byte) + nonce (16 byte) bằng HKDF-SHA256 (hoặc scrypt).
- Số lượng tham số / shape tùy chỉnh, mặc định 44.400 float32.
- Là luồng có trạng thái: gọi generate() nhiều lần sẽ nhận các đoạn kế tiếp
  của cùng một keystream; reset() để quay về đầu.

Yêu cầu:  pip install cryptography numpy   (torch là tùy chọn)
"""

import math
from typing import Sequence, Union

import numpy as np
from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.ciphers import Cipher, algorithms, modes
from cryptography.hazmat.primitives.kdf.hkdf import HKDF
from cryptography.hazmat.primitives.kdf.scrypt import Scrypt

DEFAULT_NUM_PARAMS = 44_400
KEY_SIZE = 32            # AES-256
NONCE_SIZE = 16          # khối CTR của AES
_CHUNK = 1 << 24         # đọc keystream mỗi lần tối đa 16 MiB để tiết kiệm RAM

SeedType = Union[bytes, bytearray, str, int]
Shape = Union[int, Sequence[int]]


def _seed_to_bytes(seed: SeedType) -> bytes:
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
    def __init__(self, seed: SeedType, context: bytes = b"", kdf: str = "hkdf"):
        """
        seed    : độ dài bất kỳ (>= 1 byte).
        context : nhãn phân tách miền; khác context => luồng ngẫu nhiên độc lập
                  dù cùng seed (vd: b"layer1.weights", b"layer2.weights").
        kdf     : "hkdf"  - nhanh, dùng khi seed đã có entropy tốt (khóa, hash...)
                  "scrypt"- chậm có chủ đích, dùng khi seed là mật khẩu/chuỗi ngắn
                  "raw"   - dùng nguyên seed làm khóa, yêu cầu đúng 32 byte
        """
        self._seed = _seed_to_bytes(seed)
        if len(self._seed) == 0:
            raise ValueError("Seed không được rỗng.")
        self._context = bytes(context)
        self._kdf = kdf
        self._key, self._nonce = self._derive(self._seed, self._context, kdf)
        self.reset()

    # ---------------- Kéo dài / chuẩn hóa seed ----------------
    @staticmethod
    def _derive(seed: bytes, context: bytes, kdf: str):
        total = KEY_SIZE + NONCE_SIZE
        if kdf == "hkdf":
            okm = HKDF(algorithm=hashes.SHA256(), length=total,
                       salt=None, info=b"CryptographicPRG|" + context).derive(seed)
        elif kdf == "scrypt":
            okm = Scrypt(salt=b"CryptographicPRG|" + context, length=total,
                         n=2 ** 15, r=8, p=1).derive(seed)
        elif kdf == "raw":
            if len(seed) != KEY_SIZE:
                raise ValueError("kdf='raw' yêu cầu seed đúng 32 byte.")
            okm = seed + HKDF(hashes.SHA256(), NONCE_SIZE, None,
                              b"nonce|" + context).derive(seed)
        else:
            raise ValueError("kdf phải là 'hkdf', 'scrypt' hoặc 'raw'.")
        return okm[:KEY_SIZE], okm[KEY_SIZE:]

    # ---------------- Keystream AES-256-CTR ----------------
    def reset(self):
        """Quay về đầu luồng: generate() sẽ lặp lại đúng chuỗi ban đầu."""
        self._enc = Cipher(algorithms.AES(self._key), modes.CTR(self._nonce)).encryptor()

    def _read(self, n_bytes: int) -> bytes:
        """Lấy n_bytes kế tiếp của keystream (chia khối để không tốn RAM)."""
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
            m += 1.0                             # (0, 1] để tránh log(0)
        return (m * 2.0 ** -24).astype(np.float32)

    # ---------------- API chính ----------------
    def generate(self, shape: Shape = DEFAULT_NUM_PARAMS, distribution: str = "uniform",
                 low: float = -1.0, high: float = 1.0, mean: float = 0.0,
                 std: float = 1.0, as_torch: bool = False):
        """
        shape : số nguyên (vd 44400) hoặc tuple (vd (200, 222)).
        distribution: "uniform" -> [low, high) ; "normal" -> N(mean, std^2).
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


if __name__ == "__main__":
    # 1) Seed ngắn / dài bất kỳ
    for s in [b"abc", "mat-khau-ngan", 12345, b"x" * 100]:
        t = CryptographicPRG(s).generate()
        print(f"seed={s!r:.20} -> {t.shape} {t.dtype}  mean={t.mean():+.4f}")

    # 2) Xác định: cùng seed => giống nhau
    a = CryptographicPRG("hello").generate()
    b = CryptographicPRG("hello").generate()
    print("cùng seed giống nhau :", np.array_equal(a, b))

    # 3) Context khác => luồng độc lập
    c = CryptographicPRG("hello", context=b"layer2").generate()
    print("khác context giống   :", np.array_equal(a, c))

    # 4) shape tùy ý + stateful + reset
    prg = CryptographicPRG("hello")
    x = prg.generate((200, 222))
    y = prg.generate((200, 222))
    prg.reset()
    z = prg.generate((200, 222))
    print("shape:", x.shape, "| 2 lần gọi khác nhau:", not np.array_equal(x, y),
          "| reset lặp lại:", np.array_equal(x, z))

    # 5) Phân phối chuẩn, kích thước lớn
    big = CryptographicPRG("hello").generate(5_000_000, distribution="normal")
    print(f"normal 5M: mean={big.mean():+.4f} std={big.std():.4f}")