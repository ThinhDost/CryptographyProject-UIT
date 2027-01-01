"""
Pseudorandom Generator (PRG) mã hóa dựa trên AES-256-CTR.
Topic 23 - Course Project: Secure Federated Learning with SecAgg+, Robustness & PQC ML-DSA-65.
Lead Author: TV1 (Crypto Architecture & SecAgg+ Lead).

Mô tả kỹ thuật:
- Chuẩn: AES-256 ở chế độ Counter (CTR) theo NIST SP 800-38A.
- Kích thước khóa: 32 bytes (256 bits).
- Nonce/IV: 16 bytes, vector zero xác định (deterministic) để mở rộng seed.
- Đầu ra: Vector xác định có độ dài N (mặc định TOTAL_MODEL_PARAMS = 44,400).
- Mặt nạ SecAgg+ dùng generate_uint64_array(): mỗi 8 byte keystream là một số nguyên
  đều trên [0, 2^64 - 1], cộng trừ modulo 2^64.
- generate_float_array() giữ lại để tương thích, KHÔNG dùng làm mặt nạ:
  Các khối 32-bit giả ngẫu nhiên được hiểu là int32, chuẩn hóa về [-1.0, 1.0]:
  v_k = (int32_val / 2^31) * scale
- Zeroization: Xóa tường minh khóa và bộ đệm trung gian trong RAM.
- Tương thích: Hoạt động với NumPy float32 arrays và PyTorch Tensors.

Vai trò trong SecAgg+:
  - Mở rộng seed s_{ij} (pairwise) và b_i (self-seed) thành vector mặt nạ
    có cùng chiều với Delta_i của mô hình ToyCNN (44,400 params).
"""
import hashlib
from typing import Union, Any
import numpy as np

try:
    import torch
    HAS_TORCH = True
except ImportError:
    torch = None
    HAS_TORCH = False

from cryptography.hazmat.primitives.ciphers import Cipher, algorithms, modes
from cryptography.hazmat.backends import default_backend

from src.common.config import (
    PRG_KEY_BYTES,
    PRG_NONCE_BYTES,
    TOTAL_MODEL_PARAMS,
    SEED_BYTES,
    SEED_FIELD_PRIME,
    SEED_SECURITY_BITS,
)


def zeroize_bytes(buffer: bytearray) -> None:
    """
    Xóa toàn bộ bộ đệm nhạy cảm trong RAM bằng cách ghi đè bằng byte zero.

    Theo OWASP Memory Zeroization best practices:
    Sau khi dùng xong khóa/seed mã hóa, PHẢI xóa khỏi bộ nhớ để
    ngăn kẻ tấn công đọc bộ nhớ dump hoặc side-channel leakage.
    """
    if isinstance(buffer, bytearray):
        for i in range(len(buffer)):
            buffer[i] = 0


def seed_to_key_bytes(seed: Union[int, bytes]) -> bytes:
    """
    Ánh xạ xác định (deterministic) một seed nguyên (từ Z_p) hoặc bytes thô
    thành khóa AES-256 32 bytes bằng SHA-256 với domain separation prefix.

    Domain separation prefix ngăn chặn việc dùng cùng seed cho nhiều mục đích khác nhau.
    """
    if isinstance(seed, int):
        # Seed là số nguyên trong Z_p → mã hóa thành bytes rồi hash
        if not (0 <= seed < SEED_FIELD_PRIME):
            raise ValueError(f"Integer seed must be in range [0, {SEED_FIELD_PRIME - 1}], got {seed}")
        if seed.bit_length() > SEED_SECURITY_BITS:
            raise ValueError("Integer seed exceeds the configured 256-bit seed size")
        domain_prefix = b"SecAggPlus:Seed:AES256Key:"
        seed_raw = domain_prefix + seed.to_bytes(SEED_BYTES, byteorder="big", signed=False)
        return hashlib.sha256(seed_raw).digest()  # 32 bytes
    elif isinstance(seed, bytes):
        if len(seed) == PRG_KEY_BYTES:
            return seed  # Đã đúng 32 bytes, dùng trực tiếp
        # Hash để chuẩn hóa về đúng 32 bytes
        domain_prefix = b"SecAggPlus:RawSeed:AES256Key:"
        return hashlib.sha256(domain_prefix + seed).digest()
    else:
        raise TypeError(f"Seed must be int or bytes, got {type(seed)}")


class CryptographicPRG:
    """
    Bộ tạo giả ngẫu nhiên AES-256-CTR dùng để mở rộng seed SecAgg+
    thành vector float32 có chiều chính xác bằng số tham số mô hình (44,400).

    Cách dùng:
        with CryptographicPRG(seed) as prg:
            mask = prg.generate_float_array(44400)  # Tạo vector mặt nạ
        # Sau khi thoát context, key bị xóa tự động
    """

    def __init__(self, key: Union[int, bytes], nonce: bytes = None):
        """
        Khởi tạo PRG với khóa 32 bytes hoặc seed nguyên.

        Args:
            key: Khóa 32 bytes hoặc seed nguyên trong Z_p.
            nonce: 16-byte nonce. Nếu None, dùng 16-byte zero block (deterministic).
        """
        # Chuyển seed thành khóa AES-256 32 bytes
        raw_key = seed_to_key_bytes(key)
        # Lưu vào bytearray để có thể xóa tường minh (zeroize) sau khi dùng
        self._key_buffer = bytearray(raw_key)

        if nonce is None:
            # Dùng nonce zero để đảm bảo kết quả xác định (deterministic)
            self._nonce = b"\x00" * PRG_NONCE_BYTES
        else:
            if len(nonce) != PRG_NONCE_BYTES:
                raise ValueError(f"Nonce must be {PRG_NONCE_BYTES} bytes, got {len(nonce)}")
            self._nonce = nonce

    def generate_bytes(self, num_bytes: int) -> bytes:
        """
        Tạo num_bytes byte keystream bằng cách mã hóa chuỗi null bằng AES-256-CTR.

        Trong chế độ CTR, AES mã hóa các counter block liên tiếp:
        Keystream = AES_key(counter_0) || AES_key(counter_1) || ...
        Kết quả là luồng byte giả ngẫu nhiên xác định theo key và nonce.
        """
        if num_bytes <= 0:
            raise ValueError(f"num_bytes must be positive, got {num_bytes}")

        cipher = Cipher(
            algorithms.AES(bytes(self._key_buffer)),
            modes.CTR(self._nonce),
            backend=default_backend(),
        )
        encryptor = cipher.encryptor()
        # Keystream được tạo bằng cách mã hóa chuỗi null bytes trong chế độ CTR
        zeros = b"\x00" * num_bytes
        keystream = encryptor.update(zeros) + encryptor.finalize()
        return keystream

    def generate_uint64_array(self, num_elements: int = TOTAL_MODEL_PARAMS) -> np.ndarray:
        """Mở rộng seed thành mặt nạ uint64 đều trên Z_{2^64} (8 byte little-endian mỗi phần tử)."""
        if num_elements <= 0:
            raise ValueError(f"num_elements must be positive, got {num_elements}")
        keystream = self.generate_bytes(num_elements * 8)
        return np.frombuffer(keystream, dtype="<u8").astype(np.uint64, copy=True)

    def generate_float_array(
        self,
        num_elements: int = TOTAL_MODEL_PARAMS,
        scale: float = 1.0,
    ) -> np.ndarray:
        """
        Mở rộng seed PRG thành mảng NumPy float32 1D với số phần tử chỉ định.

        Ánh xạ int32 → float32:
          v_k = int32_array[k] / 2^31 * scale
          → Khoảng giá trị: (-1.0, +1.0] (gần như đối xứng)
          → Triệt tiêu hoàn hảo: v_k + (-v_k) = 0.0

        Args:
            num_elements: Số phần tử float32 (mặc định: 44,400 = kích thước ToyCNN).
            scale: Hệ số nhân cho giá trị được tạo.

        Returns:
            np.ndarray hình dạng (num_elements,) với dtype np.float32.
        """
        # Mỗi float32 cần 4 bytes từ keystream
        num_bytes = num_elements * 4
        keystream = self.generate_bytes(num_bytes)

        # Phân tích keystream thành mảng int32 có dấu
        int32_array = np.frombuffer(keystream, dtype=np.int32).copy()

        # Chuẩn hóa từ khoảng int32 [-2^31, 2^31 - 1] về [-scale, +scale]
        # Dùng phép chia float 2^31 để biểu diễn float đối xứng
        normalized = (int32_array.astype(np.float32) / 2147483648.0) * np.float32(scale)

        return normalized

    def generate_float_tensor(
        self,
        num_elements: int = TOTAL_MODEL_PARAMS,
        scale: float = 1.0,
    ) -> Any:
        """
        Mở rộng seed PRG thành PyTorch float32 Tensor 1D.
        Nếu PyTorch chưa cài, trả về np.ndarray thay thế.
        """
        arr = self.generate_float_array(num_elements=num_elements, scale=scale)
        if HAS_TORCH:
            return torch.from_numpy(arr)  # Chia sẻ bộ nhớ với arr (zero-copy)
        return arr

    def close(self) -> None:
        """Xóa khóa nhạy cảm trong bộ nhớ (zeroize key buffer) sau khi dùng xong."""
        zeroize_bytes(self._key_buffer)

    def __enter__(self):
        # Hỗ trợ dùng với context manager (with ... as prg:)
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        # Tự động gọi close() khi thoát khỏi context để đảm bảo zeroization
        self.close()
