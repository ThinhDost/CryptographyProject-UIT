"""F0: sinh một cặp khóa ML-DSA-65 dùng chung qua nhiều vòng của cùng máy chủ.

Hỗ trợ chế độ lưu trữ an toàn (``--encrypt``): bọc khóa ký bằng Envelope Encryption
AES-256-GCM + Scrypt KDF thành ``signing.key.enc`` để không tồn tại khóa gốc dạng
plaintext trên ổ đĩa.
"""
from __future__ import annotations

import argparse
import getpass
import os
from pathlib import Path
from typing import Optional

from src.pqc.keystore import encrypt_secret, read_kek_secret, zeroize_buffer
from src.pqc.mldsa_signer import MLDSASigner


def create_identity(
    directory: Path,
    *,
    encrypt: bool = False,
    kek_secret: bytes | bytearray | None = None,
    pub_dir: Optional[Path] = None,
) -> Path:
    """Create a server ML-DSA-65 identity directory (plaintext legacy or AES-256-GCM encrypted)."""
    # Thư mục mới giúp tránh ghi đè khóa tin cậy đã cấp cho bệnh viện.
    directory.mkdir(mode=0o700, parents=True, exist_ok=False)
    signer = MLDSASigner()
    public, generated, _ = signer.generate_keypair()
    secret = bytearray(generated)
    del generated
    try:
        if encrypt:
            if kek_secret is None:
                raise ValueError("kek_secret is required when encrypt=True.")
            key_path = directory / "signing.key.enc"
            payload = encrypt_secret(secret, kek_secret)
        else:
            key_path = directory / "signing.key"
            payload = bytes(secret)

        fd = os.open(key_path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(fd, "wb") as key_file:
            key_file.write(payload)

        target_pub_dir = pub_dir if pub_dir is not None else directory
        target_pub_dir.mkdir(parents=True, exist_ok=True)
        (target_pub_dir / "trusted.pub").write_bytes(public)
        return key_path
    finally:
        signer.zeroize(secret)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--encrypt", action="store_true", help="Encrypt signing key at rest (signing.key.enc)")
    parser.add_argument("--kek-secret", type=Path, default=None, help="Path to out-of-band KEK secret file")
    parser.add_argument("--pub-dir", type=Path, default=None, help="Optional separate directory for trusted.pub")
    args = parser.parse_args()

    secret_buf: Optional[bytearray] = None
    try:
        if args.encrypt:
            if args.kek_secret is not None:
                secret_buf = read_kek_secret(args.kek_secret)
            else:
                entered = getpass.getpass("Enter KEK passphrase (min 8 chars): ").encode("utf-8")
                secret_buf = bytearray(entered)
        created = create_identity(
            args.directory,
            encrypt=args.encrypt,
            kek_secret=secret_buf,
            pub_dir=args.pub_dir,
        )
        print(f"Created ML-DSA-65 identity: {created}")
    finally:
        if secret_buf is not None:
            zeroize_buffer(secret_buf)
