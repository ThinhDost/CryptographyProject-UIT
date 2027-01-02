"""
Encrypted KeyStore & At-Rest Envelope Encryption (AES-256-GCM + Scrypt KDF)
Responsible: TV3 (Infra, Robustness & Post-Quantum Cryptography Engineer)

Protects sensitive private key material at rest (e.g. ML-DSA-65 ``signing.key``)
using Envelope Encryption so that stealing a disk volume, snapshot, or backup
cannot expose the signing key without the Out-of-Band KEK (Docker Secret
kept apart from the key file, or operator passphrase).

Binary Envelope Format (``SFL-KEYSTORE-V1``):
    MAGIC (8 B) || SALT (16 B) || NONCE (12 B) || AES-256-GCM(plaintext, AAD)

Where:
    KEK = Scrypt(secret_source, salt, N=2^15, r=8, p=1, length=32)
    Auth Tag (16 B) is appended by AESGCM and verified before any plaintext is returned.
"""
from __future__ import annotations

import os
import secrets
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator, Optional

from cryptography.exceptions import InvalidTag
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from cryptography.hazmat.primitives.kdf.scrypt import Scrypt

KEYSTORE_MAGIC: bytes = b"SFLKS01\x00"
KEYSTORE_AAD: bytes = b"SFL-KEYSTORE-V1"
BLOB_MAGIC: bytes = b"SFLAE01\x00"
SALT_BYTES: int = 16
NONCE_BYTES: int = 12
KEK_BYTES: int = 32
GCM_TAG_BYTES: int = 16

# Memory-hard Scrypt parameters (32 MiB RAM, ~40 ms on laptop CPU; resists GPU brute-force).
SCRYPT_N: int = 2**15
SCRYPT_R: int = 8
SCRYPT_P: int = 1

DEFAULT_DOCKER_SECRET_PATH: Path = Path("/run/secrets/fl_kek")


def zeroize_buffer(buffer: bytearray) -> None:
    """Overwrite a mutable bytearray with CSPRNG bytes followed by zeros."""
    length = len(buffer)
    if length == 0:
        return
    noise = secrets.token_bytes(length)
    for i in range(length):
        buffer[i] = noise[i]
    for i in range(length):
        buffer[i] = 0


def derive_kek(secret_source: bytes | bytearray, salt: bytes) -> bytearray:
    """Derive a 256-bit Key Encryption Key (KEK) using memory-hard Scrypt KDF."""
    if not secret_source or len(secret_source) < 8:
        raise ValueError("KEK secret source must be at least 8 bytes.")
    if len(salt) != SALT_BYTES:
        raise ValueError(f"Scrypt salt must be {SALT_BYTES} bytes, got {len(salt)}.")
    kdf = Scrypt(salt=salt, length=KEK_BYTES, n=SCRYPT_N, r=SCRYPT_R, p=SCRYPT_P)
    derived = kdf.derive(bytes(secret_source))
    return bytearray(derived)


def encrypt_secret(
    plaintext: bytes | bytearray,
    secret_source: bytes | bytearray,
    *,
    aad: bytes = KEYSTORE_AAD,
) -> bytes:
    """Encrypt sensitive key bytes at rest using Scrypt-derived KEK + AES-256-GCM."""
    if not plaintext:
        raise ValueError("Plaintext secret cannot be empty.")
    salt = os.urandom(SALT_BYTES)
    nonce = os.urandom(NONCE_BYTES)
    kek = derive_kek(secret_source, salt)
    try:
        ciphertext = AESGCM(bytes(kek)).encrypt(nonce, bytes(plaintext), aad)
    finally:
        zeroize_buffer(kek)
    return KEYSTORE_MAGIC + salt + nonce + ciphertext


def decrypt_secret(
    blob: bytes,
    secret_source: bytes | bytearray,
    *,
    aad: bytes = KEYSTORE_AAD,
) -> bytearray:
    """Verify AES-256-GCM tag and decrypt key material into a zeroizable bytearray."""
    min_len = len(KEYSTORE_MAGIC) + SALT_BYTES + NONCE_BYTES + GCM_TAG_BYTES + 1
    if len(blob) < min_len or blob[: len(KEYSTORE_MAGIC)] != KEYSTORE_MAGIC:
        raise ValueError("Invalid encrypted keystore envelope header or length.")
    offset = len(KEYSTORE_MAGIC)
    salt = blob[offset : offset + SALT_BYTES]
    offset += SALT_BYTES
    nonce = blob[offset : offset + NONCE_BYTES]
    offset += NONCE_BYTES
    ciphertext = blob[offset:]

    kek = derive_kek(secret_source, salt)
    try:
        raw = AESGCM(bytes(kek)).decrypt(nonce, ciphertext, aad)
        return bytearray(raw)
    finally:
        zeroize_buffer(kek)


def encrypt_blob_with_key(
    plaintext: bytes,
    key: bytes | bytearray,
    *,
    aad: bytes,
) -> bytes:
    """Encrypt an arbitrary data blob (e.g. SQLite model BLOB) with a 256-bit AES-GCM key."""
    if len(key) != KEK_BYTES:
        raise ValueError(f"Storage key must be {KEK_BYTES} bytes, got {len(key)}.")
    nonce = os.urandom(NONCE_BYTES)
    ciphertext = AESGCM(bytes(key)).encrypt(nonce, plaintext, aad)
    return BLOB_MAGIC + nonce + ciphertext


def decrypt_blob_with_key(
    blob: bytes,
    key: bytes | bytearray,
    *,
    aad: bytes,
) -> bytes:
    """Verify and decrypt an AES-256-GCM data blob created by ``encrypt_blob_with_key``."""
    if len(key) != KEK_BYTES:
        raise ValueError(f"Storage key must be {KEK_BYTES} bytes, got {len(key)}.")
    min_len = len(BLOB_MAGIC) + NONCE_BYTES + GCM_TAG_BYTES
    if len(blob) < min_len or blob[: len(BLOB_MAGIC)] != BLOB_MAGIC:
        raise ValueError("Invalid encrypted storage blob header or length.")
    offset = len(BLOB_MAGIC)
    nonce = blob[offset : offset + NONCE_BYTES]
    ciphertext = blob[offset + NONCE_BYTES :]
    return AESGCM(bytes(key)).decrypt(nonce, ciphertext, aad)


def is_encrypted_key_file(path: Path) -> bool:
    """Return True if ``path`` uses the encrypted keystore format (.enc or magic header)."""
    if path.suffix.lower() == ".enc":
        return True
    if path.exists():
        with path.open("rb") as handle:
            return handle.read(len(KEYSTORE_MAGIC)) == KEYSTORE_MAGIC
    return False


def read_kek_secret(
    secret_path: Optional[Path] = None,
    *,
    env_var: str = "FL_KEK_FILE",
) -> bytearray:
    """
    Read the Out-of-Band KEK passphrase/secret from an isolated path (such as a
    Docker Secret at ``/run/secrets/fl_kek``; RAM-backed only under Swarm).
    Fails closed if the secret path does not exist or is empty.
    """
    resolved: Optional[Path] = secret_path
    if resolved is None:
        env_val = os.environ.get(env_var)
        if env_val:
            resolved = Path(env_val)
        elif DEFAULT_DOCKER_SECRET_PATH.exists():
            resolved = DEFAULT_DOCKER_SECRET_PATH

    if resolved is None or not resolved.exists():
        raise FileNotFoundError(
            f"KEK secret file not found (pass --kek-secret, set {env_var}, "
            f"or mount Docker Secret at {DEFAULT_DOCKER_SECRET_PATH})."
        )

    raw = bytearray(resolved.read_bytes())
    try:
        stripped = bytes(raw).strip(b"\r\n")
        if len(stripped) < 8:
            raise ValueError("KEK secret file must contain at least 8 bytes.")
        return bytearray(stripped)
    finally:
        zeroize_buffer(raw)


@contextmanager
def unlock_signing_key(
    key_path: Path,
    secret_path: Optional[Path] = None,
    *,
    env_var: str = "FL_KEK_FILE",
    allow_plaintext: bool = False,
) -> Iterator[bytearray]:
    """
    Context manager that unlocks an encrypted ``signing.key.enc`` into RAM as a
    mutable ``bytearray`` and unconditionally zeroizes both the signing key
    buffer and KEK secret buffer upon exit. Refuses unencrypted keys unless
    ``allow_plaintext=True`` is passed explicitly.
    """
    raw_blob = key_path.read_bytes()
    secret_buf: Optional[bytearray] = None
    sk_buf: Optional[bytearray] = None
    try:
        if raw_blob[: len(KEYSTORE_MAGIC)] == KEYSTORE_MAGIC or key_path.suffix.lower() == ".enc":
            secret_buf = read_kek_secret(secret_path, env_var=env_var)
            sk_buf = decrypt_secret(raw_blob, secret_buf)
        elif allow_plaintext:
            sk_buf = bytearray(raw_blob)
        else:
            raise ValueError(
                f"Refusing to load unencrypted signing key '{key_path.name}' without allow_plaintext=True."
            )
        yield sk_buf
    finally:
        if sk_buf is not None:
            zeroize_buffer(sk_buf)
        if secret_buf is not None:
            zeroize_buffer(secret_buf)


__all__ = [
    "BLOB_MAGIC",
    "DEFAULT_DOCKER_SECRET_PATH",
    "InvalidTag",
    "KEYSTORE_AAD",
    "KEYSTORE_MAGIC",
    "decrypt_blob_with_key",
    "decrypt_secret",
    "derive_kek",
    "encrypt_blob_with_key",
    "encrypt_secret",
    "is_encrypted_key_file",
    "read_kek_secret",
    "unlock_signing_key",
    "zeroize_buffer",
]
