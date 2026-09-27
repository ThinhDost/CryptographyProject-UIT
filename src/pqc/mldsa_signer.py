"""
Post-Quantum Digital Signature Module (NIST FIPS 204: ML-DSA-65 / Dilithium3)
Pillar 3: Post-Quantum Cryptography Control Plane

Responsible: TV3 (Infra, Robustness & Post-Quantum Cryptography Engineer)
Reference: NIST FIPS 204 (August 13, 2024), Module-Lattice-Based Digital Signature Standard
Security Level: NIST Category 3 (equivalent to AES-192 / SHA-384)
"""
import time
import secrets
from typing import Tuple, Optional
from dilithium_py.ml_dsa import ML_DSA_65
from src.common.config import (
    PQC_ALGORITHM_NAME,
    PQC_SECURITY_LEVEL,
    ML_DSA_65_PUBLIC_KEY_BYTES,
    ML_DSA_65_SECRET_KEY_BYTES,
    ML_DSA_65_SIGNATURE_BYTES,
)
import json

class MLDSASigner:
    """
    Standard-compliant wrapper for ML-DSA-65 (Module-Lattice Digital Signature Algorithm).
    
    Mathematical Foundation:
    - Hardness based on Module Learning With Errors (M-LWE) and Module Short Integer Solution (M-SIS).
    - Ring: R_q = Z_q[X] / (X^256 + 1) with modulus q = 8380417.
    - Lattice dimensions: (k = 6, l = 5) for ML-DSA-65.
    
    Key and Signature Sizes (NIST FIPS 204):
    - Public Key (pk): 1,952 bytes (contains rho and t1)
    - Secret Key (sk): 4,032 bytes (contains rho, K, tr, s1, s2, t0)
    - Signature (sig): 3,309 bytes (contains c_tilde, z, h)
    """

    def __init__(self) -> None:
        self.algorithm_name: str = PQC_ALGORITHM_NAME
        self.security_level: str = PQC_SECURITY_LEVEL
        self.pk_size_bytes: int = ML_DSA_65_PUBLIC_KEY_BYTES
        self.sk_size_bytes: int = ML_DSA_65_SECRET_KEY_BYTES
        self.sig_size_bytes: int = ML_DSA_65_SIGNATURE_BYTES

    def generate_keypair(self) -> Tuple[bytes, bytes, float]:
        """
        Generate a new ML-DSA-65 public/secret keypair.
        
        Returns:
            Tuple[bytes, bytes, float]: (public_key, secret_key, latency_ms)
        """
        start_time = time.perf_counter()
        public_key, secret_key = ML_DSA_65.keygen()
        latency_ms = (time.perf_counter() - start_time) * 1000.0

        if len(public_key) != self.pk_size_bytes:
            raise ValueError(f"Invalid Public Key size: {len(public_key)} != {self.pk_size_bytes}")
        if len(secret_key) != self.sk_size_bytes:
            raise ValueError(f"Invalid Secret Key size: {len(secret_key)} != {self.sk_size_bytes}")

        return public_key, secret_key, latency_ms

    def sign(
        self,
        message: bytes,
        secret_key: bytes,
        context: bytes = b"",
    ) -> Tuple[bytes, float]:
        """
        Sign an arbitrary binary message with ML-DSA-65.
        
        Args:
            message: Binary payload to sign (e.g. SHA-256 hash or canonical JSON bytes).
            secret_key: The 4,032-byte ML-DSA-65 secret key.
            context: Optional context string (up to 255 bytes) according to FIPS 204.
            
        Returns:
            Tuple[bytes, float]: (signature_bytes, latency_ms)
        """
        if len(secret_key) != self.sk_size_bytes:
            raise ValueError(f"Secret key must be {self.sk_size_bytes} bytes, got {len(secret_key)}")

        start_time = time.perf_counter()
        signature = ML_DSA_65.sign(secret_key, message, ctx=context)
        latency_ms = (time.perf_counter() - start_time) * 1000.0

        if len(signature) != self.sig_size_bytes:
            raise ValueError(f"Invalid signature size: {len(signature)} != {self.sig_size_bytes}")

        return signature, latency_ms

    def verify(
        self,
        message: bytes,
        signature: bytes,
        public_key: bytes,
        context: bytes = b"",
    ) -> Tuple[bool, float]:
        """
        Verify an ML-DSA-65 signature against the message and public key.
        
        Args:
            message: Original binary payload.
            signature: The 3,309-byte signature.
            public_key: The 1,952-byte ML-DSA-65 public key.
            context: Optional context string used during signing.
            
        Returns:
            Tuple[bool, float]: (is_valid, latency_ms)
        """
        if len(public_key) != self.pk_size_bytes:
            return False, 0.0
        if len(signature) != self.sig_size_bytes:
            return False, 0.0

        start_time = time.perf_counter()
        try:
            is_valid = ML_DSA_65.verify(public_key, message, signature, ctx=context)
        except Exception:
            is_valid = False
        latency_ms = (time.perf_counter() - start_time) * 1000.0

        return bool(is_valid), latency_ms

    @staticmethod
    def zeroize(buffer: bytearray) -> None:
        """
        Securely zeroize sensitive key material in memory.
        Overwrites buffer with cryptographically secure pseudo-random bytes, then zeroes.
        
        Args:
            buffer: Mutable bytearray containing sensitive key data.
        """
        length = len(buffer)
        random_bytes = secrets.token_bytes(length)
        for i in range(length):
            buffer[i] = random_bytes[i]
        for i in range(length):
            buffer[i] = 0
    def sign_json(self, json_payload: dict, secret_key: bytes) -> Tuple[bytes, float]:
        canonical_bytes = json.dumps(json_payload, separators=(',', ':'), sort_keys=True).encode('utf-8')
        return self.sign(canonical_bytes, secret_key)
    def verify_json(self, json_payload: dict, signature: bytes, public_key: bytes) -> Tuple[bool, float]:
        canonical_bytes = json.dumps(json_payload, separators=(',', ':'), sort_keys=True).encode('utf-8')
        return self.verify(canonical_bytes, signature, public_key)
