"""
Unit Tests for Post-Quantum Digital Signature Module (NIST FIPS 204: ML-DSA-65)
Pillar 3: PQC Control Plane
Responsible: TV3 (Infra, Robustness & Post-Quantum Cryptography Engineer)
"""
import unittest
from src.pqc.mldsa_signer import MLDSASigner
from src.common.config import (
    ML_DSA_65_PUBLIC_KEY_BYTES,
    ML_DSA_65_SECRET_KEY_BYTES,
    ML_DSA_65_SIGNATURE_BYTES,
    PQC_ALGORITHM_NAME,
)

class TestMLDSASigner(unittest.TestCase):
    def setUp(self):
        self.signer = MLDSASigner()

    def test_key_sizes(self):
        pk, sk, latency_ms = self.signer.generate_keypair()
        self.assertEqual(len(pk), ML_DSA_65_PUBLIC_KEY_BYTES)
        self.assertEqual(len(sk), ML_DSA_65_SECRET_KEY_BYTES)
        self.assertGreater(latency_ms, 0.0)

    def test_signature_validity(self):
        pk, sk, _ = self.signer.generate_keypair()
        message = b"Round_01_Model_Weight_Hash_SHA256_e3b0c44298fc1c149afbf4c8996fb924"
        signature, sign_ms = self.signer.sign(message, sk)
        
        self.assertEqual(len(signature), ML_DSA_65_SIGNATURE_BYTES)
        self.assertGreater(sign_ms, 0.0)

        is_valid, verify_ms = self.signer.verify(message, signature, pk)
        self.assertTrue(is_valid)
        self.assertGreater(verify_ms, 0.0)

    def test_signature_tamper_detection(self):
        pk, sk, _ = self.signer.generate_keypair()
        original_msg = b"Clipping_Threshold_C_1.50_Round_02"
        signature, _ = self.signer.sign(original_msg, sk)

        # 1. Tamper message: Change 1 byte (simulate attacker altering clipping bound)
        tampered_msg = b"Clipping_Threshold_C_9.99_Round_02"
        is_valid, _ = self.signer.verify(tampered_msg, signature, pk)
        self.assertFalse(is_valid, "Tampered message must fail verification!")

        # 2. Tamper signature: Flip the first byte of signature
        tampered_sig = bytearray(signature)
        tampered_sig[0] ^= 0xFF
        is_valid, _ = self.signer.verify(original_msg, bytes(tampered_sig), pk)
        self.assertFalse(is_valid, "Tampered signature must fail verification!")

        # 3. Wrong public key: Verify with a different keypair
        pk_other, _, _ = self.signer.generate_keypair()
        is_valid, _ = self.signer.verify(original_msg, signature, pk_other)
        self.assertFalse(is_valid, "Signature verified with wrong public key must fail!")

    def test_zeroization(self):
        secret_data = bytearray(b"ExtremelySensitivePrivateKeyBytesToZeroize123456")
        original_len = len(secret_data)
        MLDSASigner.zeroize(secret_data)
        
        self.assertEqual(len(secret_data), original_len)
        self.assertEqual(bytes(secret_data), bytes(original_len), "Buffer must be all zeroes after zeroization!")

    def test_latency_performance_cpu(self):
        # Measure latency on CPU
        pk, sk, keygen_ms = self.signer.generate_keypair()
        msg = b"Manifest_Payload_Verification_Benchmark"
        sig, sign_ms = self.signer.sign(msg, sk)
        is_valid, verify_ms = self.signer.verify(msg, sig, pk)

        self.assertTrue(is_valid)
        # Verify that pure Python execution on CPU completes within reasonable bounds
        # Rejection sampling in pure Python signing typically takes 50-300ms on CPU
        self.assertLess(keygen_ms, 150.0, f"Keygen latency too high: {keygen_ms}ms")
        self.assertLess(sign_ms, 500.0, f"Sign latency too high: {sign_ms}ms")
        self.assertLess(verify_ms, 100.0, f"Verify latency too high: {verify_ms}ms")
        print(f"\n[PQC Benchmark CPU] KeyGen: {keygen_ms:.2f}ms | Sign: {sign_ms:.2f}ms | Verify: {verify_ms:.2f}ms")

if __name__ == "__main__":
    unittest.main()
