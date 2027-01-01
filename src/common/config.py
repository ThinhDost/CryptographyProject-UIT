"""
Common Configuration and System Constants (Contract-First Design)
Topic 23 - Narrow Topic 1: Secure Federated Learning with SecAgg+, Robustness & PQC ML-DSA-65
Department of Computer Networks and Communications - UIT, VNU-HCM
"""
from dataclasses import dataclass
from typing import Dict, Any

# ==============================================================================
# 1. MATHEMATICAL & CRYPTOGRAPHIC CONSTANTS (TV1 Lead)
# ==============================================================================
# Mersenne Prime M31 = 2^31 - 1 for Shamir Secret Sharing in Z_p
PRIME_MERSENNE_31 = 2**31 - 1

# SecAgg+ seeds use the full 256-bit output of SHA-256.  The original M31
# field remains available for the course's reference Shamir tests; seed shares
# use this larger field so they are never reduced to 31 bits.
SEED_SECURITY_BITS = 256
SEED_BYTES = SEED_SECURITY_BITS // 8
SEED_FIELD_PRIME = 2**521 - 1

# SecAgg+ Threshold Scheme Configuration (t=2, n=3)
THRESHOLD_T = 2
NUM_CLIENTS_N = 3

# Key Derivation & PRG parameters
PRG_KEY_BYTES = 32  # AES-256 key size
PRG_NONCE_BYTES = 16

# SecAgg+ modular masking over Z_{2^64} (Bonawitz et al., CCS 2017): updates are
# fixed-point encoded, then masked with uniform uint64 values that wrap around.
SECAGG_MODULUS_BITS = 64
# 2^44 keeps rounding (2^-45) far below float32 resolution, so SecAgg+ reproduces plain
# averaging; the signed range is still +/- 524,288 per parameter. 2^28 measurably moved S2/S3.
SECAGG_QUANTIZATION_SCALE = 2**44

# ==============================================================================
# 2. MACHINE LEARNING & DATASET CONSTANTS (TV2 Lead)
# ==============================================================================
# Toy CNN Architecture Parameter Constraints
# Input: 1x28x28 grayscale -> Conv1 -> Conv2 -> FC1 -> FC2 (Output: 2 classes)
TOTAL_MODEL_PARAMS = 44400
PARAM_VECTOR_BYTES = TOTAL_MODEL_PARAMS * 4  # 177,600 bytes (~173.44 KB float32)

# MedMNIST PneumoniaMNIST specifications
DATASET_NAME = "pneumoniamnist"
NUM_CLASSES = 2
IMAGE_CHANNELS = 1
IMAGE_SIZE = (28, 28)

# Non-IID Dirichlet distribution parameter
DIRICHLET_ALPHA = 0.5

# Local Training Hyperparameters
LOCAL_EPOCHS = 3
BATCH_SIZE = 32
LEARNING_RATE = 0.01
MOMENTUM = 0.9

# Hospital Consortium Participants (3 Silos)
# Sample quotas cover ONLY the official MedMNIST train split (4,708 images):
# round(0.41 * 4708) = 1930 for Bach Mai and Cho Ray, TW Hue gets the remainder 848.
# The val split (524) is held out for the F12 gate and the test split (624) for evaluation
# (team decision D-11, 07/12/2026; previously 2400/2400/1056 over train+val+test = data leakage).
HOSPITAL_CLIENTS: Dict[str, Dict[str, Any]] = {
    "client_1": {
        "id": "hospital_bach_mai",
        "name": "Bệnh viện Bạch Mai (Hà Nội)",
        "samples": 1930,
        "ratio": 0.410,
        "status": "HONEST",
    },
    "client_2": {
        "id": "hospital_cho_ray",
        "name": "Bệnh viện Chợ Rẫy (TP.HCM)",
        "samples": 1930,
        "ratio": 0.410,
        "status": "HONEST",
    },
    "client_3": {
        "id": "hospital_hue",
        "name": "Bệnh viện Trung ương Huế (Huế)",
        "samples": 848,
        "ratio": 0.180,
        "status": "BYZANTINE_OR_DROPOUT",  # Adversarial / Dropout target
    },
}

# Total training images across the consortium (= MedMNIST train split, 4,708)
TOTAL_SAMPLES_NATIONAL = sum(c["samples"] for c in HOSPITAL_CLIENTS.values())

# ==============================================================================
# 3. ROBUSTNESS & ATTACK THRESHOLDS (TV2 & TV3)
# ==============================================================================
# Local L2 Norm Clipping Bound (Flow F5)
L2_NORM_CLIPPING_BOUND = 1.50

# Server Aggregate Norm Upper Bound = |U| * C = 3 * 1.50 = 4.50 (Flow F10)
SERVER_AGGREGATE_NORM_MAX = NUM_CLIENTS_N * L2_NORM_CLIPPING_BOUND

# Backdoor Attack Parameters
BACKDOOR_TRIGGER_SIZE = (3, 3)
BACKDOOR_TARGET_LABEL = 0  # Misclassify Pneumonia as Normal
CONSTRAIN_AND_SCALE_GAMMA = 10.0

# Held-out Validation Gate Rules (Flow F12)
MAX_ALLOWED_ASR = 0.05       # Reject model if Backdoor Attack Success Rate > 5%
MAX_ALLOWED_ACC_DROP = 0.01  # Reject model if Clean Accuracy drops by more than 1%

# DLG Gradient Inversion Recovery Quality Target
DLG_INVERSION_ITERATIONS = 150
DLG_TARGET_SSIM = 0.85

# ==============================================================================
# 4. POST-QUANTUM CONTROL PLANE SPECIFICATIONS (TV3 Lead)
# ==============================================================================
# NIST FIPS 204 ML-DSA-65 (Dilithium3)
PQC_ALGORITHM_NAME = "ML-DSA-65"
PQC_SECURITY_LEVEL = "NIST_LEVEL_3"
ML_DSA_65_PUBLIC_KEY_BYTES = 1952
ML_DSA_65_SECRET_KEY_BYTES = 4032
ML_DSA_65_SIGNATURE_BYTES = 3309

# Monotonic Anti-Rollback Version Tracker (NIST SP 800-193)
INITIAL_SYSTEM_VERSION = 1
