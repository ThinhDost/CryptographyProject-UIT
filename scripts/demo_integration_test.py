"""Demo ghép nối: Clip L2 (F5) -> SecAgg+ mask (F6) -> Cộng gộp + Unmask (F8-F9).

Chạy từ thư mục gốc của project:
    python -m scripts.demo_integration_test
hoặc:
    python scripts/demo_integration_test.py
"""
import sys
from pathlib import Path

# Thêm thư mục gốc vào sys.path để import được package `src`
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np

from src.crypto.pairwise_masking import SecAggMasker, dequantize_from_uint64
from src.crypto.prg import CryptographicPRG

TOTAL_MODEL_PARAMS = 44400      # Vector 44.400 tham số
L2_NORM_CLIPPING_BOUND = 1.50   # F5: C = 1.5
CLIENT_NAMES = {1: "Bạch Mai", 2: "Chợ Rẫy", 3: "TW Huế"}
TOLERANCE = 1e-6                # sai số chỉ còn do làm tròn dấu phẩy tĩnh


def clip_l2_norm(delta: np.ndarray, clipping_bound: float = L2_NORM_CLIPPING_BOUND) -> np.ndarray:
    """F5: co tỷ lệ Δ_i nếu ‖Δ_i‖₂ > C."""
    norm = np.linalg.norm(delta)
    if norm > clipping_bound:
        return (delta * (clipping_bound / norm)).astype(np.float32)
    return delta


def self_mask_from_seed(self_seed: int) -> np.ndarray:
    """PRG(b_i) — mask mà server phải trừ ra sau khi khôi phục b_i."""
    with CryptographicPRG(self_seed) as prg:
        return prg.generate_uint64_array(TOTAL_MODEL_PARAMS)


def run_integration_demo():
    print("=" * 75)
    print("MINH HỌA GHÉP NỐI: CLIP L2 (F5) -> SECAGG+ MASK (F6) -> UNMASK (F8-F9)")
    print("=" * 75)

    clients = [1, 2, 3]  # ID hợp lệ: 1..NUM_CLIENTS_N (=3)

    # BƯỚC 1: Δ thô (giả lập đầu ra huấn luyện của TV2)
    np.random.seed(42)
    raw_deltas = {
        1: np.random.randn(TOTAL_MODEL_PARAMS).astype(np.float32) * 0.01,   # norm ~2.1 (sẽ bị clip)
        2: np.random.randn(TOTAL_MODEL_PARAMS).astype(np.float32) * 0.005,  # norm ~1.05
        3: np.random.randn(TOTAL_MODEL_PARAMS).astype(np.float32) * 0.007,  # norm ~1.47
    }
    print("\n[BƯỚC 1] Chuẩn L2 thô của 3 client:")
    for cid, d in raw_deltas.items():
        print(f"  - Client {cid} ({CLIENT_NAMES[cid]}): L2 = {np.linalg.norm(d):.4f}")

    # BƯỚC 2: Clip L2 (F5)
    clipped_deltas = {cid: clip_l2_norm(d) for cid, d in raw_deltas.items()}
    print(f"\n[BƯỚC 2] Chuẩn L2 sau clip với C = {L2_NORM_CLIPPING_BOUND}:")
    for cid, d in clipped_deltas.items():
        print(f"  - Client {cid}: L2 = {np.linalg.norm(d):.4f}")

    reference_sum = sum(d.astype(np.float64) for d in clipped_deltas.values())

    # BƯỚC 3: SecAgg+ double-masking (F6)
    print("\n[BƯỚC 3] Bọc 2 lớp mặt nạ SecAgg+ bằng src.crypto.pairwise_masking:")
    # Keypair X25519 được sinh sẵn trong __init__, public key nằm ở .pk_bytes
    maskers = {cid: SecAggMasker(client_idx=cid) for cid in clients}
    pubkeys = {cid: maskers[cid].pk_bytes for cid in clients}

    for cid in clients:
        peer_keys = {peer: pubkeys[peer] for peer in clients if peer != cid}
        maskers[cid].establish_pairwise_seeds(peer_keys)

    # Kiểm tra tính đối xứng của pairwise seed (ECDH)
    for i in clients:
        for j in clients:
            if i < j:
                assert maskers[i].pairwise_seeds[j] == maskers[j].pairwise_seeds[i], \
                    f"Pairwise seed s_{i}{j} không đối xứng"
    print("  -> Pairwise seeds đối xứng giữa mọi cặp (ECDH OK)")

    active_cohort = list(clients)
    masked_vectors = {
        cid: maskers[cid].compute_masked_vector(clipped_deltas[cid], active_cohort)
        for cid in clients
    }
    print(f"  -> dtype y_i: {masked_vectors[1].dtype}, shape: {masked_vectors[1].shape}")

    # BƯỚC 4: Server cộng gộp Y = Σ y_i (mask cặp tự triệt tiêu)
    print("\n[BƯỚC 4] Server cộng Y = Σ y_i (mod 2^64)")
    Y_aggregated = sum(masked_vectors.values(), np.zeros(TOTAL_MODEL_PARAMS, dtype=np.uint64))

    # Kiểm tra: Y - Σ PRG(b_i) phải bằng tổng tham chiếu
    # BƯỚC 5: Gỡ self-mask. Server thật khôi phục b_i từ Shamir shares;
    # demo dùng thẳng self_seed để kiểm tra phần toán của F8-F9.
    print("[BƯỚC 5] Server trừ Σ PRG(b_i)")
    unmasked_sum = Y_aggregated.copy()
    for cid in clients:
        unmasked_sum -= self_mask_from_seed(maskers[cid].self_seed)

    # BƯỚC 6: Đối chiếu
    print("\n" + "-" * 75)
    err = np.abs(dequantize_from_uint64(unmasked_sum) - reference_sum)
    print(f"  - Sai số lớn nhất  : {err.max():.8e}")
    print(f"  - Sai số trung bình: {err.mean():.8e}")

    # Đối chứng: nếu KHÔNG trừ self-mask thì tổng phải lệch rõ rệt
    err_no_unmask = np.abs(dequantize_from_uint64(Y_aggregated) - reference_sum).max()
    print(f"  - Sai số nếu chưa gỡ self-mask: {err_no_unmask:.4f} (phải lớn)")

    if err.max() < TOLERANCE:
        print("\n [PASSED] Mask cặp triệt tiêu, tổng khôi phục khớp tổng tham chiếu.")
    else:
        print("\n [FAILED] Tổng không khớp. Kiểm tra lại dấu mask theo thứ tự i<j.")
    print("-" * 75)

    for m in maskers.values():
        m.zeroize()


if __name__ == "__main__":
    run_integration_demo()