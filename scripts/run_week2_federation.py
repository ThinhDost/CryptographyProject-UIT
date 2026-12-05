"""
Script to execute Week 2 Baseline Federated Learning (Flower + PyTorch) on MedMNIST Non-IID.
Runs 10 training rounds across 3 hospitals, records Evidence Corpus D1 and D2,
and verifies convergence to >= 82% Clean Accuracy.
"""

import sys
from pathlib import Path

# Ensure project root is in sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.federation.baseline.orchestrator import FederatedOrchestrator


def main():
    print("=" * 80)
    print("TUẦN 02: TRIỂN KHAI BASELINE FEDERATED LEARNING PIPELINE (10 ROUNDS)")
    print("Mô hình: ToyCNN (44.400 tham số) | Dữ liệu: MedMNIST PneumoniaMNIST Non-IID (α=0.5)")
    print("Liên minh 3 Bệnh viện: Bạch Mai (41%), Chợ Rẫy (41%), TW Huế (18%)")
    print("=" * 80)

    orchestrator = FederatedOrchestrator(num_rounds=10, device="cpu")
    history = orchestrator.run_simulation()

    final_round = history[-1]
    final_acc = final_round["test_acc"]
    total_time = sum(h["duration_s"] for h in history)

    print("\n" + "=" * 80)
    print("KẾT QUẢ THỰC NGHIỆM TUẦN 02:")
    print(f"- Tổng thời gian 10 rounds: {total_time:.2f}s (Trung bình {total_time / 10:.2f}s / round)")
    print(f"- Độ chính xác cuối cùng (Test Clean Acc): {final_acc:.2f}% (Tiêu chí: >= 82.0%)")
    print(f"- Payload truyền tải mỗi client: 177.600 bytes (~173.44 KB)")
    print("- Bằng chứng khoa học đã lưu tại: evidence/d1_participants/ và evidence/d2_local_training/")
    print("=" * 80)

    if final_acc >= 82.0:
        print("[SUCCESS] Hoàn thành nghiệm thu mục tiêu Tuần 02 thành công!\n")
    else:
        print("[WARNING] Độ chính xác chưa đạt ngưỡng 82.0%, cần thêm vòng huấn luyện.\n")


if __name__ == "__main__":
    main()
