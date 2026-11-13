"""
Week 4 Execution Script for Member 2 (ML Pipeline & Adversarial Attacks).
Evaluates Gradient Inversion susceptibility across different batch sizes (B=1 vs B=2)
on MedMNIST PneumoniaMNIST.
"""

import sys
import time
from pathlib import Path

# Force UTF-8 on Windows terminal
if sys.stdout.encoding.lower() != 'utf-8':
    try:
        sys.stdout.reconfigure(encoding='utf-8')
    except Exception:
        pass

# Ensure project root is in sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.attacks.dlg_batch_eval import DLGBatchEvaluator


def main():
    print("=" * 80)
    print("TUẦN 04 (THÀNH VIÊN 2 - ML PIPELINE & ADVERSARIAL ATTACKS):")
    print("THỰC NGHIỆM ĐÁNH GIÁ TẤN CÔNG DLG THEO KÍCH THƯỚC BATCH (B=1 VS B=2)")
    print("Dữ liệu: MedMNIST PneumoniaMNIST | Mô hình: ToyCNN (44.400 tham số)")
    print("=" * 80 + "\n")

    start = time.perf_counter()
    evaluator = DLGBatchEvaluator(device="cpu")
    report = evaluator.evaluate_cohort_risk()

    print("\n" + "=" * 80)
    print("KẾT QUẢ THỰC NGHIỆM ĐỐI KHÁNG BATCH DLG:")
    for f in report["findings"]:
        print(f"  - Batch B={f['batch_size']}: SSIM = {f['ssim']:.4f} | PSNR = {f['psnr_db']:.2f} dB | Mức rủi ro: {f['risk']} | Thời gian: {f['duration_s']:.2f}s")

    total_time = time.perf_counter() - start
    print(f"\nTổng thời gian thực thi: {total_time:.2f}s")
    print(f"Kết quả JSON lưu tại: evidence/d6_privacy_attacks/round_004_batch_dlg_eval.json")
    print(f"Quan sát: {report['observation']}")
    print("=" * 80)


if __name__ == "__main__":
    main()
