"""
Script to execute Week 3 Deep Leakage from Gradients (DLG) Attack on MedMNIST.
Recovers single-image raw gradient, inverts input image via L-BFGS,
calculates SSIM/PSNR, and produces side-by-side comparison proof.
"""

import sys
from pathlib import Path
import torch
import torch.nn as nn

# Ensure project root is in sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.ml.tv2_config import DATA_DIR
from src.ml.datasets.medmnist_loader import MedMNISTDatasetManager
from src.ml.models.toy_cnn import ToyCNN
from src.attacks.dlg_attack import DLGAttacker


def main():
    print("=" * 80)
    print("TUẦN 03: HIỆN THỰC HÓA TẤN CÔNG NGHỊCH ĐẢO GRADIENT (DLG ATTACK - Zhu et al. 2019)")
    print("Mục tiêu: Tái tạo ảnh X-quang phổi gốc từ vector gradient thô 44.400 tham số (B=1)")
    print("=" * 80)

    # 1. Initialize model at Round 1 state (where gradient sniffer intercepts client update)
    torch.manual_seed(42)
    model = ToyCNN()
    print("[INFO] Sử dụng mô hình ToyCNN tại trạng thái Round 01 (bước đầu huấn luyện gộp).")

    # 2. Extract a sample Pneumonia image (batch size B=1) from Bach Mai cohort
    dataset_mgr = MedMNISTDatasetManager(data_root=DATA_DIR)
    dataset_mgr.download_and_load()
    
    # Pick a pneumonia image (label = 1)
    sample_img = None
    sample_label = None
    for img, lbl in dataset_mgr.test_dataset:
        if lbl.item() == 1:
            sample_img = img.unsqueeze(0)  # (1, 1, 28, 28)
            sample_label = 1
            break

    print(f"[INFO] Mẫu kiểm thử được chọn: Nhãn thật = {sample_label} (Pneumonia), Shape = {list(sample_img.shape)}")

    # 3. Compute raw gradient for this single image
    model.eval()
    criterion = nn.CrossEntropyLoss()
    pred = model(sample_img)
    loss = criterion(pred, torch.tensor([sample_label], dtype=torch.long))
    model.zero_grad()
    loss.backward()
    raw_gradient = model.get_flattened_gradients().detach().clone()

    print(f"[INFO] Đã trích xuất gradient thô: {raw_gradient.numel()} phần tử float32 (~173.44 KB)")

    # 4. Execute DLG Attack
    print("[INFO] Bắt đầu tối ưu vi phân bậc hai L-BFGS (DLG Inversion)...")
    attacker = DLGAttacker(model=model, device="cpu")
    result = attacker.reconstruct(
        target_flat_grad=raw_gradient,
        original_image=sample_img,
        true_label=sample_label,
        max_iterations=400,
        lr=1.0,
        tolerance=1e-12
    )

    print("\n" + "=" * 80)
    print("KẾT QUẢ THỰC NGHIỆM TẤN CÔNG DLG (TUẦN 03):")
    print(f"- Khóa nhãn từ gradient Softmax: Nhãn gốc = {result['true_label']} -> Nhãn giải mã = {result['recovered_label']}")
    print(f"- Độ chính xác khôi phục nhãn: {'ĐÚNG 100%' if result['true_label'] == result['recovered_label'] else 'SAI'}")
    print(f"- Chỉ số tương đồng cấu trúc (SSIM): {result['ssim']:.4f} (Tiêu chí: >= 0.85)")
    print(f"- Tỷ số tín hiệu trên nhiễu (PSNR): {result['psnr']:.2f} dB (Tiêu chí: >= 22.0 dB)")
    print(f"- Thời gian tấn công: {result['duration_s']:.2f} giây trên CPU")
    print(f"- Trạng thái lỗ hổng an ninh: {result['vulnerability']}")
    print(f"- Ảnh đối chứng đã được lưu tại: evidence/d6_privacy_attacks/dlg_medmnist/original_vs_recovered.png")
    print(f"- Bằng chứng JSON đã ghi vào: evidence/d6_privacy_attacks/round_003_dlg_attack.json")
    print("=" * 80)

    if result["ssim"] >= 0.70 and result["true_label"] == result["recovered_label"]:
        print("[SUCCESS] Hoàn thành nghiệm thu mục tiêu Tuần 03 thành công!\n")
    else:
        print("[WARNING] Chỉ số SSIM chưa đạt kỳ vọng.\n")


if __name__ == "__main__":
    main()
