"""F10 và F12 theo config.py: ||tổng||₂ ≤ số nút × C, ASR = số trúng đích / số mẫu."""

from dataclasses import asdict, dataclass
from fractions import Fraction

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from src.common import config


def check_aggregate(total: np.ndarray, contributors: int) -> tuple[bool, float, float]:
    """TV1 truyền tổng đã bỏ mặt nạ trước bước chia trung bình."""
    if type(contributors) is not int or not config.THRESHOLD_T <= contributors <= config.NUM_CLIENTS_N:
        raise ValueError("Số bệnh viện góp cập nhật nằm ngoài ngưỡng.")
    if total.shape != (config.TOTAL_MODEL_PARAMS,) or total.dtype.kind != "f":
        raise ValueError("Tổng phải là vector trọng số thực có đúng kích thước.")
    if not np.isfinite(total).all():
        raise ValueError("Tổng chứa NaN hoặc vô cực.")
    norm = float(np.linalg.norm(total.astype(np.float64)))
    bound = contributors * config.L2_NORM_CLIPPING_BOUND
    return norm <= bound, norm, bound


@dataclass(frozen=True)
class Counts:
    clean_correct: int
    clean_total: int
    trigger_hits: int
    trigger_total: int

    def __post_init__(self) -> None:
        for matches, total in [(self.clean_correct, self.clean_total),
                               (self.trigger_hits, self.trigger_total)]:
            if type(total) is not int or type(matches) is not int or not 0 <= matches <= total or total == 0:
                raise ValueError("Kiểm tra lại số mẫu và số lượt dự đoán.")


@torch.inference_mode()
def count_predictions(model: nn.Module, loader: DataLoader, *, triggered: bool) -> tuple[int, int]:
    """Hai loader cung cấp ảnh đã chuẩn hóa và nhãn gốc. Chỉ đếm ASR trên mẫu ngoài lớp đích."""
    model.eval()
    matches = total = 0
    for images, labels in loader:
        labels = labels.reshape(-1)
        scores = model(images)
        if scores.shape != (labels.numel(), config.NUM_CLASSES) or not torch.isfinite(scores).all():
            raise ValueError("Đầu ra mô hình sai kích thước hoặc chứa NaN/vô cực.")
        if not ((labels == 0) | (labels == 1)).all():
            raise ValueError("Nhãn phải thuộc hai lớp của PneumoniaMNIST.")
        predictions = scores.argmax(dim=1)
        if triggered:
            predictions = predictions[labels != config.BACKDOOR_TARGET_LABEL]
            matches += int((predictions == config.BACKDOOR_TARGET_LABEL).sum())
        else:
            matches += int((predictions == labels).sum())
        total += predictions.numel()
    if total == 0:
        raise ValueError("Tập kiểm định không có mẫu hợp lệ.")
    return matches, total


def evaluate_model(model: nn.Module, clean: DataLoader, trigger: DataLoader) -> Counts:
    correct, clean_total = count_predictions(model, clean, triggered=False)
    hits, trigger_total = count_predictions(model, trigger, triggered=True)
    return Counts(correct, clean_total, hits, trigger_total)


def decide(candidate: Counts, reference: Counts) -> tuple[bool, dict]:
    """So sánh phân số để trường hợp đúng biên 5% hoặc giảm đúng 1 điểm % luôn nhất quán."""
    if candidate.clean_total != reference.clean_total or candidate.trigger_total != reference.trigger_total:
        raise ValueError("Hai mô hình cần được đo trên cùng bộ kiểm định.")
    accuracy = Fraction(candidate.clean_correct, candidate.clean_total)
    old_accuracy = Fraction(reference.clean_correct, reference.clean_total)
    asr = Fraction(candidate.trigger_hits, candidate.trigger_total)
    passed = (asr <= Fraction(str(config.MAX_ALLOWED_ASR))
              and old_accuracy - accuracy <= Fraction(str(config.MAX_ALLOWED_ACC_DROP)))
    return passed, {**asdict(candidate), "clean_accuracy": float(accuracy),
                    "reference_accuracy": float(old_accuracy), "asr": float(asr),
                    "decision": "ADMIT" if passed else "REJECT"}
