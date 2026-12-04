"""F12: chạy hai ToyCNN trên cùng ảnh kiểm định và so số dự đoán với nhãn gốc."""

from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from src.common import config
from src.ml.models.toy_cnn import ToyCNN
from src.robustness.validation_gate import decide, evaluate_model


def load_heldout(path: Path) -> tuple[DataLoader, DataLoader]:
    """TV2 xuất các mảng ảnh uint8 (N,28,28), nhãn gốc 0/1 từ tập giữ riêng."""
    def loader(images: np.ndarray, labels: np.ndarray) -> DataLoader:
        labels = labels.reshape(-1)
        if images.dtype != np.uint8 or images.shape != (len(labels), *config.IMAGE_SIZE):
            raise ValueError("Cần ảnh xám uint8 và một nhãn gốc trên mỗi ảnh.")
        if labels.dtype.kind not in "iu" or not np.isin(labels, [0, 1]).all():
            raise ValueError("Nhãn gốc phải là số nguyên 0 hoặc 1.")
        # Giống ToTensor và Normalize(0.5, 0.5) bên client.
        inputs = torch.from_numpy(images).unsqueeze(1).float() / 127.5 - 1
        return DataLoader(TensorDataset(inputs, torch.from_numpy(labels).long()),
                          batch_size=config.BATCH_SIZE, shuffle=False)

    with np.load(path, allow_pickle=False) as data:
        clean = loader(data["clean_images"], data["clean_labels"])
        trigger = loader(data["trigger_images"], data["trigger_labels"])
    return clean, trigger


def model_from_weights(weights: np.ndarray) -> ToyCNN:
    if weights.shape != (config.TOTAL_MODEL_PARAMS,) or weights.dtype != np.float32:
        raise ValueError("Trọng số phải là vector float32 đúng kích thước ToyCNN.")
    if not np.isfinite(weights).all():
        raise ValueError("Trọng số chứa NaN hoặc vô cực.")
    model = ToyCNN().cpu()
    model.set_flattened_parameters(torch.from_numpy(weights.copy()))
    return model.eval()


class ValidationGate:
    """Tạo một lần cho bản đang phát hành; đối tượng gọi được qua validation_gate_fn của TV1."""

    def __init__(self, reference: np.ndarray, clean: DataLoader, trigger: DataLoader) -> None:
        self.clean = clean
        self.trigger = trigger
        self.reference = evaluate_model(model_from_weights(reference), clean, trigger)

    def __call__(self, candidate: np.ndarray) -> tuple[bool, dict]:
        measured = evaluate_model(model_from_weights(candidate), self.clean, self.trigger)
        return decide(measured, self.reference)
