"""F5: chiếu vector cập nhật lên quả cầu L₂ bằng hệ số min(1, C / ||delta||₂)."""

import numpy as np
from numpy.typing import NDArray

from src.common.config import L2_NORM_CLIPPING_BOUND


def clip_l2(delta: NDArray[np.float32]) -> NDArray[np.float32]:
    """Trả về bản sao để client vẫn dùng được vector ban đầu khi đo."""
    if delta.ndim != 1 or delta.size == 0:
        raise ValueError("Cập nhật phải là vector một chiều và có phần tử.")
    if delta.dtype != np.float32:
        raise TypeError("Cập nhật cần dùng kiểu float32.")
    if not np.isfinite(delta).all():
        raise ValueError("Cập nhật chứa NaN hoặc vô cực.")

    # Dùng float64 khi tính tổng bình phương để tránh tràn với số float32 lớn.
    update = delta.astype(np.float64)
    norm = np.linalg.norm(update)
    if norm <= L2_NORM_CLIPPING_BOUND:
        return delta.copy()

    projected = update * (L2_NORM_CLIPPING_BOUND / norm)
    clipped = projected.astype(np.float32)
    if np.linalg.norm(clipped.astype(np.float64)) > L2_NORM_CLIPPING_BOUND:
        # Ép lại float32 đôi khi làm tròn lên ngay sát biên. Lùi một bước về 0.
        rounded_up = np.abs(clipped.astype(np.float64)) > np.abs(projected)
        clipped[rounded_up] = np.nextafter(clipped[rounded_up], np.float32(0))
    return clipped
