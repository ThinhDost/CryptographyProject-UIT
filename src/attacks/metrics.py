"""
Image reconstruction metrics for Privacy Attack Evaluation.
Implements SSIM (Structural Similarity) and PSNR (Peak Signal-to-Noise Ratio).
"""

from typing import Union
import numpy as np
import torch
from skimage.metrics import structural_similarity, peak_signal_noise_ratio


def to_numpy_image(img: Union[torch.Tensor, np.ndarray]) -> np.ndarray:
    """Normalizes input image tensor or numpy array into 2D float32 array in [0, 1]."""
    if isinstance(img, torch.Tensor):
        arr = img.detach().cpu().squeeze().numpy()
    else:
        arr = np.squeeze(img)

    # MedMNIST images are standardized via (x - 0.5) / 0.5.
    # We invert this to recover true normalized pixel values in [0, 1].
    arr = (arr * 0.5 + 0.5).clip(0.0, 1.0).astype(np.float32)
    return arr


def compute_ssim(img_true: Union[torch.Tensor, np.ndarray], img_pred: Union[torch.Tensor, np.ndarray]) -> float:
    """
    Computes SSIM between ground truth image and reconstructed image.
    Score ranges from -1.0 to 1.0 (1.0 indicates perfect structural identity).
    """
    true_arr = to_numpy_image(img_true)
    pred_arr = to_numpy_image(img_pred)
    return float(structural_similarity(true_arr, pred_arr, data_range=1.0))


def compute_psnr(img_true: Union[torch.Tensor, np.ndarray], img_pred: Union[torch.Tensor, np.ndarray]) -> float:
    """
    Computes Peak Signal-to-Noise Ratio (PSNR) in decibels (dB).
    Higher values indicate closer fidelity.
    """
    true_arr = to_numpy_image(img_true)
    pred_arr = to_numpy_image(img_pred)
    return float(peak_signal_noise_ratio(true_arr, pred_arr, data_range=1.0))
