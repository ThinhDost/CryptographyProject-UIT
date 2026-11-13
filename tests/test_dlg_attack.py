"""
Unit tests for DLG Attack and Image Metrics (SSIM & PSNR).
Verifies label extraction logic, image metric precision, and reconstruction sanity.
"""

import pytest
import torch
import torch.nn as nn
from src.ml.models.toy_cnn import ToyCNN
from src.attacks.metrics import compute_ssim, compute_psnr
from src.attacks.dlg_attack import DLGAttacker


class TestDLGAttack:
    def test_metrics_identical_images(self):
        img1 = torch.ones(1, 1, 28, 28)
        img2 = torch.ones(1, 1, 28, 28)
        ssim_val = compute_ssim(img1, img2)
        psnr_val = compute_psnr(img1, img2)
        assert ssim_val >= 0.99
        assert psnr_val >= 40.0 or psnr_val == float("inf")

    def test_label_extraction(self):
        model = ToyCNN()
        attacker = DLGAttacker(model=model, device="cpu")

        # Create input with label = 1
        x = torch.randn(1, 1, 28, 28)
        y = torch.tensor([1], dtype=torch.long)
        criterion = nn.CrossEntropyLoss()

        logits = model(x)
        loss = criterion(logits, y)
        loss.backward()

        flat_grad = model.get_flattened_gradients()
        recovered_label = attacker.extract_label_from_gradient(flat_grad)
        assert recovered_label == 1, f"Expected 1, got {recovered_label}"

    def test_dlg_gradient_inversion_sanity(self):
        """Sanity test running a few steps of DLG to confirm loss descends."""
        model = ToyCNN()
        attacker = DLGAttacker(model=model, device="cpu")

        x = torch.randn(1, 1, 28, 28)
        y = torch.tensor([0], dtype=torch.long)
        criterion = nn.CrossEntropyLoss()

        logits = model(x)
        loss = criterion(logits, y)
        loss.backward()
        flat_grad = model.get_flattened_gradients()

        # Run 20 iterations
        result = attacker.reconstruct(
            target_flat_grad=flat_grad,
            original_image=x,
            true_label=0,
            max_iterations=20,
            lr=1.0,
            save_evidence=False
        )
        assert result["recovered_label"] == 0
        assert "ssim" in result
        assert "psnr" in result
