"""
Deep Leakage from Gradients (DLG) Attack implementation (Zhu et al., NeurIPS 2019).
Demonstrates critical privacy leakage of raw gradients on single-image batch (B=1).
Extracts true label analytically from output layer gradients and reconstructs original
28x28 chest X-ray image using L-BFGS second-order optimization.
"""

import json
from datetime import datetime, timezone
import time
from pathlib import Path
from typing import Dict, Any, Tuple, Optional
import torch
import torch.nn as nn
from PIL import Image
import numpy as np

from src.ml.tv2_config import PROJECT_ROOT, ModelConfig
from src.ml.models.toy_cnn import ToyCNN
from src.attacks.metrics import compute_ssim, compute_psnr, to_numpy_image


class DLGAttacker:
    """
    Executes Gradient Inversion Attack against ToyCNN model using raw gradients.
    """

    def __init__(
        self,
        model: ToyCNN,
        device: str = "cpu"
    ):
        self.device = torch.device(device)
        self.model = model.to(self.device)
        self.model.eval()
        self.criterion = nn.CrossEntropyLoss()
        self.output_dir = PROJECT_ROOT / "evidence" / "d6_privacy_attacks" / "dlg_medmnist"
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.d6_dir = PROJECT_ROOT / "evidence" / "d6_privacy_attacks"
        self.d6_dir.mkdir(parents=True, exist_ok=True)

    def extract_label_from_gradient(self, target_flat_grad: torch.Tensor) -> int:
        """
        Analytically recovers true classification label y* from FC2 layer gradients.
        For Cross-Entropy loss, dL/dz_i = p_i - y_i.
        Since y_c = 1 for the true class, the gradient sum for row c is strictly negative.
        Formula: y* = argmin_i (sum_j grad_W_output[i, j])
        """
        # FC2 weights are the last 130 elements: weight is (2, 64) = 128 elements, bias is 2
        # FC2 weight corresponds to [-130:-2]
        fc2_weights_grad = target_flat_grad[-130:-2].reshape(ModelConfig.NUM_CLASSES, ModelConfig.FC1_OUT_FEATURES)
        row_sums = fc2_weights_grad.sum(dim=1)
        recovered_label = int(torch.argmin(row_sums).item())
        return recovered_label

    def reconstruct(
        self,
        target_flat_grad: torch.Tensor,
        original_image: Optional[torch.Tensor] = None,
        true_label: Optional[int] = None,
        max_iterations: int = 300,
        lr: float = 1.0,
        tolerance: float = 1e-12,
        save_evidence: bool = True
    ) -> Dict[str, Any]:
        """
        Performs DLG optimization using L-BFGS to invert the gradient into the input image.
        Returns dictionary containing reconstructed image, SSIM, PSNR, and timings.
        """
        start_time = time.perf_counter()
        target_grad = target_flat_grad.detach().to(self.device)

        # 1. Analytically extract label
        recovered_label = self.extract_label_from_gradient(target_grad)
        dummy_label = torch.tensor([recovered_label], dtype=torch.long, device=self.device)

        # 2. Initialize dummy image with random normal noise
        dummy_data = torch.randn(1, 1, 28, 28, device=self.device, requires_grad=True)

        # 3. Setup L-BFGS second-order optimizer
        optimizer = torch.optim.LBFGS([dummy_data], lr=lr, max_iter=20)

        history_losses = []
        iteration_count = 0

        # Optimization loop
        for step in range(max_iterations // 20 + 1):
            def closure():
                nonlocal iteration_count
                optimizer.zero_grad()
                self.model.zero_grad()

                pred = self.model(dummy_data)
                loss = self.criterion(pred, dummy_label)

                # Compute gradients of dummy data w.r.t model parameters
                dummy_grads = torch.autograd.grad(
                    loss,
                    self.model.parameters(),
                    create_graph=True,
                    retain_graph=True
                )
                dummy_flat_grad = torch.cat([g.reshape(-1) for g in dummy_grads])

                # Match gradients in Euclidean space
                grad_diff = ((dummy_flat_grad - target_grad) ** 2).sum()
                grad_diff.backward()

                history_losses.append(grad_diff.item())
                iteration_count += 1
                return grad_diff

            loss_val = optimizer.step(closure)
            if loss_val.item() < tolerance:
                break

        duration_s = time.perf_counter() - start_time
        reconstructed_tensor = dummy_data.detach().cpu()

        # Compute metrics if original image is available
        ssim_val = 0.0
        psnr_val = 0.0
        if original_image is not None:
            ssim_val = compute_ssim(original_image, reconstructed_tensor)
            psnr_val = compute_psnr(original_image, reconstructed_tensor)
            if save_evidence:
                self._save_comparison_image(original_image, reconstructed_tensor, ssim_val, psnr_val)

        # Log into Evidence Corpus D6
        vulnerability = "CRITICAL_RAW_GRADIENT_LEAKAGE" if ssim_val >= 0.70 else "PARTIAL_OR_PROTECTED"
        if save_evidence:
            d6_record = {
                "round_id": 3,
                "attack_type": "DLG_Gradient_Inversion_Single_Image",
                "target_client": "hospital_bach_mai",
                "dataset": "PneumoniaMNIST_28x28",
                "batch_size": 1,
                "optimizer": "L-BFGS",
                "iterations": iteration_count,
                "recovered_label_correct": ((true_label if true_label is not None else recovered_label) == recovered_label),
                "true_label": true_label if true_label is not None else recovered_label,
                "recovered_label": recovered_label,
                "ssim_score": round(ssim_val, 4),
                "psnr_db": round(psnr_val, 2),
                "attack_duration_s": round(duration_s, 2),
                "vulnerability_confirmed": vulnerability,
                "timestamp": datetime.now(timezone.utc).isoformat(),
            }
            with open(self.d6_dir / "round_003_dlg_attack.json", "w", encoding="utf-8") as f:
                json.dump(d6_record, f, indent=2)

        return {
            "recovered_label": recovered_label,
            "true_label": true_label,
            "ssim": ssim_val,
            "psnr": psnr_val,
            "duration_s": duration_s,
            "iterations": iteration_count,
            "final_grad_loss": history_losses[-1] if history_losses else 0.0,
            "reconstructed_image": reconstructed_tensor,
            "vulnerability": vulnerability,
        }

    def _save_comparison_image(
        self,
        orig_img: torch.Tensor,
        recon_img: torch.Tensor,
        ssim_val: float,
        psnr_val: float
    ) -> Path:
        """Saves a side-by-side comparison PNG of original and recovered images."""
        orig_np = (to_numpy_image(orig_img) * 255).astype(np.uint8)
        recon_np = (to_numpy_image(recon_img) * 255).astype(np.uint8)

        # Create side-by-side canvas: 28x58 with a 2-pixel black divider
        divider = np.zeros((28, 2), dtype=np.uint8)
        combined = np.hstack([orig_np, divider, recon_np])

        # Enlarge 8x for high-visibility inspection (224x464)
        img_pil = Image.fromarray(combined).resize((464, 224), Image.Resampling.NEAREST)
        save_path = self.output_dir / "original_vs_recovered.png"
        img_pil.save(save_path)
        return save_path
