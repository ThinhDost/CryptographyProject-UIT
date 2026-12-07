"""
Gradient inversion attacks on ToyCNN (honest-but-curious server, B = 1).

Two objectives over a dummy image x (label y* recovered analytically from FC2):
  * DLG (Zhu et al., NeurIPS 2019):       L(x) = || grad W(x, y*) - g ||_2^2,         L-BFGS
  * Inverting Gradients (Geiping et al., NeurIPS 2020):
        L(x) = 1 - <grad W(x, y*), g> / (||grad W(x, y*)|| ||g||) + lambda_TV * TV(x),   Adam
    with a box constraint x = tanh(z) in [-1, 1] (the normalised pixel range).

Label recovery: dL/dz = softmax(z) - onehot(y) and the FC2 input h >= 0 (ReLU), so the
row of dL/dW_FC2 that belongs to the true class has the most negative sum.

All functions are deterministic given ``seed`` and return reconstructions in the
normalised space used by the data loader ((x - 0.5) / 0.5).
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Dict, Optional

import torch
import torch.nn as nn

from src.ml.tv2_config import ModelConfig

FC2_PARAMS = ModelConfig.FC1_OUT_FEATURES * ModelConfig.NUM_CLASSES + ModelConfig.NUM_CLASSES  # 130


@dataclass(frozen=True)
class InversionConfig:
    objective: str = "l2"          # "l2" (DLG) or "cosine" (Inverting Gradients)
    optimizer: str = "lbfgs"       # "lbfgs" or "adam"
    iterations: int = 300
    lr: float = 1.0
    tv_weight: float = 0.0
    box: bool = False              # x = tanh(z)

    def __post_init__(self) -> None:
        if self.objective not in ("l2", "cosine"):
            raise ValueError("objective must be 'l2' or 'cosine'")
        if self.optimizer not in ("lbfgs", "adam"):
            raise ValueError("optimizer must be 'lbfgs' or 'adam'")
        if self.iterations <= 0:
            raise ValueError("iterations must be positive")


DLG_ZHU = InversionConfig("l2", "lbfgs", iterations=300, lr=1.0)
INVERTING_GRADIENTS = InversionConfig("cosine", "adam", iterations=1500, lr=0.1, tv_weight=1e-2, box=True)


def recover_label(flat_grad: torch.Tensor) -> int:
    """y* = argmin_c sum_j dL/dW_FC2[c, j]  (FC2 weight is the [-130:-2] slice)."""
    w = flat_grad[-FC2_PARAMS:-ModelConfig.NUM_CLASSES].reshape(ModelConfig.NUM_CLASSES, ModelConfig.FC1_OUT_FEATURES)
    return int(torch.argmin(w.sum(dim=1)).item())


def single_image_gradient(model: nn.Module, image: torch.Tensor, label: int) -> torch.Tensor:
    """Flattened gradient (44,400) of the cross-entropy loss for one image (what a B=1 client would upload)."""
    model.eval()
    x = image.reshape(1, 1, 28, 28)
    loss = nn.functional.cross_entropy(model(x), torch.tensor([label]))
    grads = torch.autograd.grad(loss, list(model.parameters()))
    return torch.cat([g.reshape(-1) for g in grads]).detach()


def total_variation(x: torch.Tensor) -> torch.Tensor:
    return (x[..., 1:, :] - x[..., :-1, :]).abs().mean() + (x[..., :, 1:] - x[..., :, :-1]).abs().mean()


def invert_gradient(model: nn.Module, target_grad: torch.Tensor, cfg: InversionConfig = DLG_ZHU,
                    label: Optional[int] = None, seed: int = 0) -> Dict[str, object]:
    """Reconstruct one image from a flattened gradient. Returns image, label and loss trace."""
    model.eval()
    params = list(model.parameters())
    target = target_grad.detach().reshape(-1).float()
    y_star = recover_label(target) if label is None else int(label)
    y = torch.tensor([y_star])

    gen = torch.Generator().manual_seed(seed)
    z = torch.randn(1, 1, 28, 28, generator=gen).requires_grad_(True)
    to_image = (lambda v: torch.tanh(v)) if cfg.box else (lambda v: v)
    t_norm = target.norm() + 1e-12

    def objective() -> torch.Tensor:
        x = to_image(z)
        grads = torch.autograd.grad(nn.functional.cross_entropy(model(x), y), params, create_graph=True)
        g = torch.cat([q.reshape(-1) for q in grads])
        if cfg.objective == "l2":
            loss = ((g - target) ** 2).sum()
        else:
            loss = 1.0 - (g * target).sum() / (g.norm() * t_norm + 1e-12)
        if cfg.tv_weight:
            loss = loss + cfg.tv_weight * total_variation(x)
        return loss

    trace = []
    start = time.perf_counter()
    if cfg.optimizer == "lbfgs":
        opt = torch.optim.LBFGS([z], lr=cfg.lr, max_iter=20, history_size=100, line_search_fn=None)
        for _ in range(max(1, cfg.iterations // 20)):
            def closure():
                opt.zero_grad()
                loss = objective()
                loss.backward()
                return loss
            loss_val = opt.step(closure).detach()
            trace.append(float(loss_val))
            if not torch.isfinite(loss_val) or float(loss_val) < 1e-12:
                break
    else:
        opt = torch.optim.Adam([z], lr=cfg.lr)
        sched = torch.optim.lr_scheduler.MultiStepLR(
            opt, milestones=[int(cfg.iterations * f) for f in (0.375, 0.625, 0.875)], gamma=0.1)
        for it in range(cfg.iterations):
            opt.zero_grad()
            loss = objective()
            loss.backward()
            opt.step()
            sched.step()
            if it % 50 == 0 or it == cfg.iterations - 1:
                trace.append(float(loss.detach()))
    return {
        "image": to_image(z).detach().clamp(-1.0, 1.0) if cfg.box else to_image(z).detach(),
        "recovered_label": y_star,
        "final_loss": trace[-1] if trace else float("nan"),
        "loss_trace": trace,
        "duration_s": time.perf_counter() - start,
    }
