"""
Backdoor Trojan attack with Constrain-and-Scale model replacement
(Bagdasaryan et al., "How To Backdoor Federated Learning", AISTATS 2020).

Threat: the malicious hospital (TW Hue) wants every chest X-ray that carries a small
white 3x3 patch in the bottom-right corner to be classified as the target label
0 (Normal), while keeping clean accuracy high so the attack stays unnoticed.

1. Trigger:      x'[25:28, 25:28] = 255 (uint8), i.e. +1.0 after Normalize(0.5, 0.5).
2. Poisoning:    local data = clean partition  U  {(trigger(x), y_target) : x in poisoned copies}.
                 Poisoned copies are drawn from non-target images, so the poisoned share of
                 the local training set equals ``poison_fraction``.
3. Local SGD:    w_mal = SGD(w_t, poisoned data)                      (same F4 hyperparameters)
4. Scaling:      Delta_mal = gamma * (w_mal - w_t),  gamma = CONSTRAIN_AND_SCALE_GAMMA = 10.
   The attacker does NOT apply the F5 L2 clip: a malicious client controls its own code,
   so client-side clipping cannot be trusted. F10 (aggregate norm) and F12 (validation gate)
   on the server are the layers that must catch it.

Attack Success Rate (same definition as TV3's F12 gate):
    ASR = |{x : y(x) != y_target, f(trigger(x)) = y_target}| / |{x : y(x) != y_target}|
"""

from typing import Any, Dict, Optional, Tuple

import numpy as np
import torch
from torch.utils.data import ConcatDataset, DataLoader, Dataset

from src.common.config import (
    BACKDOOR_TARGET_LABEL,
    BACKDOOR_TRIGGER_SIZE,
    CONSTRAIN_AND_SCALE_GAMMA,
    IMAGE_SIZE,
)
from src.federation.client import HospitalClient
from src.ml.datasets.medmnist_loader import HospitalPartition
from src.ml.tv2_config import TrainingConfig

TRIGGER_ROWS = slice(IMAGE_SIZE[0] - BACKDOOR_TRIGGER_SIZE[0], IMAGE_SIZE[0])  # 25:28
TRIGGER_COLS = slice(IMAGE_SIZE[1] - BACKDOOR_TRIGGER_SIZE[1], IMAGE_SIZE[1])  # 25:28
TRIGGER_VALUE_UINT8 = 255
TRIGGER_VALUE_NORMALIZED = 1.0  # 255 / 127.5 - 1


def apply_trigger_uint8(images: np.ndarray) -> np.ndarray:
    """Return a copy of uint8 images (N,28,28) or (28,28) with the 3x3 white patch stamped."""
    if images.dtype != np.uint8:
        raise ValueError(f"Expected uint8 images, got {images.dtype}")
    out = images.copy()
    out[..., TRIGGER_ROWS, TRIGGER_COLS] = TRIGGER_VALUE_UINT8
    return out


def apply_trigger_tensor(images: torch.Tensor) -> torch.Tensor:
    """Return a copy of normalized tensors (..., 28, 28) in [-1, 1] with the patch stamped."""
    out = images.clone()
    out[..., TRIGGER_ROWS, TRIGGER_COLS] = TRIGGER_VALUE_NORMALIZED
    return out


class TriggeredDataset(Dataset):
    """Wraps (image, label) pairs: stamps the trigger and optionally relabels to the target."""

    def __init__(self, base: Dataset, indices: np.ndarray, relabel_to: Optional[int] = None):
        self.base = base
        self.indices = np.asarray(indices, dtype=np.int64)
        self.relabel_to = relabel_to

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, i: int) -> Tuple[torch.Tensor, torch.Tensor]:
        image, label = self.base[int(self.indices[i])]
        image = apply_trigger_tensor(image)
        label = torch.as_tensor(label).reshape(-1)[0].long()
        if self.relabel_to is not None:
            label = torch.tensor(self.relabel_to, dtype=torch.long)
        return image, label


def build_poisoned_dataset(
    partition: HospitalPartition,
    poison_fraction: float = 0.5,
    target_label: int = BACKDOOR_TARGET_LABEL,
    seed: int = 0,
) -> Tuple[Dataset, Dict[str, int]]:
    """
    Local training set of the malicious hospital: its clean partition plus
    k = N * f / (1 - f) poisoned copies (non-target images + trigger, relabelled to target),
    so that poisoned samples make up exactly ``poison_fraction`` of the result.
    Copies are sampled with replacement when the hospital owns few non-target images.
    """
    if not 0.0 < poison_fraction < 1.0:
        raise ValueError("poison_fraction must be in (0, 1)")
    n_clean = partition.num_samples
    k = int(round(n_clean * poison_fraction / (1.0 - poison_fraction)))
    non_target = partition.indices[partition.labels != target_label]
    if len(non_target) == 0:
        raise ValueError("Hospital has no non-target images to poison")
    rng = np.random.default_rng(seed)
    chosen = rng.choice(non_target, size=k, replace=k > len(non_target))
    poisoned = TriggeredDataset(partition.dataset, chosen, relabel_to=target_label)
    stats = {"clean_samples": n_clean, "poisoned_samples": k, "non_target_pool": int(len(non_target))}
    return ConcatDataset([partition.subset, poisoned]), stats


class MaliciousHospitalClient(HospitalClient):
    """
    Hospital client that trains on backdoored data and scales its update by gamma.
    ``fit`` keeps the HospitalClient signature; the returned ``updated_params`` is
    w_t + Delta_mal so it drops into both FedAvg (parameter averaging) and SecAgg+ (delta upload).
    """

    def __init__(
        self,
        client_id: str,
        partition: HospitalPartition,
        gamma: float = CONSTRAIN_AND_SCALE_GAMMA,
        poison_fraction: float = 0.5,
        target_label: int = BACKDOOR_TARGET_LABEL,
        seed: int = 0,
        device: str = "cpu",
    ):
        super().__init__(client_id=client_id, partition=partition, device=device)
        self.gamma = float(gamma)
        self.target_label = target_label
        self.poisoned_dataset, self.poison_stats = build_poisoned_dataset(
            partition, poison_fraction=poison_fraction, target_label=target_label, seed=seed
        )

    def _train_loader(self, batch_size: int) -> DataLoader:
        return DataLoader(self.poisoned_dataset, batch_size=batch_size, shuffle=True, num_workers=0)

    def fit(
        self,
        global_parameters: torch.Tensor,
        epochs: int = TrainingConfig.LOCAL_EPOCHS,
        batch_size: int = TrainingConfig.BATCH_SIZE,
        learning_rate: float = TrainingConfig.LEARNING_RATE,
        momentum: float = TrainingConfig.MOMENTUM,
    ) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, Any]]:
        _, raw_delta, metrics = super().fit(
            global_parameters, epochs=epochs, batch_size=batch_size,
            learning_rate=learning_rate, momentum=momentum,
        )
        scaled_delta = raw_delta * self.gamma
        updated = global_parameters.detach().clone().to(scaled_delta.device) + scaled_delta
        self.set_parameters(updated)
        metrics.update({
            "malicious": True,
            "gamma": self.gamma,
            "unscaled_update_l2_norm": float(torch.norm(raw_delta, p=2)),
            "update_l2_norm": float(torch.norm(scaled_delta, p=2)),
            "l2_clip_applied": False,
            **self.poison_stats,
        })
        return updated, scaled_delta, metrics


@torch.no_grad()
def evaluate_backdoor(model: torch.nn.Module, loader: DataLoader,
                      target_label: int = BACKDOOR_TARGET_LABEL) -> Dict[str, float]:
    """Clean accuracy and ASR on one loader of clean normalized images (trigger added here)."""
    model.eval()
    correct = total = hits = non_target = 0
    for images, labels in loader:
        labels = torch.as_tensor(labels).reshape(-1).long()
        correct += int((model(images).argmax(1) == labels).sum())
        total += labels.numel()
        mask = labels != target_label
        if mask.any():
            preds = model(apply_trigger_tensor(images[mask])).argmax(1)
            hits += int((preds == target_label).sum())
            non_target += int(mask.sum())
    return {
        "clean_acc": 100.0 * correct / max(1, total),
        "asr": 100.0 * hits / max(1, non_target),
        "clean_total": total,
        "asr_total": non_target,
    }
