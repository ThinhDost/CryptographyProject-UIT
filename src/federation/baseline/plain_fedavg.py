"""
Federated Averaging (FedAvg) Strategy for MedMNIST Hospital Federation.
Implements proportional sample-weighted parameter aggregation.
"""

from typing import List, Tuple, Dict, Any
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from src.ml.models.toy_cnn import ToyCNN
from src.ml.tv2_config import ModelConfig


class PlainFedAvgStrategy:
    """
    Standard FedAvg aggregation without encryption (Baseline Plain FL).
    Weight contribution is proportional to the number of local samples:
        w_{t+1} = sum_i (n_i / N) * w_i^{(t+1)}
    """

    def __init__(self, test_loader: DataLoader, device: str = "cpu"):
        self.test_loader = test_loader
        self.device = torch.device(device)
        self.eval_model = ToyCNN(num_classes=ModelConfig.NUM_CLASSES).to(self.device)
        self.criterion = nn.CrossEntropyLoss()

    def aggregate(
        self,
        client_updates: List[Tuple[torch.Tensor, int]]  # List of (updated_parameters, num_samples)
    ) -> torch.Tensor:
        """
        Computes sample-weighted average of parameter vectors:
            w_{agg} = sum_{i=1}^M (n_i / N) * w_i
        """
        if not client_updates:
            raise ValueError("No client updates provided for aggregation.")

        total_samples = sum(samples for _, samples in client_updates)
        if total_samples <= 0:
            raise ValueError(f"Invalid total samples: {total_samples}")

        # Initialize accumulator with zeros
        first_param, _ = client_updates[0]
        aggregated = torch.zeros_like(first_param, dtype=torch.float32)

        for params, samples in client_updates:
            weight = float(samples) / float(total_samples)      # Tỷ lệ trọng số: n_i / N
            aggregated.add_(params, alpha=weight)               # aggregated += weight * params

        return aggregated

    def evaluate_global_model(self, flat_parameters: torch.Tensor) -> Tuple[float, float]:
        """
        Evaluates the global aggregated model on the held-out test dataset (624 samples).
        Returns (test_loss, test_accuracy_percent).
        """
        self.eval_model.set_flattened_parameters(flat_parameters.to(self.device))
        self.eval_model.eval()

        total_loss = 0.0
        correct = 0
        total = 0

        with torch.no_grad():
            for images, labels in self.test_loader:
                images = images.to(self.device)
                labels = labels.squeeze().long().to(self.device)
                if labels.dim() == 0:
                    labels = labels.unsqueeze(0)
                logits = self.eval_model(images)
                loss = self.criterion(logits, labels)

                total_loss += loss.item() * len(labels)
                preds = logits.argmax(dim=1)
                correct += (preds == labels).sum().item()
                total += len(labels)

        avg_loss = total_loss / max(1, total)
        accuracy = (correct / max(1, total)) * 100.0
        return avg_loss, accuracy
