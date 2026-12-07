"""
Hospital Client implementation for Federated Learning on MedMNIST.
Wraps local SGD training, parameter serialization, and gradient updates.
"""

import time
from typing import Dict, Any, Tuple
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from src.ml.tv2_config import TrainingConfig, ModelConfig
from src.ml.models.toy_cnn import ToyCNN
from src.ml.datasets.medmnist_loader import HospitalPartition


class HospitalClient:
    """
    Federated Learning Client representing one hospital node.
    Trains ToyCNN locally using SGD on its non-IID PneumoniaMNIST partition.
    """

    def __init__(
        self,
        client_id: str,
        partition: HospitalPartition,
        device: str = "cpu"
    ):
        self.client_id = client_id
        self.partition = partition
        self.device = torch.device(device)
        self.model = ToyCNN(num_classes=ModelConfig.NUM_CLASSES).to(self.device)
        self.criterion = nn.CrossEntropyLoss()

    @property
    def num_samples(self) -> int:
        return self.partition.num_samples

    def get_parameters(self) -> torch.Tensor:
        """Returns 1D flattened float32 parameter vector of length 44,400."""
        return self.model.get_flattened_parameters().detach().clone()

    def set_parameters(self, flat_parameters: torch.Tensor) -> None:
        """Loads 1D flattened float32 parameter vector into model."""
        self.model.set_flattened_parameters(flat_parameters)

    def _train_loader(self, batch_size: int) -> DataLoader:
        """Local training data (F4). Subclasses (e.g. the backdoor client) override this."""
        return self.partition.get_dataloader(batch_size=batch_size, shuffle=True)

    def fit(
        self,
        global_parameters: torch.Tensor,
        epochs: int = TrainingConfig.LOCAL_EPOCHS,
        batch_size: int = TrainingConfig.BATCH_SIZE,
        learning_rate: float = TrainingConfig.LEARNING_RATE,
        momentum: float = TrainingConfig.MOMENTUM,
    ) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, Any]]:
        """
        Executes local SGD training starting from the global model parameters.
        Returns:
            - updated_parameters: flattened tensor w_i^{(t+1)}
            - delta_update: flattened tensor Delta_i = w_i^{(t+1)} - w_t
            - fit_metrics: dictionary containing loss, local accuracy, update L2 norm, and duration.
        """
        start_time = time.perf_counter()
        
        # Load global model weights
        initial_params = global_parameters.detach().clone().to(self.device)
        self.set_parameters(initial_params)
        
        self.model.train()
        optimizer = torch.optim.SGD(
            self.model.parameters(),
            lr=learning_rate,
            momentum=momentum,
            weight_decay=TrainingConfig.WEIGHT_DECAY
        )

        dataloader = self._train_loader(batch_size)
        total_loss = 0.0
        correct = 0
        total_samples = 0

        for _ in range(epochs):
            for images, labels in dataloader:
                images = images.to(self.device)
                labels = labels.squeeze().long().to(self.device)
                if labels.dim() == 0:
                    labels = labels.unsqueeze(0)
                optimizer.zero_grad()
                logits = self.model(images)
                loss = self.criterion(logits, labels)
                loss.backward()
                optimizer.step()

                total_loss += loss.item() * len(labels)
                preds = logits.argmax(dim=1)
                correct += (preds == labels).sum().item()
                total_samples += len(labels)

        avg_loss = total_loss / max(1, total_samples)
        accuracy = (correct / max(1, total_samples)) * 100.0

        updated_params = self.get_parameters()
        delta = updated_params - initial_params
        l2_norm = torch.norm(delta, p=2).item()
        duration = time.perf_counter() - start_time

        metrics = {
            "client_id": self.client_id,
            "samples": self.num_samples,
            "train_loss": avg_loss,
            "train_acc": accuracy,
            "update_l2_norm": l2_norm,
            "payload_bytes": ModelConfig.PAYLOAD_BYTES,
            "duration_s": duration,
        }

        return updated_params, delta, metrics

    def evaluate(self, dataloader: DataLoader) -> Tuple[float, float]:
        """Evaluates current model parameters on a given DataLoader."""
        self.model.eval()
        total_loss = 0.0
        correct = 0
        total = 0

        with torch.no_grad():
            for images, labels in dataloader:
                images = images.to(self.device)
                labels = labels.squeeze().long().to(self.device)
                if labels.dim() == 0:
                    labels = labels.unsqueeze(0)
                logits = self.model(images)
                loss = self.criterion(logits, labels)
                total_loss += loss.item() * len(labels)
                preds = logits.argmax(dim=1)
                correct += (preds == labels).sum().item()
                total += len(labels)

        avg_loss = total_loss / max(1, total)
        acc = (correct / max(1, total)) * 100.0
        return avg_loss, acc
