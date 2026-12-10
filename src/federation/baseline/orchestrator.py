"""
Federated Orchestrator coordinating training rounds across the 3 hospitals.
Integrates CorpusRecorder for Evidence generation and saves model checkpoints.
"""

import json
from datetime import datetime, timezone
import time
from pathlib import Path
from typing import Dict, List, Any, Optional
import torch

from src.ml.tv2_config import DATA_DIR, PROJECT_ROOT, TrainingConfig, ModelConfig, DatasetConfig
from src.ml.datasets.medmnist_loader import MedMNISTDatasetManager, HospitalCohortManager
from src.ml.models.toy_cnn import ToyCNN
from src.federation.client import HospitalClient
from src.federation.baseline.plain_fedavg import PlainFedAvgStrategy


class FederatedOrchestrator:
    """
    Central Orchestrator simulating the Ministry of Health Server.
    Manages client communication, weighted FedAvg aggregation, and local training logs.
    """

    def __init__(
        self,
        num_rounds: int = 10,
        data_dir: Path = DATA_DIR,
        device: str = "cpu"
    ):
        self.num_rounds = num_rounds
        self.device = torch.device(device)
        self.models_dir = PROJECT_ROOT / "models"
        self.models_dir.mkdir(parents=True, exist_ok=True)
        self.evidence_dir = PROJECT_ROOT / "evidence"
        self.d1_dir = self.evidence_dir / "d1_participants"
        self.d2_dir = self.evidence_dir / "d2_local_training"
        self.d1_dir.mkdir(parents=True, exist_ok=True)
        self.d2_dir.mkdir(parents=True, exist_ok=True)

        # 1. Prepare MedMNIST datasets and hospital partitions
        self.dataset_mgr = MedMNISTDatasetManager(data_root=data_dir)
        self.dataset_mgr.download_and_load()
        self.cohort_mgr = HospitalCohortManager(
            dataset_manager=self.dataset_mgr,
            alpha=DatasetConfig.DIRICHLET_ALPHA,
            seed=DatasetConfig.DEFAULT_SEED
        )
        self.cohort_mgr.partition_cohort()

        # 2. Initialize 3 Hospital Clients
        self.clients: Dict[str, HospitalClient] = {}
        for h_id in DatasetConfig.HOSPITAL_IDS:
            partition = self.cohort_mgr.get_hospital_partition(h_id)
            self.clients[h_id] = HospitalClient(client_id=h_id, partition=partition, device=device)

        # 3. Initialize Strategy
        test_loader = self.cohort_mgr.get_test_dataloader(batch_size=64)
        self.strategy = PlainFedAvgStrategy(test_loader=test_loader, device=device)

        # 4. Initialize Global Model
        initial_model = ToyCNN(num_classes=ModelConfig.NUM_CLASSES).to(self.device)
        self.global_parameters = initial_model.get_flattened_parameters().detach().clone()

        # Storage for training history
        self.history: List[Dict[str, Any]] = []

    def run_simulation(self) -> List[Dict[str, Any]]:
        """Executes full multi-round federated learning simulation."""
        print(f"\n{'='*75}")
        print(f"BẮT ĐẦU HUẤN LUYỆN FEDERATED LEARNING BASELINE ({self.num_rounds} ROUNDS)")
        print(f"Cụm 3 Bệnh viện: Bạch Mai, Chợ Rẫy, TW Huế | Mô hình: ToyCNN (44.400 params)")
        print(f"{'='*75}\n")

        # Initial baseline evaluation (round 0)
        init_loss, init_acc = self.strategy.evaluate_global_model(self.global_parameters)
        print(f"[Round 00/Init] Test Loss: {init_loss:.4f} | Test Clean Acc: {init_acc:.2f}%\n")

        for round_id in range(1, self.num_rounds + 1):
            round_start = time.perf_counter()

            # Record D1: Participants
            participants_meta = [
                {
                    "client_id": c_id,
                    "samples": client.num_samples,
                    "proportion": round(client.num_samples / DatasetConfig.TRAIN_SAMPLES, 4),
                }
                for c_id, client in self.clients.items()
            ]
            d1_record = {
                "round_id": round_id,
                "event": "Round_Enrollment",
                "active_clients": [p["client_id"] for p in participants_meta],
                "total_clients": len(participants_meta),
                "total_cohort_samples": DatasetConfig.TRAIN_SAMPLES,
                "data_split": "medmnist_train_only (val/test held out)",
                "clients_metadata": participants_meta,
                "timestamp": datetime.now(timezone.utc).isoformat(),
            }
            with open(self.d1_dir / f"round_{round_id:03d}_participants.json", "w", encoding="utf-8") as f:
                json.dump(d1_record, f, indent=2)

            # Parallel local training across clients
            client_updates: List[Tuple[torch.Tensor, int]] = []
            round_deltas: Dict[str, torch.Tensor] = {}

            for c_id, client in self.clients.items():
                updated_params, delta, metrics = client.fit(
                    global_parameters=self.global_parameters,
                    epochs=TrainingConfig.LOCAL_EPOCHS,
                    batch_size=TrainingConfig.BATCH_SIZE,
                    learning_rate=TrainingConfig.LEARNING_RATE,
                    momentum=TrainingConfig.MOMENTUM
                )
                client_updates.append((updated_params, client.num_samples))
                round_deltas[c_id] = delta

                # Record D2: Local Training
                d2_record = {
                    "round_id": round_id,
                    "client_id": c_id,
                    "dataset_samples": client.num_samples,
                    "local_epochs": TrainingConfig.LOCAL_EPOCHS,
                    "batch_size": TrainingConfig.BATCH_SIZE,
                    "local_train_loss": round(metrics["train_loss"], 4),
                    "local_train_acc": round(metrics["train_acc"], 2),
                    "update_l2_norm": round(metrics["update_l2_norm"], 4),
                    "payload_bytes_sent": metrics["payload_bytes"],
                    "local_duration_s": round(metrics["duration_s"], 3),
                    "timestamp": datetime.now(timezone.utc).isoformat(),
                }
                with open(self.d2_dir / f"round_{round_id:03d}_{c_id}.json", "w", encoding="utf-8") as f:
                    json.dump(d2_record, f, indent=2)

            # Sniff Bạch Mai gradient for DLG attack demonstration (Week 3)
            if round_id == 1:
                sniff_path = PROJECT_ROOT / "data" / "sniffed_grad_bachmai.pt"
                torch.save(round_deltas["hospital_bach_mai"].cpu(), sniff_path)

            # Strategy: Weighted FedAvg aggregation
            self.global_parameters = self.strategy.aggregate(client_updates)

            # Evaluate global model on held-out test set
            test_loss, test_acc = self.strategy.evaluate_global_model(self.global_parameters)
            round_duration = time.perf_counter() - round_start

            round_summary = {
                "round_id": round_id,
                "test_loss": test_loss,
                "test_acc": test_acc,
                "duration_s": round_duration,
            }
            self.history.append(round_summary)

            print(
                f"[Round {round_id:02d}/{self.num_rounds:02d}] "
                f"Test Loss: {test_loss:.4f} | "
                f"Test Clean Acc: {test_acc:.2f}% | "
                f"Round Time: {round_duration:.2f}s"
            )

        # Save final global model
        checkpoint_path = self.models_dir / f"global_model_round{self.num_rounds:02d}.pt"
        torch.save({"flattened_parameters": self.global_parameters.cpu()}, checkpoint_path)
        # Record run summary (per-round global test metrics) next to the D2 corpus
        summary = {
            "event": "Plain_FedAvg_Baseline_Summary",
            "num_rounds": self.num_rounds,
            "data_split": {
                "partitioned_to_hospitals": "medmnist_train",
                "train_samples": DatasetConfig.TRAIN_SAMPLES,
                "held_out_val_samples": DatasetConfig.VAL_SAMPLES,
                "test_samples_evaluated": DatasetConfig.TEST_SAMPLES,
                "test_in_training": False,
            },
            "hospital_samples": {c_id: c.num_samples for c_id, c in self.clients.items()},
            "seed": DatasetConfig.DEFAULT_SEED,
            "initial_test_acc": round(init_acc, 2),
            "rounds": [
                {k: (round(v, 4) if isinstance(v, float) else v) for k, v in h.items()}
                for h in self.history
            ],
            "final_test_acc": round(self.history[-1]["test_acc"], 2),
            "total_duration_s": round(sum(h["duration_s"] for h in self.history), 2),
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }
        with open(self.d2_dir / "fl_baseline_summary.json", "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)

        print(f"\n[INFO] Đã lưu checkpoint mô hình toàn cục: {checkpoint_path}")
        print(f"[INFO] Kết quả cuối cùng sau {self.num_rounds} rounds: Test Clean Acc = {self.history[-1]['test_acc']:.2f}%")
        return self.history
