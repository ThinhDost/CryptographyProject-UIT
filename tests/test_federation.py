"""
Unit tests for Federated Learning components: HospitalClient and PlainFedAvgStrategy.
Verifies local training step, gradient calculation, and sample-weighted aggregation.
"""

import pytest
import torch
from src.ml.tv2_config import DATA_DIR, ModelConfig, DatasetConfig
from src.ml.datasets.medmnist_loader import MedMNISTDatasetManager, HospitalCohortManager
from src.federation.client import HospitalClient
from src.federation.baseline.plain_fedavg import PlainFedAvgStrategy


class TestFederation:
    @pytest.fixture(scope="class")
    def cohort_manager(self):
        dataset_mgr = MedMNISTDatasetManager(data_root=DATA_DIR)
        dataset_mgr.download_and_load()
        cohort = HospitalCohortManager(dataset_mgr, alpha=0.5, seed=42)
        cohort.partition_cohort()
        return cohort

    def test_hospital_client_fit(self, cohort_manager):
        bm_partition = cohort_manager.get_hospital_partition("hospital_bach_mai")
        client = HospitalClient(client_id="hospital_bach_mai", partition=bm_partition, device="cpu")

        initial_params = client.get_parameters()
        assert initial_params.numel() == ModelConfig.TOTAL_PARAMS

        # Train 1 quick epoch
        updated_params, delta, metrics = client.fit(
            global_parameters=initial_params,
            epochs=1,
            batch_size=32,
            learning_rate=0.01
        )

        assert updated_params.numel() == ModelConfig.TOTAL_PARAMS
        assert delta.numel() == ModelConfig.TOTAL_PARAMS
        assert metrics["samples"] == bm_partition.num_samples
        assert metrics["update_l2_norm"] > 0.0

    def test_plain_fedavg_strategy_aggregation(self, cohort_manager):
        test_loader = cohort_manager.get_test_dataloader(batch_size=64)
        strategy = PlainFedAvgStrategy(test_loader=test_loader, device="cpu")

        # Create two dummy parameter vectors
        p1 = torch.ones(ModelConfig.TOTAL_PARAMS, dtype=torch.float32) * 2.0
        p2 = torch.ones(ModelConfig.TOTAL_PARAMS, dtype=torch.float32) * 4.0

        # Weighted: 100 samples vs 300 samples -> (100*2 + 300*4)/400 = (200 + 1200)/400 = 1400/400 = 3.5
        aggregated = strategy.aggregate([(p1, 100), (p2, 300)])
        expected = torch.ones(ModelConfig.TOTAL_PARAMS, dtype=torch.float32) * 3.5

        assert torch.allclose(aggregated, expected, atol=1e-5)
