"""
Unit tests for MedMNIST PneumoniaMNIST Loader and Dirichlet Partitioner.
Verifies dataset download, total sample count (5,856), Dirichlet alpha=0.5 partitioning,
and DataLoader functionality for the 3 hospitals.
"""

import sys
from pathlib import Path
import pytest
import torch
import numpy as np

# Ensure project root is in sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.ml.tv2_config import DATA_DIR, DatasetConfig
from src.ml.datasets.medmnist_loader import (
    MedMNISTDatasetManager,
    HospitalCohortManager,
    HospitalPartition
)


class TestMedMNISTLoader:
    """Test suite for MedMNIST PneumoniaMNIST and Hospital Partitioning."""

    @pytest.fixture(scope="class")
    def dataset_manager(self):
        """Fixture providing initialized and loaded MedMNIST dataset manager."""
        manager = MedMNISTDatasetManager(data_root=DATA_DIR)
        manager.download_and_load()
        return manager

    @pytest.fixture(scope="class")
    def cohort_manager(self, dataset_manager):
        """Fixture providing partitioned hospital cohort."""
        cohort = HospitalCohortManager(
            dataset_manager=dataset_manager,
            alpha=DatasetConfig.DIRICHLET_ALPHA,
            seed=42
        )
        cohort.partition_cohort()
        return cohort

    def test_medmnist_total_sample_count(self, dataset_manager):
        """
        Verify total national PneumoniaMNIST sample count is exactly 5,856.
        Breakdown: Train (4,708) + Val (524) + Test (624) = 5,856.
        """
        train_len = len(dataset_manager.train_dataset)
        val_len = len(dataset_manager.val_dataset)
        test_len = len(dataset_manager.test_dataset)
        total = train_len + val_len + test_len
        
        assert train_len == 4708
        assert val_len == 524
        assert test_len == 624
        assert total == DatasetConfig.TOTAL_SAMPLES

    def test_cohort_hospitals_present(self, cohort_manager):
        """Verify all 3 hospitals are initialized in cohort."""
        expected_hospitals = ["hospital_bach_mai", "hospital_cho_ray", "hospital_hue"]
        for h_id in expected_hospitals:
            assert h_id in cohort_manager.partitions

    def test_partition_sample_allocations(self, cohort_manager):
        """
        Verify partitioned sample allocation matches the hospital federation:
        only the 4,708-image train split is partitioned (1,930 / 1,930 / 848).
        """
        partitions = cohort_manager.partitions
        bm = partitions["hospital_bach_mai"]
        cr = partitions["hospital_cho_ray"]
        hue = partitions["hospital_hue"]

        total_partitioned = bm.num_samples + cr.num_samples + hue.num_samples
        assert total_partitioned == DatasetConfig.TRAIN_SAMPLES

        assert bm.num_samples == 1930, f"Bach Mai samples: {bm.num_samples}"
        assert cr.num_samples == 1930, f"Cho Ray samples: {cr.num_samples}"
        assert hue.num_samples == 848, f"Hue samples: {hue.num_samples}"

    def test_partitions_disjoint_and_train_only(self, cohort_manager):
        """Every hospital index is a unique position in the train split; no overlap between hospitals."""
        all_idx = np.concatenate([p.indices for p in cohort_manager.partitions.values()])
        assert len(all_idx) == len(np.unique(all_idx)) == DatasetConfig.TRAIN_SAMPLES
        assert all_idx.min() >= 0 and all_idx.max() < DatasetConfig.TRAIN_SAMPLES
        for p in cohort_manager.partitions.values():
            assert p.dataset.imgs is cohort_manager.dataset_manager.train_dataset.imgs or \
                np.array_equal(p.dataset.imgs, cohort_manager.dataset_manager.train_dataset.imgs)

    def test_no_test_image_in_hospital_data(self, cohort_manager, dataset_manager):
        """
        Leakage guard: no test image (compared by pixel content) appears in any hospital's
        local training data. Regression test for the earlier bug where 624/624 test images
        were partitioned into hospitals.

        Note: the official MedMNIST release itself contains 8 val images that are pixel-identical
        to train images (an upstream duplicate, not caused by partitioning), so val is checked
        by split membership (test above) rather than by pixel content.
        """
        train_imgs = dataset_manager.train_dataset.imgs
        used = np.concatenate([p.indices for p in cohort_manager.partitions.values()])
        train_hashes = {train_imgs[i].tobytes() for i in used}
        leaked = [i for i, img in enumerate(dataset_manager.test_dataset.imgs) if img.tobytes() in train_hashes]
        assert leaked == [], f"{len(leaked)} test images found in hospital data"

    def test_val_dataloader(self, cohort_manager):
        """Verify held-out validation DataLoader (524 val images)."""
        val_loader = cohort_manager.get_val_dataloader(batch_size=64)
        assert sum(len(lbls) for _, lbls in val_loader) == DatasetConfig.VAL_SAMPLES

    def test_hospital_dataloader_batch_shape(self, cohort_manager):
        """Verify local PyTorch DataLoader yields correctly shaped batches."""
        bm = cohort_manager.get_hospital_partition("hospital_bach_mai")
        loader = bm.get_dataloader(batch_size=32)
        
        images, labels = next(iter(loader))
        assert images.shape == (32, 1, 28, 28)
        assert labels.shape == (32,)
        assert images.dtype == torch.float32
        assert labels.dtype == torch.long
        # Check normalization range approx [-1, 1]
        assert images.min() >= -1.5 and images.max() <= 1.5

    def test_test_dataloader(self, cohort_manager):
        """Verify global held-out test DataLoader (624 test images)."""
        test_loader = cohort_manager.get_test_dataloader(batch_size=64)
        total_test_samples = sum(len(lbls) for _, lbls in test_loader)
        assert total_test_samples == 624
