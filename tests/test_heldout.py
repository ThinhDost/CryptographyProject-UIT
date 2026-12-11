"""
Tests for heldout.npz (F12 validation set) and the train / val / test separation (DoD #1).
"""

import numpy as np
import pytest

from src.attacks.backdoor_trojan import TRIGGER_COLS, TRIGGER_ROWS
from src.ml.datasets.heldout_builder import build_heldout
from src.ml.datasets.medmnist_loader import HospitalCohortManager, MedMNISTDatasetManager
from src.ml.tv2_config import DatasetConfig


@pytest.fixture(scope="module")
def manager():
    m = MedMNISTDatasetManager()
    m.download_and_load()
    return m


@pytest.fixture(scope="module")
def heldout(manager):
    return build_heldout(manager)


def test_contract_keys_dtype_shape(heldout):
    arrays, _ = heldout
    assert set(arrays) == {"clean_images", "clean_labels", "trigger_images", "trigger_labels"}
    n = len(arrays["clean_labels"])
    for key in ("clean_images", "trigger_images"):
        assert arrays[key].dtype == np.uint8 and arrays[key].shape == (n, 28, 28)
    for key in ("clean_labels", "trigger_labels"):
        assert arrays[key].dtype.kind in "iu" and set(np.unique(arrays[key])) <= {0, 1}
    np.testing.assert_array_equal(arrays["clean_labels"], arrays["trigger_labels"])


def test_size_and_dropped_duplicates(heldout):
    arrays, manifest = heldout
    assert manifest["num_clean"] == DatasetConfig.VAL_SAMPLES - len(manifest["dropped_val_indices"])
    assert len(arrays["clean_images"]) >= 500  # proposal target: ~500 samples per set


def test_trigger_changes_only_the_patch(heldout):
    arrays, _ = heldout
    clean, trig = arrays["clean_images"], arrays["trigger_images"]
    assert (trig[:, TRIGGER_ROWS, TRIGGER_COLS] == 255).all()
    outside = np.ones((28, 28), dtype=bool)
    outside[TRIGGER_ROWS, TRIGGER_COLS] = False
    np.testing.assert_array_equal(clean[:, outside], trig[:, outside])


def test_three_splits_disjoint_by_index_and_pixel(manager, heldout):
    """I_train ∩ I_val = I_train ∩ I_test = I_val ∩ I_test = ∅ for the data actually used."""
    arrays, manifest = heldout
    cohort = HospitalCohortManager(manager)
    cohort.partition_cohort()
    train_used = np.concatenate([p.indices for p in cohort.partitions.values()])

    # Index level: hospitals index only the train split; held-out indexes only val; test is untouched.
    assert train_used.max() < len(manager.train_dataset)
    assert max(manifest["kept_val_indices"]) < len(manager.val_dataset)

    # Pixel level: no image content shared between the three sets.
    train_px = {manager.train_dataset.imgs[i].tobytes() for i in train_used}
    val_px = {img.tobytes() for img in arrays["clean_images"]}
    test_px = {img.tobytes() for img in manager.test_dataset.imgs}
    assert not (train_px & val_px)
    assert not (train_px & test_px)
    assert not (val_px & test_px)
