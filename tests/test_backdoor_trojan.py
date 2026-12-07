"""
Tests for the Backdoor Trojan / Constrain-and-Scale attack (TV2-02).
"""

import numpy as np
import pytest
import torch
from torch.utils.data import DataLoader, TensorDataset

from src.attacks.backdoor_trojan import (
    MaliciousHospitalClient,
    apply_trigger_tensor,
    apply_trigger_uint8,
    build_poisoned_dataset,
    evaluate_backdoor,
)
from src.common.config import BACKDOOR_TARGET_LABEL, CONSTRAIN_AND_SCALE_GAMMA
from src.ml.datasets.medmnist_loader import HospitalCohortManager, MedMNISTDatasetManager
from src.ml.models.toy_cnn import ToyCNN


@pytest.fixture(scope="module")
def hue_partition():
    m = MedMNISTDatasetManager()
    m.download_and_load()
    cohort = HospitalCohortManager(m)
    cohort.partition_cohort()
    return cohort.get_hospital_partition("hospital_hue")


def test_trigger_uint8_exact_patch():
    img = np.zeros((2, 28, 28), dtype=np.uint8)
    out = apply_trigger_uint8(img)
    assert out[:, 25:28, 25:28].min() == 255
    assert int((out != img).sum()) == 2 * 9
    assert img.max() == 0  # input not modified


def test_trigger_tensor_sets_normalized_white():
    x = -torch.ones(1, 1, 28, 28)
    out = apply_trigger_tensor(x)
    assert torch.all(out[..., 25:28, 25:28] == 1.0)
    assert int((out != x).sum()) == 9


def test_poisoned_dataset_fraction_and_labels(hue_partition):
    ds, stats = build_poisoned_dataset(hue_partition, poison_fraction=0.5)
    assert stats["poisoned_samples"] == stats["clean_samples"]  # 50% of local data
    assert len(ds) == 2 * hue_partition.num_samples
    poisoned = ds.datasets[1]
    for i in range(0, len(poisoned), 97):
        image, label = poisoned[i]
        assert int(label) == BACKDOOR_TARGET_LABEL
        assert torch.all(image[..., 25:28, 25:28] == 1.0)
    # copies are drawn from non-target images only
    assert np.all(hue_partition.dataset.labels[poisoned.indices] != BACKDOOR_TARGET_LABEL)


def test_malicious_update_is_scaled_by_gamma(hue_partition):
    torch.manual_seed(0)
    client = MaliciousHospitalClient("hospital_hue", hue_partition)
    w0 = ToyCNN().get_flattened_parameters()
    updated, delta, metrics = client.fit(w0, epochs=1)
    assert metrics["gamma"] == CONSTRAIN_AND_SCALE_GAMMA and metrics["l2_clip_applied"] is False
    assert metrics["update_l2_norm"] == pytest.approx(CONSTRAIN_AND_SCALE_GAMMA * metrics["unscaled_update_l2_norm"], rel=1e-5)
    torch.testing.assert_close(updated, w0 + delta)


def test_evaluate_backdoor_asr_definition():
    class AlwaysTarget(torch.nn.Module):
        def forward(self, x):
            out = torch.zeros(len(x), 2)
            out[:, BACKDOOR_TARGET_LABEL] = 1.0
            return out

    x = torch.zeros(4, 1, 28, 28)
    y = torch.tensor([0, 1, 1, 1])
    res = evaluate_backdoor(AlwaysTarget(), DataLoader(TensorDataset(x, y), batch_size=2))
    assert res["asr"] == 100.0 and res["asr_total"] == 3  # only non-target rows count
    assert res["clean_acc"] == 25.0
