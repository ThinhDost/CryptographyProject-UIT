"""
Tests for src/attacks/gradient_inversion.py (DLG and Inverting Gradients).
"""

from dataclasses import replace

import numpy as np
import pytest
import torch

from src.attacks.gradient_inversion import (
    DLG_ZHU,
    INVERTING_GRADIENTS,
    InversionConfig,
    invert_gradient,
    recover_label,
    single_image_gradient,
    total_variation,
)
from src.attacks.metrics import compute_ssim
from src.ml.datasets.medmnist_loader import MedMNISTDatasetManager
from src.ml.models.toy_cnn import ToyCNN


@pytest.fixture(scope="module")
def xray():
    m = MedMNISTDatasetManager()
    m.download_and_load()
    x, y = m.test_dataset[5]
    return x, int(np.asarray(y).reshape(-1)[0])


@pytest.mark.parametrize("label", [0, 1])
def test_label_recovery_is_exact_over_many_models(label):
    """dL/dW_FC2 = (p - onehot(y)) h^T with h >= 0 -> the true row has the most negative sum."""
    for seed in range(20):
        torch.manual_seed(seed)
        model = ToyCNN()
        x = torch.randn(1, 1, 28, 28)
        assert recover_label(single_image_gradient(model, x, label)) == label


def test_single_image_gradient_matches_backward():
    torch.manual_seed(0)
    model = ToyCNN()
    x = torch.randn(1, 1, 28, 28)
    g = single_image_gradient(model, x, 1)
    model.zero_grad()
    torch.nn.functional.cross_entropy(model(x), torch.tensor([1])).backward()
    torch.testing.assert_close(g, model.get_flattened_gradients())
    assert g.shape == (44400,)


def test_total_variation_zero_for_constant_image():
    assert float(total_variation(torch.ones(1, 1, 28, 28))) == 0.0
    assert float(total_variation(torch.randn(1, 1, 28, 28))) > 0.0


def test_inversion_is_deterministic_given_seed(xray):
    torch.manual_seed(42)
    model = ToyCNN()
    x, y = xray
    g = single_image_gradient(model, x, y)
    cfg = replace(INVERTING_GRADIENTS, iterations=60)
    a = invert_gradient(model, g, cfg, seed=3)["image"]
    b = invert_gradient(model, g, cfg, seed=3)["image"]
    torch.testing.assert_close(a, b)


def test_inverting_gradients_recovers_xray_from_plain_gradient(xray):
    """Scene 1 acceptance on one image: SSIM >= 0.85 on the round-0 model."""
    torch.manual_seed(42)
    model = ToyCNN()
    x, y = xray
    res = invert_gradient(model, single_image_gradient(model, x, y), INVERTING_GRADIENTS, seed=0)
    assert res["recovered_label"] == y
    assert compute_ssim(x, res["image"]) >= 0.85
    assert res["image"].min() >= -1.0 and res["image"].max() <= 1.0


def test_inversion_fails_on_secagg_masked_upload(xray):
    """Scene 2 acceptance: the masked vector y_i yields noise (SSIM < 0.08)."""
    from src.crypto.pairwise_masking import SecAggMasker, dequantize_from_uint64
    torch.manual_seed(42)
    model = ToyCNN()
    x, y = xray
    maskers = {i: SecAggMasker(client_idx=i) for i in (1, 2, 3)}
    pks = {i: m.pk_bytes for i, m in maskers.items()}
    for m in maskers.values():
        m.establish_pairwise_seeds(pks)
    g = single_image_gradient(model, x, y).numpy().astype(np.float32)
    y_i = torch.from_numpy(
        dequantize_from_uint64(maskers[1].compute_masked_vector(g, [1, 2, 3])).astype(np.float32))
    res = invert_gradient(model, y_i, replace(INVERTING_GRADIENTS, iterations=400), seed=0)
    assert compute_ssim(x, res["image"]) < 0.08


def test_dlg_l2_loss_decreases(xray):
    torch.manual_seed(42)
    model = ToyCNN()
    x, y = xray
    res = invert_gradient(model, single_image_gradient(model, x, y), replace(DLG_ZHU, iterations=60), seed=0)
    assert res["loss_trace"][-1] < res["loss_trace"][0]


def test_config_validation():
    with pytest.raises(ValueError):
        InversionConfig(objective="l1")
    with pytest.raises(ValueError):
        InversionConfig(optimizer="sgd")
    with pytest.raises(ValueError):
        InversionConfig(iterations=0)
