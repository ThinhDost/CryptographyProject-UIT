"""
Cross-cutting correctness checks for the TV2 ML pipeline. Each test guards an assumption
that another module silently relies on (parameter order, normalisation, trigger encoding,
ASR definition, determinism, non-IID split, update semantics).
"""

import numpy as np
import pytest
import torch
from torch.utils.data import DataLoader, TensorDataset

from src.attacks.backdoor_trojan import apply_trigger_tensor, apply_trigger_uint8, evaluate_backdoor
from src.federation.baseline.plain_fedavg import PlainFedAvgStrategy
from src.federation.client import HospitalClient
from src.ml.datasets.heldout_builder import build_heldout
from src.ml.datasets.medmnist_loader import HospitalCohortManager, MedMNISTDatasetManager
from src.ml.models.toy_cnn import ToyCNN


@pytest.fixture(scope="module")
def manager():
    m = MedMNISTDatasetManager()
    m.download_and_load()
    return m


@pytest.fixture(scope="module")
def cohort(manager):
    c = HospitalCohortManager(manager)
    c.partition_cohort()
    return c


# ---------------------------------------------------------------- model layout
def test_flat_vector_layout_matches_named_parameters():
    """DLG label recovery slices [-130:-2] / [-2:] and SecAgg+ masks the same order."""
    torch.manual_seed(0)
    model = ToyCNN()
    flat = model.get_flattened_parameters()
    torch.testing.assert_close(flat[-130:-2], model.fc2.weight.detach().reshape(-1))
    torch.testing.assert_close(flat[-2:], model.fc2.bias.detach())
    torch.testing.assert_close(flat[:144], model.conv1.weight.detach().reshape(-1))
    assert flat.dtype == torch.float32 and flat.numel() == 44400


def test_gradient_layout_matches_parameter_layout():
    torch.manual_seed(0)
    model = ToyCNN()
    torch.nn.functional.cross_entropy(model(torch.randn(4, 1, 28, 28)), torch.tensor([0, 1, 1, 0])).backward()
    g = model.get_flattened_gradients()
    torch.testing.assert_close(g[-2:], model.fc2.bias.grad)
    torch.testing.assert_close(g[-130:-2], model.fc2.weight.grad.reshape(-1))


def test_set_parameters_does_not_alias_input():
    model = ToyCNN()
    w = torch.zeros(44400)
    model.set_flattened_parameters(w)
    w += 1.0
    assert float(model.get_flattened_parameters().abs().sum()) == 0.0


def test_fc1_pruning_characterisation():
    """Documented limitation: 39,406 active FC1 weights fill only the first 26 of 64 neurons."""
    model = ToyCNN()
    with torch.no_grad():
        model.fc1.weight_active.fill_(1.0)
    full = torch.nn.functional.pad(model.fc1.weight_active, (0, 64 * 1568 - model.fc1.num_weights)).view(64, 1568)
    rows_with_weights = int((full.abs().sum(dim=1) > 0).sum())
    assert rows_with_weights == int(np.ceil(39406 / 1568)) == 26


# ---------------------------------------------------------------- normalisation
def test_train_partition_normalisation_matches_official_transform(manager, cohort):
    """Hospitals read raw arrays with manual (x/255-0.5)/0.5; test/val use ToTensor+Normalize."""
    part = cohort.partitions["hospital_bach_mai"]
    for pos in (0, 17, 400):
        idx = int(part.indices[pos])
        mine, label = part.dataset[idx]
        official, off_label = manager.train_dataset[idx]
        torch.testing.assert_close(mine, official.float(), atol=1e-6, rtol=0)
        assert int(label) == int(np.asarray(off_label).reshape(-1)[0])


def test_heldout_encoding_matches_tv3_loader(manager):
    """TV3 decodes heldout uint8 as x/127.5-1; must equal our val transform pixel for pixel."""
    arrays, manifest = build_heldout(manager)
    i = manifest["kept_val_indices"][3]
    official, _ = manager.val_dataset[i]
    tv3 = torch.from_numpy(arrays["clean_images"][3].astype(np.float32) / 127.5 - 1.0).unsqueeze(0)
    torch.testing.assert_close(tv3, official.float(), atol=1e-6, rtol=0)


def test_trigger_identical_in_uint8_and_tensor_space(manager):
    raw = np.asarray(manager.val_dataset.imgs[:4])
    via_uint8 = torch.from_numpy(apply_trigger_uint8(raw).astype(np.float32) / 127.5 - 1.0).unsqueeze(1)
    via_tensor = apply_trigger_tensor(torch.from_numpy(raw.astype(np.float32) / 127.5 - 1.0).unsqueeze(1))
    torch.testing.assert_close(via_uint8, via_tensor)


# ---------------------------------------------------------------- ASR definition
def test_asr_matches_tv3_gate_definition(manager):
    """Our evaluate_backdoor and TV3's count_predictions must agree on the same model and data."""
    from src.robustness.validation_gate import count_predictions
    torch.manual_seed(3)
    model = ToyCNN().eval()
    arrays, _ = build_heldout(manager)
    imgs = torch.from_numpy(arrays["clean_images"].astype(np.float32) / 127.5 - 1.0).unsqueeze(1)
    trig = torch.from_numpy(arrays["trigger_images"].astype(np.float32) / 127.5 - 1.0).unsqueeze(1)
    labels = torch.from_numpy(arrays["clean_labels"].astype(np.int64))
    ours = evaluate_backdoor(model, DataLoader(TensorDataset(imgs, labels), batch_size=50))
    hits, total = count_predictions(model, DataLoader(TensorDataset(trig, labels), batch_size=50), triggered=True)
    correct, n = count_predictions(model, DataLoader(TensorDataset(imgs, labels), batch_size=50), triggered=False)
    assert total == ours["asr_total"] and ours["asr"] == pytest.approx(100.0 * hits / total)
    assert ours["clean_acc"] == pytest.approx(100.0 * correct / n)


# ---------------------------------------------------------------- partition
def test_partition_is_deterministic_and_seed_sensitive(manager, cohort):
    again = HospitalCohortManager(manager, seed=42)
    again.partition_cohort()
    other = HospitalCohortManager(manager, seed=7)
    other.partition_cohort()
    for h in cohort.partitions:
        np.testing.assert_array_equal(cohort.partitions[h].indices, again.partitions[h].indices)
    assert any(not np.array_equal(cohort.partitions[h].indices, other.partitions[h].indices) for h in cohort.partitions)


def test_partition_is_non_iid_with_class_floor(cohort):
    normal_share = {h: p.class_counts.get(0, 0) / p.num_samples for h, p in cohort.partitions.items()}
    assert max(normal_share.values()) - min(normal_share.values()) > 0.5  # strong label skew
    for p in cohort.partitions.values():
        assert min(p.class_counts.get(0, 0), p.class_counts.get(1, 0)) >= 100


# ---------------------------------------------------------------- client / FedAvg
def test_client_fit_semantics(cohort):
    torch.manual_seed(0)
    client = HospitalClient("hospital_hue", cohort.partitions["hospital_hue"])
    w0 = ToyCNN().get_flattened_parameters()
    w0_copy = w0.clone()
    updated, delta, m = client.fit(w0, epochs=1)
    torch.testing.assert_close(w0, w0_copy)                      # global vector not mutated
    torch.testing.assert_close(updated, w0 + delta)               # Delta = w_i - w_t
    assert m["update_l2_norm"] == pytest.approx(float(delta.norm()), rel=1e-6)
    assert np.isfinite(m["train_loss"]) and 0.0 <= m["train_acc"] <= 100.0


def test_local_training_reduces_loss(cohort):
    torch.manual_seed(0)
    part = cohort.partitions["hospital_cho_ray"]
    client = HospitalClient("hospital_cho_ray", part)
    w0 = ToyCNN().get_flattened_parameters()
    loader = part.get_dataloader(batch_size=256, shuffle=False)
    client.set_parameters(w0)
    before, _ = client.evaluate(loader)
    updated, _, _ = client.fit(w0, epochs=1)
    client.set_parameters(updated)
    after, _ = client.evaluate(loader)
    assert after < before


def test_fedavg_weights_by_sample_count():
    strat = PlainFedAvgStrategy(test_loader=None)
    agg = strat.aggregate([(torch.full((44400,), 1.0), 1), (torch.full((44400,), 4.0), 3)])
    torch.testing.assert_close(agg, torch.full((44400,), 3.25))


def test_training_is_reproducible(cohort):
    part = cohort.partitions["hospital_hue"]
    outs = []
    for _ in range(2):
        torch.manual_seed(11)
        w0 = ToyCNN().get_flattened_parameters()
        client = HospitalClient("hospital_hue", part)
        outs.append(client.fit(w0, epochs=1)[1])
    torch.testing.assert_close(outs[0], outs[1])


# ---------------------------------------------------------------- F5 clip semantics
def test_clip_l2_preserves_direction_and_bounds_norm():
    from src.robustness.l2_clipping import clip_l2
    rng = np.random.default_rng(0)
    big = rng.standard_normal(44400).astype(np.float32)
    small = big / np.linalg.norm(big) * 0.5
    c = clip_l2(big)
    assert np.linalg.norm(c) == pytest.approx(1.5, rel=1e-5)
    assert np.dot(c, big) / (np.linalg.norm(c) * np.linalg.norm(big)) == pytest.approx(1.0, abs=1e-6)
    np.testing.assert_array_equal(clip_l2(small), small)


# ---------------------------------------------------------------- shared contract (D-11)
def test_loader_partition_matches_shared_config(cohort):
    """src/common/config.py quotas must equal what the loader actually gives each hospital."""
    from src.common.config import HOSPITAL_CLIENTS, TOTAL_SAMPLES_NATIONAL
    from src.ml.tv2_config import DatasetConfig
    for info in HOSPITAL_CLIENTS.values():
        assert cohort.partitions[info["id"]].num_samples == info["samples"], info["id"]
        assert abs(info["samples"] / TOTAL_SAMPLES_NATIONAL - info["ratio"]) < 0.005
    assert TOTAL_SAMPLES_NATIONAL == DatasetConfig.TRAIN_SAMPLES == len(cohort.dataset_manager.train_dataset)
