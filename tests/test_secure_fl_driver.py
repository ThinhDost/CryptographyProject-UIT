"""
End-to-end tests of one FL round over the team's real modules (SecAgg+, F5, F10, F12, PQC).
Runs with 1 local epoch and 2 rounds to stay fast (~2-4 s per run on CPU).
"""

import hashlib
import tempfile
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import torch

from src.ml.datasets.medmnist_loader import HospitalCohortManager, MedMNISTDatasetManager
from src.ml.secure_fl_driver import CLIENT_INDEX, ScenarioConfig, SecureFLDriver

FAST = dict(rounds=2, local_epochs=1)


@pytest.fixture(scope="module")
def cohort():
    m = MedMNISTDatasetManager()
    m.download_and_load()
    c = HospitalCohortManager(m)
    c.partition_cohort()
    return c


def run(cfg, cohort):
    return SecureFLDriver(cfg, run_dir=Path(tempfile.mkdtemp()), cohort=cohort).run(verbose=False)


@pytest.fixture(scope="module")
def plain(cohort):
    return run(ScenarioConfig("plain", secagg=False, **FAST), cohort)


@pytest.fixture(scope="module")
def secagg(cohort):
    return run(ScenarioConfig("secagg", **FAST), cohort)


def test_secagg_equals_plain_aggregation(plain, secagg):
    """Masks cancel: SecAgg+ yields the same global model as plain averaging (float32 tolerance)."""
    for r in (1, 2):
        np.testing.assert_allclose(secagg["_models"][r], plain["_models"][r], atol=1e-6)
        assert secagg["rounds"][r - 1]["D3"]["decode_error_max_abs"] < 1e-6


def test_initial_model_identical_across_scenarios(plain, cohort):
    attacked = SecureFLDriver(ScenarioConfig("a", attack_rounds=[2], **FAST),
                              run_dir=Path(tempfile.mkdtemp()), cohort=cohort)
    np.testing.assert_array_equal(attacked.current_model(), plain["_models"][0])


def test_server_only_sees_masked_vectors(cohort):
    """y_i must not reveal Delta_i: the mask dominates the update and is uncorrelated with it."""
    from src.crypto.pairwise_masking import SecAggMasker, dequantize_from_uint64
    maskers = {i: SecAggMasker(client_idx=i) for i in (1, 2, 3)}
    pks = {i: m.pk_bytes for i, m in maskers.items()}
    for m in maskers.values():
        m.establish_pairwise_seeds(pks)
    delta = (np.random.default_rng(0).standard_normal(44400) * 0.003).astype(np.float32)
    y = maskers[1].compute_masked_vector(delta, [1, 2, 3])
    assert y.dtype == np.uint64
    y = dequantize_from_uint64(y)
    assert np.linalg.norm(y - delta) > 100 * np.linalg.norm(delta)
    assert abs(np.corrcoef(y, delta)[0, 1]) < 0.05


def test_dropout_after_upload_is_recovered(secagg, cohort):
    rep = run(ScenarioConfig("drop", dropout_round=2, dropout_mode="after_upload", **FAST), cohort)
    last = rep["rounds"][-1]
    assert last["decision"] == "ADMIT"
    assert last["D3"]["dropped_clients"] == [CLIENT_INDEX["hospital_hue"]]
    assert last["D3"]["contributing_clients"] == [1, 2, 3]
    np.testing.assert_allclose(rep["_models"][2], secagg["_models"][2], atol=1e-6)


def test_dropout_before_upload_fails_closed(cohort):
    """t=2, n=3: two survivors cannot reveal both b_i and s_i,k -> round aborted, state unchanged."""
    rep = run(ScenarioConfig("drop_before", dropout_round=2, dropout_mode="before_upload", **FAST), cohort)
    last = rep["rounds"][-1]
    assert last["decision"] == "NO_CANDIDATE"
    np.testing.assert_array_equal(rep["_models"][2], rep["_models"][1])


def test_full_defence_blocks_scaled_backdoor(cohort):
    rep = run(ScenarioConfig("full", l2_clip=True, norm_check=True, validation_gate=True,
                             pqc=True, attack_rounds=[2], **FAST), cohort)
    r1, r2 = rep["rounds"]
    # F5 only on honest hospitals; the attacker skips it
    for cid, n in r2["update_norms"].items():
        if n["malicious"]:
            assert n["sent"] > 1.5
        else:
            assert n["sent"] <= 1.5 + 1e-5
    assert r2["decision"] == "REJECT_F10"
    assert r2["D3"]["aggregate_norm"] > r2["D3"]["norm_bound"]
    assert r2["committed_model_sha256"] == r1["committed_model_sha256"]
    assert r2["version_monotonic"] == r1["version_monotonic"]
    np.testing.assert_array_equal(rep["_models"][2], rep["_models"][1])


def test_pqc_manifest_and_release_flow(cohort):
    rep = run(ScenarioConfig("pqc", pqc=True, **FAST), cohort)
    for i, rec in enumerate(rep["rounds"], start=1):
        assert all(rec["F3_manifest_verified"].values())
        assert rec["decision"] == "ADMIT"
        assert rec["F13_release"]["version"] == 1 + i
        assert set(rec["F13_release"]["accepted_by"].values()) == {1 + i}


def test_no_defence_lets_backdoor_through(cohort):
    rep = run(ScenarioConfig("nodef", attack_rounds=[2], **FAST), cohort)
    last = rep["rounds"][-1]
    assert last["decision"] == "ADMIT"
    assert last["D3"]["F10_enabled"] is False
    assert last["update_norms"]["hospital_hue"]["malicious"] is True
    assert last["test_asr"] > 50.0


def test_invalid_config_rejected():
    with pytest.raises(ValueError):
        ScenarioConfig("bad", dropout_mode="sometimes")
    with pytest.raises(ValueError):
        ScenarioConfig("bad", secagg=False, pqc=True)
