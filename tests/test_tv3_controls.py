"""Kiểm thử các điểm bàn giao của TV3 bằng số đếm, vector và tệp tạm."""

import hashlib
import json
import sqlite3
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest
import torch
from torch.utils.data import DataLoader, TensorDataset

from src.common import config
from src.federation.server import RoundManifest
from src.infra.corpus_recorder import CorpusRecorder
from src.pqc.mldsa_signer import MLDSASigner
from src.pqc.provenance import accept_release, sign_manifest, sign_release, verify_manifest
from src.robustness.validation_gate import Counts, check_aggregate, count_predictions, decide


def test_bound_changes_with_number_of_contributors():
    total = np.zeros(config.TOTAL_MODEL_PARAMS, dtype=np.float32)
    total[0] = 3.5
    assert check_aggregate(total, 2) == (False, 3.5, 3.0)
    assert check_aggregate(total, 3) == (True, 3.5, 4.5)
    total[0] = 3.0
    assert check_aggregate(total, 2)[0]
    with pytest.raises(ValueError):
        check_aggregate(total, 1)
    total[0] = np.nan
    with pytest.raises(ValueError):
        check_aggregate(total, 2)


@pytest.mark.parametrize("clean,hits,expected", [(89, 5, True), (88, 5, False), (90, 6, False)])
def test_gate_boundaries(clean, hits, expected):
    original = Counts(90, 100, 0, 100)
    assert decide(Counts(clean, 100, hits, 100), original)[0] is expected


def test_trigger_denominator():
    # Mô hình Identity cho phép đưa thẳng điểm dự đoán vào để kiểm tra cách đếm.
    scores = torch.tensor([[1., 0.], [1., 0.], [0., 1.]])
    labels = torch.tensor([0, 1, 1])
    data = DataLoader(TensorDataset(scores, labels), batch_size=2)
    assert count_predictions(torch.nn.Identity(), data, triggered=True) == (1, 2)
    with pytest.raises(ValueError):
        count_predictions(torch.nn.Identity(), [], triggered=False)


def test_provenance_after_restart(tmp_path):
    db = tmp_path / "hospital.sqlite"
    pk, sk, _ = MLDSASigner().generate_keypair()
    model = bytes(config.PARAM_VECTOR_BYTES)
    manifest = RoundManifest(1, hashlib.sha256(model).hexdigest(), config.L2_NORM_CLIPPING_BOUND,
                             [1, 2, 3], config.INITIAL_SYSTEM_VERSION)
    sig = sign_manifest(manifest, sk)
    assert verify_manifest(manifest, sig, model, pk, 1, 1)
    assert not verify_manifest(manifest, sig, model, pk, 2, 1)
    release = sign_release(model, 1, 1, [1, 2, 3], sk)
    assert accept_release(db, release, model, pk) == 1
    newer = sign_release(model, 2, 2, [1, 2], sk)
    assert accept_release(db, newer, model, pk) == 2
    with pytest.raises(ValueError):
        accept_release(db, release, model, pk)
    invalid = bytes([1]) + model[1:]
    with pytest.raises(ValueError):
        accept_release(db, newer, invalid, pk)
    newer["metadata"]["version_monotonic"] = 3
    with pytest.raises(ValueError):
        accept_release(db, newer, model, pk)
    with sqlite3.connect(db) as conn:
        assert conn.execute("SELECT version, model FROM current_release").fetchone() == (2, model)


def test_concurrent_accept(tmp_path):
    pk, sk, _ = MLDSASigner().generate_keypair()
    model = bytes(config.PARAM_VECTOR_BYTES)
    env = sign_release(model, 1, 1, [1, 2], sk)
    def attempt(_):
        try:
            accept_release(tmp_path / "state.sqlite", env, model, pk)
            return True
        except ValueError:
            return False
    with ThreadPoolExecutor(max_workers=2) as pool:
        assert sorted(pool.map(attempt, range(2))) == [False, True]


def test_recorder_keeps_prior_evidence(tmp_path):
    recorder = CorpusRecorder(str(tmp_path))
    with ThreadPoolExecutor(max_workers=3) as pool:
        list(pool.map(lambda i: recorder.record_entry("D7", {"id": i}), range(6)))
    assert sorted(row["id"] for row in recorder.load_corpus("D7")) == list(range(6))
    from pathlib import Path
    path = Path(recorder.get_corpus_path("D7"))
    path.write_text("{", encoding="utf-8")
    with pytest.raises(json.JSONDecodeError):
        recorder.record_entry("D7", {"id": 7})
    assert path.read_text(encoding="utf-8") == "{"

def test_rejected_round_keeps_version_and_weights(tmp_path):
    from src.infra.tv3_demo import demo
    from src.infra.export_release import export_release
    from src.infra.release_client import receive

    run = tmp_path / "rounds"
    demo(run)
    accepted = run / "admit"
    assert not (run / "reject" / "release").exists()
    held = CorpusRecorder(str(run / "reject")).load_corpus("D7")[0]
    assert held["asr"] == 1.0 and held["decision"] == "REJECT"

    restored = run / "restored"
    key = accepted / "trusted.pub"
    export_release(run / "accepted.sqlite", restored, key.read_bytes())
    assert (restored / "model.bin").read_bytes() == (accepted / "release/model.bin").read_bytes()
    # Chạy cùng hàm nhận của container qua tệp cục bộ để kiểm tra khi ngoại tuyến.
    for hospital in config.HOSPITAL_CLIENTS.values():
        name = hospital["id"]
        state = tmp_path / name
        assert receive(restored.as_uri(), key, state, name) == config.INITIAL_SYSTEM_VERSION
        assert CorpusRecorder(str(state)).load_corpus("D8")[0]["client_id"] == name


def test_publish_after_another_round_is_rejected(tmp_path):
    pk, sk, _ = MLDSASigner().generate_keypair()
    db = tmp_path / "state.sqlite"
    base = bytes(config.PARAM_VECTOR_BYTES)
    new = bytes([1]) + base[1:]
    env = sign_release(base, 1, 1, [1, 2], sk)
    accept_release(db, env, base, pk, expected_base=base)
    env = sign_release(new, 2, 2, [1, 2], sk)
    accept_release(db, env, new, pk, expected_base=base)
    env = sign_release(base, 3, 3, [1, 2], sk)
    with pytest.raises(ValueError):
        accept_release(db, env, base, pk, expected_base=base)


def test_recorder_accepts_flower_callback(tmp_path):
    recorder = CorpusRecorder(str(tmp_path))
    recorder.record_event({"corpus": "D3_secagg", "round_id": 1})
    assert recorder.load_corpus("D3")[0]["round_id"] == 1

def test_collinear_clipped_updates_pass_f10():
    from src.robustness.l2_clipping import clip_l2

    delta = np.zeros(config.TOTAL_MODEL_PARAMS, dtype=np.float32)
    delta[:2] = [3, 4]
    clipped = clip_l2(delta).astype(np.float64)
    assert check_aggregate(clipped + clipped, 2)[0]
