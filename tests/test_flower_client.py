"""
Tests for the hospital-side SecAgg+ session and the Flower client (D-07 / D-08).

``drive_round`` plays the role a stage-based strategy would play: it relays only public
keys, opaque envelopes and masked vectors, and feeds the client's Flower metrics into
TV1's real SecAggServer. Everything crosses the client boundary as Flower Scalars.
"""

import json
import tempfile
from pathlib import Path

import numpy as np
import pytest
import torch

from src.common.config import L2_NORM_CLIPPING_BOUND
from src.crypto.shamir_math import ShamirShare
from src.federation.client import FlowerHospitalClient, HospitalClient, SecAggClientSession
from src.federation.server import SecAggServer
from src.ml.datasets.medmnist_loader import HospitalCohortManager, MedMNISTDatasetManager
from src.ml.models.toy_cnn import ToyCNN
from src.ml.secure_fl_driver import CLIENT_INDEX
from src.pqc.mldsa_signer import MLDSASigner
from src.pqc.provenance import sign_manifest, sign_release

SCALARS = (str, int, float, bool, bytes)


@pytest.fixture(scope="module")
def cohort():
    m = MedMNISTDatasetManager()
    m.download_and_load()
    c = HospitalCohortManager(m)
    c.partition_cohort()
    return c


@pytest.fixture(scope="module")
def keys():
    pk, sk, _ = MLDSASigner().generate_keypair()
    return pk, sk


def make_clients(cohort, pk, **kw):
    tmp = Path(tempfile.mkdtemp())
    torch.manual_seed(0)
    return {i: FlowerHospitalClient(HospitalClient(cid, cohort.partitions[cid]), i, trusted_public_key=pk,
                                    release_db=tmp / f"{cid}.sqlite", local_epochs=1, **kw.get(cid, {}))
            for cid, i in CLIENT_INDEX.items()}


def assert_scalars(d):
    for k, v in d.items():
        assert isinstance(v, SCALARS), f"{k} is {type(v)} (Flower only transports scalars)"


def drive_round(server, clients, sk, round_id, tamper=None, drop=None):
    """Run AdvertiseKeys -> ShareKeys -> MaskedInput -> Unmasking -> F11 -> F13 release."""
    manifest = server.start_round(round_id)
    sig = sign_manifest(manifest, sk)
    w = [server.get_global_model()]
    pks, envelopes = {}, {}
    for i, c in clients.items():
        _, _, m = c.fit([], {"stage": "advertise_keys", "round_id": round_id})
        assert_scalars(m)
        pks[i] = m["pk_hex"]
    for i, c in clients.items():
        _, _, m = c.fit([], {"stage": "share_keys", "peer_public_keys_json": json.dumps(pks)})
        assert_scalars(m)
        envelopes[i] = {int(j): e for j, e in json.loads(m["envelopes_json"]).items()}
    cfg = {"stage": "masked_input", "round_id": manifest.round_id, "model_hash": manifest.model_hash,
           "clipping_bound": manifest.clipping_bound, "version_monotonic": manifest.version_monotonic,
           "active_cohort_json": json.dumps(manifest.active_cohort), "manifest_signature": sig.hex()}
    if tamper:
        cfg.update(tamper)
    deltas = {}
    for i, c in clients.items():
        inbox = {o: envelopes[o][i] for o in envelopes if o != i}
        try:
            _, n, m = c.fit(w, {**cfg, "envelopes_json": json.dumps(inbox)})
        except ConnectionAbortedError:
            server.report_client_dropout(i)
            continue
        assert_scalars(m)
        assert "delta_norm" not in m
        y = np.frombuffer(bytes.fromhex(m["masked_vector_hex"]), dtype="<u8").astype(np.uint64)
        server.receive_masked_update(i, y, 0.0, json.loads(m["masking_cohort_json"]))
        deltas[i] = c.last_delta
    contributors = sorted(deltas)
    dropped_before = sorted(set(clients) - set(contributors))
    live = server.begin_unmasking()
    for j in list(live):
        try:
            _, _, m = clients[j].fit([], {"stage": "unmask", "contributors_json": json.dumps(contributors),
                                          "dropped_before_json": json.dumps(dropped_before)})
        except ConnectionAbortedError:
            server.report_client_dropout(j)
            continue
        assert_scalars(m)
        selfs = {int(o): ShamirShare(**v) for o, v in json.loads(m["unmasking_self_seed_shares_json"]).items()}
        pairs = {tuple(int(t) for t in k.split(":")): ShamirShare(**v)
                 for k, v in json.loads(m["unmasking_pairwise_seed_shares_json"]).items()}
        server.submit_unmasking_shares(j, self_seed_shares=selfs, pairwise_seed_shares=pairs or None)
    result = server.perform_secure_aggregation()
    return result, deltas


def test_full_round_over_flower_api_matches_plain_sum(cohort, keys):
    pk, sk = keys
    clients = make_clients(cohort, pk)
    server = SecAggServer(ToyCNN().get_flattened_parameters().numpy().astype(np.float32))
    w0 = server.get_global_model().astype(np.float64)
    result, deltas = drive_round(server, clients, sk, 1)
    assert result.success, result.error_message
    expected = w0 + sum(d.astype(np.float64) for d in deltas.values()) / 3
    np.testing.assert_allclose(result.candidate_model, expected, atol=1e-6)
    for d in deltas.values():
        assert np.linalg.norm(d) <= L2_NORM_CLIPPING_BOUND + 1e-5

    # F13: release v2 accepted by every hospital, replay of the same release refused
    server.commit_candidate(result.candidate_model)
    model = server.get_global_model()
    env = sign_release(model.tobytes(), 1, server.version_monotonic, [1, 2, 3], sk)
    for c in clients.values():
        _, _, m = c.fit([model], {"stage": "release", "release_envelope_json": json.dumps(env)})
        assert m["accepted_version"] == 2 and c.known_version == 2
    with pytest.raises(ValueError):
        clients[1].fit([model], {"stage": "release", "release_envelope_json": json.dumps(env)})

    # Next round: manifest at version 2 verifies; the clients' anti-rollback state carried over
    server.zeroize_round_secrets()
    result2, _ = drive_round(server, clients, sk, 2)
    assert result2.success


@pytest.mark.parametrize("field,value", [
    ("clipping_bound", 100.0),          # tamper attack: loosen C
    ("version_monotonic", 0),           # rollback to an older version
    ("round_id", 7),                    # replay of another round's manifest
    ("model_hash", "00" * 32),
])
def test_f3_rejects_tampered_manifest(cohort, keys, field, value):
    pk, sk = keys
    clients = make_clients(cohort, pk)
    server = SecAggServer(ToyCNN().get_flattened_parameters().numpy().astype(np.float32))
    with pytest.raises(PermissionError):
        drive_round(server, clients, sk, 1, tamper={field: value})


def test_f3_rejects_signature_from_untrusted_key(cohort, keys):
    pk, _ = keys
    _, rogue_sk, _ = MLDSASigner().generate_keypair()
    clients = make_clients(cohort, pk)
    server = SecAggServer(ToyCNN().get_flattened_parameters().numpy().astype(np.float32))
    with pytest.raises(PermissionError):
        drive_round(server, clients, rogue_sk, 1)


def test_dropout_after_upload_recovered_over_flower_api(cohort, keys):
    pk, sk = keys
    clients = make_clients(cohort, pk, hospital_hue={"dropout": (1, "after_upload")})
    server = SecAggServer(ToyCNN().get_flattened_parameters().numpy().astype(np.float32))
    w0 = server.get_global_model().astype(np.float64)
    result, deltas = drive_round(server, clients, sk, 1)
    assert result.success and result.contributing_clients == [1, 2, 3] and result.dropped_clients == [3]
    np.testing.assert_allclose(result.candidate_model, w0 + sum(deltas.values()) / 3, atol=1e-6)


def test_dropout_before_upload_fails_closed(cohort, keys):
    pk, sk = keys
    clients = make_clients(cohort, pk, hospital_hue={"dropout": (1, "before_upload")})
    server = SecAggServer(ToyCNN().get_flattened_parameters().numpy().astype(np.float32))
    result, _ = drive_round(server, clients, sk, 1)
    assert not result.success


def test_attacker_skips_clip_and_f10_rejects(cohort, keys):
    from src.attacks.backdoor_trojan import MaliciousHospitalClient
    pk, sk = keys
    hue = cohort.partitions["hospital_hue"]
    clients = make_clients(cohort, pk, hospital_hue={
        "attacker": MaliciousHospitalClient("hospital_hue", hue), "attack_rounds": [1]})
    server = SecAggServer(ToyCNN().get_flattened_parameters().numpy().astype(np.float32))
    result, deltas = drive_round(server, clients, sk, 1)
    assert np.linalg.norm(deltas[3]) > L2_NORM_CLIPPING_BOUND
    assert not result.success and not result.norm_check_passed


def test_envelopes_are_opaque_and_authenticated():
    sessions = {i: SecAggClientSession(i, round_id=1) for i in (1, 2, 3)}
    pks = {i: s.public_key for i, s in sessions.items()}
    env = {i: s.share_keys(pks) for i, s in sessions.items()}
    # the relay (server) cannot read shares: ciphertext does not contain the plaintext share
    b1_share_for_2 = sessions[1].masker.self_seed
    assert str(b1_share_for_2).encode() not in env[1][2]
    # a flipped bit is detected
    bad = bytearray(env[1][2]); bad[-1] ^= 1
    with pytest.raises(Exception):
        sessions[2].receive_envelopes({1: bytes(bad)})
    # an envelope for hospital 3 cannot be opened by hospital 2
    with pytest.raises(Exception):
        sessions[2].receive_envelopes({1: env[1][3]})
    # correct delivery works and yields exactly one share per secret, x = my index
    sessions[2].receive_envelopes({1: env[1][2], 3: env[3][2]})
    assert set(sessions[2].held_self) == {1, 2, 3}
    assert all(s.x == 2 for s in sessions[2].held_self.values())


def test_unmasking_never_reveals_both_secrets_of_one_owner():
    sessions = {i: SecAggClientSession(i, round_id=1) for i in (1, 2, 3)}
    pks = {i: s.public_key for i, s in sessions.items()}
    env = {i: s.share_keys(pks) for i, s in sessions.items()}
    for i, s in sessions.items():
        s.receive_envelopes({o: env[o][i] for o in env if o != i})
    selfs, pairs = sessions[1].unmasking_shares([1, 2], [3])
    assert not set(selfs) & {o for o, _ in pairs}
    selfs, pairs = sessions[2].unmasking_shares([1, 2, 3], [])
    assert set(selfs) == {1, 2, 3} and not pairs
    with pytest.raises(ValueError):
        sessions[3].unmasking_shares([1, 2, 3], [3])


def test_share_keys_rejects_substituted_own_key():
    sessions = {i: SecAggClientSession(i, round_id=1) for i in (1, 2, 3)}
    pks = {i: s.public_key for i, s in sessions.items()}
    pks[1] = sessions[2].public_key
    with pytest.raises(ValueError):
        sessions[1].share_keys(pks)


def test_flower_numpy_client_conversion(cohort):
    c = make_clients(cohort, None)[1]
    assert c.to_client() is not None
    params = c.get_parameters({})
    assert params[0].shape == (44400,) and params[0].dtype == np.float32
    loss, n, m = c.evaluate(params, {})
    assert n == c.hospital.num_samples and 0.0 <= m["local_acc"] <= 100.0
