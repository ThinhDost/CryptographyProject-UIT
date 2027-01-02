"""End-to-end tests for the offline SFL FastAPI Web Demo Console (`src/infra/web_ui.py`)."""
from __future__ import annotations

from fastapi.testclient import TestClient

from src.infra.web_ui import app

client = TestClient(app)


def test_web_ui_serves_offline_index_and_status():
    r = client.get("/")
    assert r.status_code == 200
    assert "Secure Federated Learning" in r.text
    # Must be 100% offline: no external CDN links.
    assert "https://" not in r.text
    assert "http://" not in r.text

    st = client.get("/api/status")
    assert st.status_code == 200
    data = st.json()
    assert data["model_params"] == 44400
    assert data["clipping_bound"] == 1.5
    assert data["pqc_algorithm"] == "ML-DSA-65"


def test_web_ui_image_preview_and_privacy_api():
    prev = client.get("/api/image-preview", params={"split": "heldout", "index": 0, "trigger": True})
    assert prev.status_code == 200
    pdata = prev.json()
    assert pdata["true_label"] == 1
    assert pdata["active_b64"].startswith("data:image/png;base64,")

    priv = client.post(
        "/api/privacy",
        json={"split": "test", "index": 5, "mode": "compare", "attack": "inverting", "iterations": 15},
    )
    assert priv.status_code == 200
    res = priv.json()
    assert len(res["results"]) == 2
    assert res["mask_stats"]["pairwise_cancellation_max_error"] < 1e-6
    assert all(item["image_b64"].startswith("data:image/png;base64,") for item in res["results"])


def test_web_ui_backdoor_defense_pqc_audit_and_train_round():
    bd = client.post(
        "/api/backdoor",
        json={"split": "heldout", "index": 0, "trigger": True, "gamma": 10.0, "probe_norm": 3.5},
    )
    assert bd.status_code == 200
    bdata = bd.json()
    assert bdata["trigger_eval"]["unprotected"]["fooled"] is True
    assert bdata["trigger_eval"]["defended"]["safe"] is True
    assert bdata["f5"]["clipped_norm"] <= 1.5
    assert bdata["f10"]["at_2"]["ok"] is False
    assert bdata["f10"]["at_3"]["ok"] is True
    decisions = {row["file"]: row["decision"] for row in bdata["f12"]}
    assert decisions["scenario4.npy"] == "ADMIT"
    assert decisions["scenario3.npy"] == "REJECT"

    pqc = client.post("/api/pqc", json={"attack": "rollback"})
    assert pqc.status_code == 200
    qdata = pqc.json()
    assert qdata["fips204"]["zeroized"] is True
    assert qdata["blocked_count"] == qdata["total_count"] >= 1

    aud = client.post("/api/audit")
    assert aud.status_code == 200
    adata = aud.json()
    assert adata["passed"] is True
    assert len(adata["corpora"]) == 6

    tr = client.post(
        "/api/train-round",
        json={
            "rounds": 1,
            "epochs": 1,
            "secagg": True,
            "attack": True,
            "gamma": 10.0,
            "clip": True,
            "norm_check": True,
            "gate": True,
            "pqc": True,
        },
    )
    assert tr.status_code == 200
    tdata = tr.json()
    rd = tdata["rounds"][0]
    assert rd["decision"] in ("REJECT_F10", "REJECT_F12")
    assert rd["test_clean_acc"] > 80.0
    assert rd["test_asr"] < 5.0


def test_web_ui_zero_trust_tab_endpoints():
    page = client.get("/")
    assert page.status_code == 200
    assert 'data-tab="zerotrust"' in page.text
    assert 'id="tab-zerotrust"' in page.text

    ok_mtls = client.post("/api/zt/mtls", json={"identity": "bachmai"})
    assert ok_mtls.status_code == 200
    m1 = ok_mtls.json()
    assert m1["allowed"] is True
    assert m1["http_status"] == 200
    assert m1["accepted_version"] == 1
    assert m1["cert_info"]["spiffe_uri"] == "spiffe://fl.uit/bv/bach-mai"

    for rogue_id, expected_stage in [
        ("no_cert", "TLS_HANDSHAKE"),
        ("rogue_ca", "TLS_HANDSHAKE"),
        ("wrong_spiffe", "SPIFFE_ALLOWLIST"),
    ]:
        bad = client.post("/api/zt/mtls", json={"identity": rogue_id})
        assert bad.status_code == 200
        bm = bad.json()
        assert bm["allowed"] is False
        assert bm["stage_blocked"] == expected_stage

    ks_ok = client.post("/api/zt/keystore", json={"mode": "valid"})
    assert ks_ok.status_code == 200
    k1 = ks_ok.json()
    assert k1["unlocked"] is True
    assert k1["sig_valid"] is True
    assert k1["zeroized"] is True
    assert k1["ram_after_hex"] == "00 " * 15 + "00"
    assert k1["sqlite"]["encrypted_at_rest"] is True

    ks_flip = client.post("/api/zt/keystore", json={"mode": "bitflip"})
    assert ks_flip.status_code == 200
    assert ks_flip.json()["unlocked"] is False
    assert ks_flip.json()["error_type"] == "InvalidTag"

    ks_wrong = client.post("/api/zt/keystore", json={"mode": "wrong_kek"})
    assert ks_wrong.status_code == 200
    assert ks_wrong.json()["unlocked"] is False
    assert ks_wrong.json()["error_type"] == "InvalidTag"

    hc_clean = client.post("/api/zt/hashchain", json={"mode": "clean", "tampered_asr": 0.01})
    assert hc_clean.status_code == 200
    assert hc_clean.json()["audit_valid"] is True
    assert hc_clean.json()["anchor_matched"] is True

    hc_tamper = client.post("/api/zt/hashchain", json={"mode": "tamper", "tampered_asr": 0.01})
    assert hc_tamper.status_code == 200
    assert hc_tamper.json()["audit_valid"] is False
    assert hc_tamper.json()["hash_chain_status"] == "BROKEN"

    hc_recompute = client.post("/api/zt/hashchain", json={"mode": "recompute", "tampered_asr": 0.01})
    assert hc_recompute.status_code == 200
    assert hc_recompute.json()["audit_valid"] is True
    assert hc_recompute.json()["anchor_matched"] is False

