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
