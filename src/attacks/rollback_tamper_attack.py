"""
Tamper and rollback attacks against the hospital-side verifier (F3 / F13), Corpus D8.

A network adversary (or a compromised relay) tries to make a hospital train on, or load,
something the ML-DSA-65 key holder never approved:

  T1  manifest with clipping_bound 1.5 -> 100 (disable F5)          F3 must refuse
  T2  manifest pointing at a different model hash                   F3 must refuse
  T3  one flipped bit in the manifest signature                     F3 must refuse
  T4  manifest signed by an untrusted key                           F3 must refuse
  T5  manifest of an older version (rollback of the round state)    F3 must refuse
  R1  release checkpoint with one modified byte                     F13 must refuse
  R2  replay of an older, validly signed release (v2 after v3)      F13 must refuse
  R3  same replay after the hospital process restarts (new object,  F13 must refuse
      same SQLite file)
  R4  manifest signature presented as a release signature           F13 must refuse
      (domain separation RoundManifest vs ModelRelease)

Run:  python -m src.attacks.rollback_tamper_attack
"""

from __future__ import annotations

import json
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List

import numpy as np
import torch

from src.federation.client import FlowerHospitalClient, HospitalClient, SecAggClientSession
from src.federation.server import SecAggServer
from src.ml.models.toy_cnn import ToyCNN
from src.ml.tv2_config import PROJECT_ROOT
from src.pqc.mldsa_signer import MLDSASigner
from src.pqc.provenance import sign_manifest, sign_release

OUT = PROJECT_ROOT / "evidence" / "d8_pqc_provenance" / "tv2_tamper_rollback_attacks.json"


class _NoData:
    """Placeholder partition: the verifier paths never touch training data."""
    num_samples = 0


def _expect_refusal(name: str, desc: str, fn: Callable[[], Any]) -> Dict[str, Any]:
    try:
        fn()
    except (PermissionError, ValueError) as exc:
        return {"attack": name, "description": desc, "blocked": True, "reason": f"{type(exc).__name__}: {exc}"}
    return {"attack": name, "description": desc, "blocked": False, "reason": "accepted"}


def run_attacks(work_dir: Path | None = None) -> Dict[str, Any]:
    work_dir = Path(work_dir or tempfile.mkdtemp())
    pk, sk, _ = MLDSASigner().generate_keypair()
    _, rogue_sk, _ = MLDSASigner().generate_keypair()
    torch.manual_seed(0)
    server = SecAggServer(ToyCNN().get_flattened_parameters().numpy().astype(np.float32))
    db = work_dir / "hospital_bach_mai_release.sqlite"

    def new_client() -> FlowerHospitalClient:
        c = FlowerHospitalClient(HospitalClient.__new__(HospitalClient), 1, trusted_public_key=pk, release_db=db)
        c.hospital.client_id, c.hospital.partition = "hospital_bach_mai", _NoData()
        c.hospital.model = ToyCNN()
        return c

    client = new_client()

    # Honest history: releases v2 and v3 are accepted.
    releases = {}
    for r in (1, 2):
        server.commit_candidate(server.global_model + 0.001)
        model = server.get_global_model()
        env = sign_release(model.tobytes(), r, server.version_monotonic, [1, 2, 3], sk)
        client.fit([model], {"stage": "release", "release_envelope_json": json.dumps(env)})
        releases[server.version_monotonic] = (model, env)
    assert client.known_version == 3

    manifest = server.start_round(3)
    w = server.get_global_model()
    client.session = SecAggClientSession(1, round_id=3)

    def manifest_cfg(m=manifest, signature=None, **override):
        cfg = {"round_id": m.round_id, "model_hash": m.model_hash, "clipping_bound": m.clipping_bound,
               "version_monotonic": m.version_monotonic, "active_cohort_json": json.dumps(m.active_cohort),
               "manifest_signature": (signature or sign_manifest(m, sk)).hex()}
        cfg.update(override)
        return cfg

    good_sig = sign_manifest(manifest, sk)
    client.verify_manifest(manifest_cfg(signature=good_sig), w)  # sanity: the honest manifest passes
    flipped = bytearray(good_sig)
    flipped[100] ^= 0x01
    old_manifest = type(manifest)(**{**manifest.__dict__, "version_monotonic": 2})

    results: List[Dict[str, Any]] = [
        _expect_refusal("T1_tamper_clipping_bound", "C changed 1.5 -> 100 after signing",
                        lambda: client.verify_manifest(manifest_cfg(signature=good_sig, clipping_bound=100.0), w)),
        _expect_refusal("T2_tamper_model_hash", "manifest bound to another model",
                        lambda: client.verify_manifest(manifest_cfg(signature=good_sig), w + np.float32(1e-3))),
        _expect_refusal("T3_bitflip_signature", "one bit flipped in the ML-DSA-65 signature",
                        lambda: client.verify_manifest(manifest_cfg(signature=bytes(flipped)), w)),
        _expect_refusal("T4_untrusted_signer", "manifest signed with a key the hospital never trusted",
                        lambda: client.verify_manifest(manifest_cfg(signature=sign_manifest(manifest, rogue_sk)), w)),
        _expect_refusal("T5_manifest_rollback", "validly signed manifest of version 2 while hospital is at 3",
                        lambda: client.verify_manifest(manifest_cfg(m=old_manifest, signature=sign_manifest(old_manifest, sk)), w)),
    ]

    model3, env3 = releases[3]
    model2, env2 = releases[2]
    tampered = bytearray(model3.tobytes())
    tampered[123] ^= 0x01
    as_release = {"metadata": {"kind": "ModelRelease", "round_id": 3, "version_monotonic": 4,
                               "model_hash": manifest.model_hash, "active_cohort": [1, 2, 3]},
                  "signature": good_sig.hex()}

    def release(c, model, env):
        return c.fit([model], {"stage": "release", "release_envelope_json": json.dumps(env)})

    results += [
        _expect_refusal("R1_tampered_checkpoint", "one byte of the released weights modified",
                        lambda: release(client, np.frombuffer(bytes(tampered), dtype=np.float32), env3)),
        _expect_refusal("R2_release_rollback", "replay of the signed v2 release after v3",
                        lambda: release(client, model2, env2)),
        _expect_refusal("R3_rollback_after_restart", "same replay against a restarted hospital process",
                        lambda: release(new_client(), model2, env2)),
        _expect_refusal("R4_domain_separation", "RoundManifest signature reused as ModelRelease signature",
                        lambda: release(client, w, as_release)),
    ]
    report = {
        "corpus": "D8_pqc_provenance",
        "event": "TV2_Tamper_Rollback_Attacks_on_Hospital_Verifier",
        "data_source": "real",
        "algorithm": "ML-DSA-65 (dilithium-py)",
        "hospital_version_after_honest_history": client.known_version,
        "attacks": results,
        "blocked": sum(r["blocked"] for r in results),
        "total": len(results),
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }
    return report


if __name__ == "__main__":
    rep = run_attacks()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(rep, indent=2), encoding="utf-8")
    for r in rep["attacks"]:
        print(f"{'BLOCKED' if r['blocked'] else 'ACCEPTED!':9} {r['attack']:<28} {r['reason'][:70]}")
    print(f"{rep['blocked']}/{rep['total']} blocked -> {OUT.relative_to(PROJECT_ROOT)}")
