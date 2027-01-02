"""
Automated Security Verification Suite for Level 1 Zero-Trust Architecture:
- SPIFFE X.509-SVID PKI (URI SAN, short TTL, encrypted Root CA key)
- AES-256-GCM + Scrypt Encrypted KeyStore & RAM Zeroization
- AES-256-GCM Encrypted SQLite Model Storage + Monotonic Anti-Rollback
- Tamper-Evident SHA-256 Hash-Chain Evidence & External Anchor Verification
- Live Local TLS 1.3 mTLS + SPIFFE Allowlist Enforcement (Authorized vs Rogue Clients)
- Separation of Trust Domains in Zero-Trust Run Preparation
"""
from __future__ import annotations

import json
import os
import socket
import sqlite3
import ssl
import threading
from pathlib import Path

import numpy as np
import pytest

from src.common import config
from src.federation.server import RoundManifest
from src.infra.corpus_audit import audit_json_file
from src.infra.corpus_recorder import CorpusRecorder, compute_entry_hash, verify_hash_chain
from src.infra.export_release import write_bundle
from src.infra.release_client import receive
from src.infra.release_server import create_mtls_release_server
from src.pqc.keystore import (
    BLOB_MAGIC,
    InvalidTag,
    decrypt_secret,
    encrypt_secret,
    unlock_signing_key,
)
from src.pqc.mldsa_signer import MLDSASigner
from src.pqc.provenance import accept_release_encrypted, load_release, sign_manifest, sign_release, verify_manifest
from src.pqc.provision import create_identity
from src.pqc.spiffe_ca import (
    FLOWER_SERVER_SPIFFE_ID,
    GATEWAY_SPIFFE_ID,
    HOSPITAL_SPIFFE_IDS,
    RELEASE_SERVER_SPIFFE_ID,
    extract_spiffe_id_from_der,
    generate_root_ca,
    issue_x509_svid,
    provision_consortium_pki,
    validate_spiffe_id,
)


def test_spiffe_pki_provisions_isolated_svids_and_encrypted_ca(tmp_path: Path) -> None:
    kek = b"nt219-consortium-root-kek-secret"
    manifest = provision_consortium_pki(tmp_path / "pki", ttl_hours=12, ca_kek_secret=kek)

    assert manifest["trust_domain"] == "fl.uit"
    assert (tmp_path / "pki" / "ca" / "trust_bundle.pem").is_file()
    assert (tmp_path / "pki" / "ca" / "root_ca.key.enc").is_file()
    assert not (tmp_path / "pki" / "ca" / "root_ca.key").exists()

    expected_paths = {
        "gateway": GATEWAY_SPIFFE_ID,
        "server-flower": FLOWER_SERVER_SPIFFE_ID,
        "server-release": RELEASE_SERVER_SPIFFE_ID,
        "client-bachmai": HOSPITAL_SPIFFE_IDS["bachmai"],
        "client-choray": HOSPITAL_SPIFFE_IDS["choray"],
        "client-hue": HOSPITAL_SPIFFE_IDS["hue"],
    }
    from cryptography import x509

    for name, expected_spiffe in expected_paths.items():
        cert_path = tmp_path / "pki" / manifest["workloads"][name]["cert"]
        key_path = tmp_path / "pki" / manifest["workloads"][name]["key"]
        assert cert_path.is_file() and key_path.is_file()
        cert = x509.load_pem_x509_certificate(cert_path.read_bytes())
        der = cert.public_bytes(encoding=x509.load_pem_x509_certificate.__module__ and __import__("cryptography.hazmat.primitives.serialization", fromlist=["Encoding"]).Encoding.DER)
        assert extract_spiffe_id_from_der(der) == expected_spiffe

    with pytest.raises(ValueError):
        validate_spiffe_id("spiffe://evil.domain/bv/bach-mai")


def test_encrypted_keystore_unlock_sign_tamper_and_zeroize(tmp_path: Path) -> None:
    secret_file = tmp_path / "external_fl_kek.secret"
    secret_file.write_bytes(b"super-strong-out-of-band-passphrase\n")
    wrong_secret = tmp_path / "wrong_kek.secret"
    wrong_secret.write_bytes(b"wrong-passphrase-for-test")

    key_dir = tmp_path / "server-keys"
    pub_dir = tmp_path / "public"
    enc_path = create_identity(
        key_dir,
        encrypt=True,
        kek_secret=secret_file.read_bytes().strip(),
        pub_dir=pub_dir,
    )

    assert enc_path.name == "signing.key.enc"
    assert not (key_dir / "signing.key").exists()
    assert (pub_dir / "trusted.pub").is_file()

    # Unlock in RAM -> sign ML-DSA-65 -> verify -> confirm RAM buffer zeroized after exit.
    model = bytes(config.PARAM_VECTOR_BYTES)
    pub = (pub_dir / "trusted.pub").read_bytes()
    with unlock_signing_key(enc_path, secret_file) as sk_buf:
        assert len(sk_buf) == config.ML_DSA_65_SECRET_KEY_BYTES
        assert bytes(sk_buf) not in enc_path.read_bytes()
        manifest = RoundManifest(
            1,
            __import__("hashlib").sha256(model).hexdigest(),
            config.L2_NORM_CLIPPING_BOUND,
            [1, 2, 3],
            config.INITIAL_SYSTEM_VERSION,
        )
        sig = sign_manifest(manifest, bytes(sk_buf))
        assert verify_manifest(manifest, sig, model, pub, 1, 1)
        captured_ref = sk_buf

    assert all(b == 0 for b in captured_ref), "Signing key RAM buffer must be zeroized on exit."

    # Wrong KEK fails authentication.
    with pytest.raises(InvalidTag):
        with unlock_signing_key(enc_path, wrong_secret):
            pass

    # 1-bit tamper on signing.key.enc fails GCM auth tag.
    tampered = bytearray(enc_path.read_bytes())
    tampered[-1] ^= 0x01
    tampered_path = tmp_path / "tampered.key.enc"
    tampered_path.write_bytes(bytes(tampered))
    with pytest.raises(InvalidTag):
        with unlock_signing_key(tampered_path, secret_file):
            pass

    # Missing KEK fails closed.
    with pytest.raises(FileNotFoundError):
        with unlock_signing_key(enc_path, tmp_path / "does_not_exist.secret"):
            pass


def test_encrypted_sqlite_release_storage_and_anti_rollback(tmp_path: Path) -> None:
    db = tmp_path / "encrypted_hospital.sqlite"
    storage_key = os.urandom(32)
    wrong_key = os.urandom(32)
    pk, sk, _ = MLDSASigner().generate_keypair()
    model_v1 = np.linspace(-0.5, 0.5, config.TOTAL_MODEL_PARAMS, dtype=np.float32).tobytes()
    model_v2 = np.linspace(0.5, -0.5, config.TOTAL_MODEL_PARAMS, dtype=np.float32).tobytes()

    env_v1 = sign_release(model_v1, 1, 1, [1, 2, 3], sk)
    env_v2 = sign_release(model_v2, 2, 2, [1, 2, 3], sk)

    assert accept_release_encrypted(db, env_v1, model_v1, pk, storage_key) == 1

    # Raw SQLite BLOB must be encrypted (not plaintext model bytes).
    with sqlite3.connect(db) as conn:
        raw_blob = conn.execute("SELECT model FROM current_release WHERE id = 1").fetchone()[0]
    assert raw_blob.startswith(BLOB_MAGIC)
    assert raw_blob != model_v1

    # Decryption succeeds with right key, fails without key or with wrong key.
    version, loaded_model, _ = load_release(db, storage_key=storage_key)
    assert version == 1 and loaded_model == model_v1
    with pytest.raises(ValueError):
        load_release(db)
    with pytest.raises(InvalidTag):
        load_release(db, storage_key=wrong_key)

    # Upgrade to v2 with expected_base check works; rollback to v1 is still blocked.
    assert accept_release_encrypted(db, env_v2, model_v2, pk, storage_key, expected_base=model_v1) == 2
    with pytest.raises(ValueError):
        accept_release_encrypted(db, env_v1, model_v1, pk, storage_key)


def test_evidence_hash_chain_detects_edit_deletion_and_recompute(tmp_path: Path) -> None:
    recorder = CorpusRecorder(str(tmp_path), enable_hash_chain=True)
    recorder.record_entry("D7", {"round_id": 1, "asr": 0.018, "decision": "ADMIT"})
    recorder.record_entry("D7", {"round_id": 2, "asr": 0.880, "decision": "REJECT"})
    recorder.record_entry("D7", {"round_id": 3, "asr": 0.019, "decision": "ADMIT"})

    pk, sk, _ = MLDSASigner().generate_keypair()
    anchor = recorder.export_anchor("D7", signing_key=sk)
    ok_sig, _ = MLDSASigner().verify_json(anchor["metadata"], bytes.fromhex(anchor["signature"]), pk)
    assert ok_sig is True
    anchor_head = anchor["metadata"]["head_hash"]

    corpus_path = Path(recorder.get_corpus_path("D7"))
    records = recorder.load_corpus("D7")
    assert verify_hash_chain(records, expected_head_hash=anchor_head)[0] is True

    audit_ok = audit_json_file(corpus_path, tmp_path / "evidence")
    assert audit_ok["valid"] is True and audit_ok["hash_chain_status"] == "VALID"

    # Attack A: Insider edits Entry #2 ASR from 0.880 -> 0.010.
    edited = json.loads(json.dumps(records))
    edited[1]["asr"] = 0.010
    corpus_path.write_text(json.dumps(edited, indent=2), encoding="utf-8")
    assert verify_hash_chain(edited)[0] is False
    audit_broken = audit_json_file(corpus_path, tmp_path / "evidence")
    assert audit_broken["valid"] is False and audit_broken["hash_chain_status"] == "BROKEN"

    # Attack B: Insider recomputes hashes for #2 and #3 -> caught by external anchor!
    recomputed = json.loads(json.dumps(edited))
    recomputed[1]["entry_hash"] = compute_entry_hash(recomputed[1], recomputed[0]["entry_hash"])
    recomputed[2]["prev_hash"] = recomputed[1]["entry_hash"]
    recomputed[2]["entry_hash"] = compute_entry_hash(recomputed[2], recomputed[2]["prev_hash"])
    assert verify_hash_chain(recomputed)[0] is True
    assert verify_hash_chain(recomputed, expected_head_hash=anchor_head)[0] is False

    # Attack C: Insider deletes Entry #2 -> chain breaks immediately.
    deleted = [records[0], records[2]]
    assert verify_hash_chain(deleted)[0] is False


def test_live_mtls_spiffe_release_server_accepts_authorized_and_blocks_rogue(tmp_path: Path) -> None:
    pki_dir = tmp_path / "pki"
    provision_consortium_pki(pki_dir, ttl_hours=12)

    # Prepare a real ML-DSA-65 signed release bundle.
    pk, sk, _ = MLDSASigner().generate_keypair()
    trusted_pub = tmp_path / "trusted.pub"
    trusted_pub.write_bytes(pk)
    model = np.zeros(config.TOTAL_MODEL_PARAMS, dtype=np.float32).tobytes()
    envelope = sign_release(model, 1, 1, [1, 2, 3], sk)
    release_dir = tmp_path / "release"
    write_bundle(release_dir, model, envelope)

    # Start real TLS 1.3 mTLS server allowlisting ONLY bach-mai (simulating gateway/allowed peer).
    httpd = create_mtls_release_server(
        "127.0.0.1",
        0,
        release_dir,
        ca_bundle=pki_dir / "ca" / "trust_bundle.pem",
        cert_path=pki_dir / "server-release" / "svid.pem",
        key_path=pki_dir / "server-release" / "svid.key",
        allowed_spiffe_ids={HOSPITAL_SPIFFE_IDS["bachmai"]},
    )
    port = httpd.server_address[1]
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()

    try:
        base_url = f"https://127.0.0.1:{port}"

        # 1. Authorized hospital SVID (bach-mai) succeeds end-to-end with ML-DSA-65 + SQLite + Hash-Chain.
        ver = receive(
            base_url,
            trusted_pub,
            tmp_path / "state-bachmai",
            "hospital_bach_mai",
            ca_bundle=pki_dir / "ca" / "trust_bundle.pem",
            client_cert=pki_dir / "clients" / "bachmai" / "svid.pem",
            client_key=pki_dir / "clients" / "bachmai" / "svid.key",
            expected_server_spiffe=RELEASE_SERVER_SPIFFE_ID,
            enable_hash_chain=True,
        )
        assert ver == 1

        # 2. Rogue client WITHOUT client cert is rejected at TLS 1.3 handshake.
        import http.client

        no_cert_ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
        no_cert_ctx.minimum_version = ssl.TLSVersion.TLSv1_3
        no_cert_ctx.load_verify_locations(cafile=str(pki_dir / "ca" / "trust_bundle.pem"))
        conn = http.client.HTTPSConnection("127.0.0.1", port, timeout=5, context=no_cert_ctx)
        try:
            with pytest.raises((ssl.SSLError, http.client.HTTPException, ConnectionResetError, OSError)):
                conn.request("GET", "/release.json")
                conn.getresponse()
        finally:
            conn.close()

        # 3. Rogue client with UNTRUSTED CA cert fails at TLS 1.3 handshake.
        rogue_ca_key, rogue_ca_cert = generate_root_ca(trust_domain="rogue.evil")
        rogue_key, rogue_cert = issue_x509_svid(
            rogue_ca_key,
            rogue_ca_cert,
            "spiffe://rogue.evil/attacker",
            trust_domain="rogue.evil",
            dns_names=("localhost",),
        )
        from cryptography.hazmat.primitives import serialization

        rogue_cert_path = tmp_path / "rogue.pem"
        rogue_key_path = tmp_path / "rogue.key"
        rogue_cert_path.write_bytes(rogue_cert.public_bytes(serialization.Encoding.PEM))
        rogue_key_path.write_bytes(
            rogue_key.private_bytes(
                serialization.Encoding.PEM,
                serialization.PrivateFormat.PKCS8,
                serialization.NoEncryption(),
            )
        )
        with pytest.raises((ssl.SSLError, ConnectionResetError, OSError)):
            receive(
                base_url,
                trusted_pub,
                tmp_path / "state-rogue",
                "rogue",
                ca_bundle=pki_dir / "ca" / "trust_bundle.pem",
                client_cert=rogue_cert_path,
                client_key=rogue_key_path,
            )

        # 4. Valid CA cert but UNAUTHORIZED SPIFFE ID (tw-hue not on allowlist) -> HTTP 403 rejected.
        with pytest.raises(RuntimeError, match="403"):
            receive(
                base_url,
                trusted_pub,
                tmp_path / "state-hue",
                "hospital_hue",
                ca_bundle=pki_dir / "ca" / "trust_bundle.pem",
                client_cert=pki_dir / "clients" / "hue" / "svid.pem",
                client_key=pki_dir / "clients" / "hue" / "svid.key",
                expected_server_spiffe=RELEASE_SERVER_SPIFFE_ID,
            )

        # 5. Client-side SPIFFE pinning rejects wrong server SPIFFE ID.
        with pytest.raises(PermissionError, match="Unauthorized SPIFFE ID"):
            receive(
                base_url,
                trusted_pub,
                tmp_path / "state-pin-fail",
                "hospital_bach_mai",
                ca_bundle=pki_dir / "ca" / "trust_bundle.pem",
                client_cert=pki_dir / "clients" / "bachmai" / "svid.pem",
                client_key=pki_dir / "clients" / "bachmai" / "svid.key",
                expected_server_spiffe=GATEWAY_SPIFFE_ID,
            )
    finally:
        httpd.shutdown()
        httpd.server_close()


def test_prepare_zero_trust_run_enforces_domain_separation(tmp_path: Path) -> None:
    from scripts.prepare_zero_trust_run import prepare_run

    run_dir = tmp_path / "zt-run"
    run_dir.mkdir()
    bad_kek = run_dir / "fl_kek.secret"
    bad_kek.write_bytes(b"should-never-live-inside-run-dir")

    with pytest.raises(ValueError, match="Separation of Trust Domains"):
        prepare_run(run_dir, bad_kek)

    good_kek = tmp_path / "outside_fl_kek.secret"
    good_kek.write_bytes(b"properly-isolated-kek-passphrase")
    prepared = prepare_run(tmp_path / "zt-clean", good_kek)

    assert (prepared / "server-keys" / "signing.key.enc").is_file()
    assert not (prepared / "server-keys" / "signing.key").exists()
    assert (prepared / "public" / "trusted.pub").is_file()
    assert (prepared / "ca" / "trust_bundle.pem").is_file()
    assert (prepared / "gateway" / "svid.pem").is_file()
    assert (prepared / "clients" / "bachmai" / "svid.pem").is_file()
    assert (prepared / "clients" / "choray" / "svid.pem").is_file()
    assert (prepared / "clients" / "hue" / "svid.pem").is_file()


def test_run_server_callbacks_with_encrypted_keystore_and_hash_chain(tmp_path: Path) -> None:
    from src.federation.run_server import build_callbacks, build_parser

    kek_file = tmp_path / "fl_kek.secret"
    kek_file.write_bytes(b"server-runtime-kek-secret-2026")

    key_dir = tmp_path / "server-keys"
    pub_dir = tmp_path / "public"
    enc_key = create_identity(key_dir, encrypt=True, kek_secret=kek_file.read_bytes(), pub_dir=pub_dir)

    model = np.zeros(config.TOTAL_MODEL_PARAMS, dtype=np.float32)
    init_path = tmp_path / "initial.npy"
    np.save(init_path, model)

    heldout_path = tmp_path / "heldout.npz"
    imgs = np.zeros((8, 28, 28), dtype=np.uint8)
    lbls = np.array([0, 1, 0, 1, 0, 1, 0, 1], dtype=np.int64)
    np.savez(heldout_path, clean_images=imgs, clean_labels=lbls, trigger_images=imgs, trigger_labels=lbls)

    release_out = tmp_path / "release-out"
    parser = build_parser()
    args = parser.parse_args(
        [
            "--initial-model", str(init_path),
            "--reference-model", str(init_path),
            "--heldout", str(heldout_path),
            "--signing-key", str(enc_key),
            "--kek-secret", str(kek_file),
            "--trusted-pub", str(pub_dir / "trusted.pub"),
            "--registry", str(tmp_path / "server.sqlite"),
            "--release-dir", str(release_out),
            "--evidence", str(tmp_path / "ev"),
            "--hash-chain",
        ]
    )
    callbacks = build_callbacks(args)

    # Verify F2 manifest sign, F13 release sign/accept + bundle export, and F14 hash-chained evidence recording.
    model_bytes = model.tobytes()
    manifest = RoundManifest(
        1,
        __import__("hashlib").sha256(model_bytes).hexdigest(),
        config.L2_NORM_CLIPPING_BOUND,
        [1, 2, 3],
        config.INITIAL_SYSTEM_VERSION,
    )
    sig = callbacks["manifest_sign_fn"](manifest)
    pub = (pub_dir / "trusted.pub").read_bytes()
    assert verify_manifest(manifest, sig, model_bytes, pub, 1, 1)

    env = callbacks["release_sign_fn"](model_bytes, 1, 1, [1, 2, 3])
    assert callbacks["release_accept_fn"](env, model_bytes, model_bytes) == 1
    assert (release_out / "release.json").is_file()
    assert (release_out / "model.bin").read_bytes() == model_bytes

    callbacks["evidence_recorder_fn"]({"corpus": "D8_pqc", "round_id": 1, "event": "zt_signed"})
    callbacks["zeroize_fn"]()

    recorded = CorpusRecorder(str(tmp_path / "ev")).load_corpus("D8")
    assert len(recorded) == 1
    assert verify_hash_chain(recorded)[0] is True


def test_server_publishes_consecutive_releases_from_initial_model(tmp_path: Path) -> None:
    """Round 1 publishes v2 on top of the seeded initial model, and later rounds replace the bundle."""
    from src.federation.run_server import build_callbacks, build_parser, seed_registry

    create_identity(tmp_path / "keys")
    models = [np.full(config.TOTAL_MODEL_PARAMS, v, dtype=np.float32) for v in (0.0, 0.1, 0.2)]
    np.save(tmp_path / "initial.npy", models[0])
    imgs, lbls = np.zeros((2, 28, 28), dtype=np.uint8), np.array([0, 1])
    np.savez(tmp_path / "heldout.npz", clean_images=imgs, clean_labels=lbls,
             trigger_images=imgs, trigger_labels=lbls)
    registry, release = tmp_path / "server.sqlite", tmp_path / "release"
    args = build_parser().parse_args([
        "--initial-model", str(tmp_path / "initial.npy"), "--reference-model", str(tmp_path / "initial.npy"),
        "--heldout", str(tmp_path / "heldout.npz"), "--signing-key", str(tmp_path / "keys" / "signing.key"),
        "--trusted-pub", str(tmp_path / "keys" / "trusted.pub"), "--registry", str(registry),
        "--release-dir", str(release), "--evidence", str(tmp_path / "ev"),
    ])
    callbacks = build_callbacks(args)
    public = args.trusted_pub.read_bytes()
    seed_registry(registry, models[0], callbacks["release_sign_fn"], public)
    seed_registry(registry, models[0], callbacks["release_sign_fn"], public)  # restart before round 1

    for version in (2, 3):
        base, model = models[version - 2].tobytes(), models[version - 1].tobytes()
        envelope = callbacks["release_sign_fn"](model, version, version, [1, 2, 3])
        assert callbacks["release_accept_fn"](envelope, model, base) == version
        assert (release / "model.bin").read_bytes() == model

    with pytest.raises(ValueError, match="another run"):
        seed_registry(registry, models[0], callbacks["release_sign_fn"], public)


def test_envoy_tls_contexts_allow_tls13_as_client() -> None:
    """Envoy clients default to at most TLS 1.2, so a 1.3 minimum alone leaves no usable version."""
    for path in Path("docker/envoy").glob("*.yaml"):
        text = path.read_text(encoding="utf-8")
        assert text.count("tls_minimum_protocol_version: TLSv1_3") > 0
        assert text.count("tls_minimum_protocol_version: TLSv1_3") == text.count(
            "tls_maximum_protocol_version: TLSv1_3"
        ), path.name


def test_compose_files_enforce_signing_key_isolation() -> None:
    """Ensure neither compose.flower.yml nor compose.zero_trust.yml exposes server keys to hospital clients."""
    import re

    for rel in ("docker/compose.flower.yml", "docker/compose.zero_trust.yml"):
        text = Path(rel).read_text(encoding="utf-8")
        for svc in ("flower-client-bachmai", "flower-client-choray", "flower-client-hue"):
            match = re.search(rf"  {svc}:(.*?)(?=\n  [a-zA-Z0-9_-]+:|\n[a-zA-Z]+:|\Z)", text, re.S)
            assert match is not None, f"Service {svc} missing in {rel}"
            block = match.group(1)
            assert "signing.key" not in block
            assert "server-keys" not in block
            assert "fl_kek" not in block
            assert "/run/tv1\n" not in block
            assert "trusted.pub" in block


def test_security_hardening_guards(tmp_path: Path) -> None:
    """Verify silent plaintext downgrade block, URL scheme check, single-use unmask, RFC 5480 EKU, and multi-round signing."""
    from cryptography import x509
    from src.federation.client import SecAggClientSession
    from src.federation.run_server import build_callbacks, build_parser
    from src.infra.release_client import receive

    plain_dir = tmp_path / "plain"
    create_identity(plain_dir)
    plain_key = plain_dir / "signing.key"

    with pytest.raises(ValueError, match="allow_plaintext"):
        with unlock_signing_key(plain_key):
            pass
    with unlock_signing_key(plain_key, allow_plaintext=True) as buf:
        assert len(buf) == config.ML_DSA_65_SECRET_KEY_BYTES

    with pytest.raises(ValueError, match="http:// or https://"):
        receive("file:///etc/passwd", plain_dir / "trusted.pub", tmp_path / "st", "hospital_bach_mai")

    ca_key, ca_cert = generate_root_ca()
    _, leaf_cert = issue_x509_svid(ca_key, ca_cert, HOSPITAL_SPIFFE_IDS["bachmai"])
    ku = leaf_cert.extensions.get_extension_for_class(x509.KeyUsage).value
    assert ku.digital_signature is True
    assert ku.key_encipherment is False

    sessions = {i: SecAggClientSession(i, round_id=1) for i in (1, 2, 3)}
    pks = {i: s.public_key for i, s in sessions.items()}
    envs = {i: s.share_keys(pks) for i, s in sessions.items()}
    for i, s in sessions.items():
        s.receive_envelopes({o: envs[o][i] for o in envs if o != i})
    sessions[1].unmasking_shares([1, 2, 3], [])
    with pytest.raises(RuntimeError, match="already revealed"):
        sessions[1].unmasking_shares([1, 2], [3])

    model = np.zeros(config.TOTAL_MODEL_PARAMS, dtype=np.float32)
    np.save(tmp_path / "init.npy", model)
    imgs, lbls = np.zeros((2, 28, 28), dtype=np.uint8), np.array([0, 1])
    np.savez(tmp_path / "ho.npz", clean_images=imgs, clean_labels=lbls, trigger_images=imgs, trigger_labels=lbls)
    args = build_parser().parse_args([
        "--initial-model", str(tmp_path / "init.npy"), "--reference-model", str(tmp_path / "init.npy"),
        "--heldout", str(tmp_path / "ho.npz"), "--signing-key", str(plain_key),
        "--trusted-pub", str(plain_dir / "trusted.pub"), "--registry", str(tmp_path / "reg.sqlite"),
        "--evidence", str(tmp_path / "ev"),
    ])
    cbs = build_callbacks(args)
    cbs["zeroize_fn"]()
    env = cbs["release_sign_fn"](model.tobytes(), 2, 2, [1, 2, 3])
    assert env["metadata"]["version_monotonic"] == 2
    cbs["_shutdown_zeroize"]()


