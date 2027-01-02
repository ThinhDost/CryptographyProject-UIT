"""
SPIFFE-Compliant X.509-SVID Local Trust CA (Flow F0 — Zero-Trust Workload Identity)
Responsible: TV3 (Infra, Robustness & Post-Quantum Cryptography Engineer)

Issues short-lived ECDSA P-256 X.509-SVID certificates with immutable workload
URI Subject Alternative Names (``spiffe://fl.uit/...``) for Level 1 Two-Hop
Zero-Trust mTLS across:
- 3 Hospital Clients (``spiffe://fl.uit/bv/{bach-mai,cho-ray,tw-hue}``)
- Edge Envoy mTLS Gateway (``spiffe://fl.uit/gw/envoy``)
- Internal Healthcare Center Backends (``spiffe://fl.uit/srv/{flower,release}``)

Pure-Python implementation using ``cryptography`` (no C/C++ build step or host
Docker socket required). Each workload receives only its own keypair and the
shared Root Trust Bundle, enforcing least privilege across Docker volumes.
"""
from __future__ import annotations

import argparse
import ipaddress
import json
import os
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Collection, Dict, FrozenSet, Sequence, Tuple

from cryptography import x509
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec
from cryptography.x509.oid import ExtendedKeyUsageOID, NameOID

from src.pqc.keystore import encrypt_secret, read_kek_secret, zeroize_buffer

TRUST_DOMAIN: str = "fl.uit"

GATEWAY_SPIFFE_ID: str = f"spiffe://{TRUST_DOMAIN}/gw/envoy"
FLOWER_SERVER_SPIFFE_ID: str = f"spiffe://{TRUST_DOMAIN}/srv/flower"
RELEASE_SERVER_SPIFFE_ID: str = f"spiffe://{TRUST_DOMAIN}/srv/release"

HOSPITAL_SPIFFE_IDS: Dict[str, str] = {
    "bachmai": f"spiffe://{TRUST_DOMAIN}/bv/bach-mai",
    "choray": f"spiffe://{TRUST_DOMAIN}/bv/cho-ray",
    "hue": f"spiffe://{TRUST_DOMAIN}/bv/tw-hue",
}

ALLOWED_HOSPITAL_SPIFFE_IDS: FrozenSet[str] = frozenset(HOSPITAL_SPIFFE_IDS.values())

DEFAULT_WORKLOAD_SPECS: Dict[str, Dict[str, Any]] = {
    "gateway": {
        "subdir": "gateway",
        "spiffe_id": GATEWAY_SPIFFE_ID,
        "dns_names": ("envoy-gateway", "gateway", "localhost"),
        "ip_addresses": ("127.0.0.1",),
    },
    "server-flower": {
        "subdir": "server-flower",
        "spiffe_id": FLOWER_SERVER_SPIFFE_ID,
        "dns_names": ("flower-server", "sidecar-flower", "localhost"),
        "ip_addresses": ("127.0.0.1",),
    },
    "server-release": {
        "subdir": "server-release",
        "spiffe_id": RELEASE_SERVER_SPIFFE_ID,
        "dns_names": ("release-server", "localhost"),
        "ip_addresses": ("127.0.0.1",),
    },
    "client-bachmai": {
        "subdir": "clients/bachmai",
        "spiffe_id": HOSPITAL_SPIFFE_IDS["bachmai"],
        "dns_names": ("flower-client-bachmai", "client-bachmai", "localhost"),
        "ip_addresses": ("127.0.0.1",),
    },
    "client-choray": {
        "subdir": "clients/choray",
        "spiffe_id": HOSPITAL_SPIFFE_IDS["choray"],
        "dns_names": ("flower-client-choray", "client-choray", "localhost"),
        "ip_addresses": ("127.0.0.1",),
    },
    "client-hue": {
        "subdir": "clients/hue",
        "spiffe_id": HOSPITAL_SPIFFE_IDS["hue"],
        "dns_names": ("flower-client-hue", "client-hue", "localhost"),
        "ip_addresses": ("127.0.0.1",),
    },
}


def validate_spiffe_id(spiffe_id: str, trust_domain: str = TRUST_DOMAIN) -> None:
    """Validate SPIFFE ID syntax (``spiffe://<trust-domain>/<path>``)."""
    prefix = f"spiffe://{trust_domain}/"
    if not spiffe_id.startswith(prefix) or len(spiffe_id) <= len(prefix):
        raise ValueError(
            f"SPIFFE ID must start with {prefix!r} followed by a workload path; got {spiffe_id!r}."
        )
    if any(ch.isspace() for ch in spiffe_id):
        raise ValueError(f"SPIFFE ID must not contain whitespace: {spiffe_id!r}.")


def generate_root_ca(
    trust_domain: str = TRUST_DOMAIN,
    *,
    ttl_days: int = 30,
) -> Tuple[ec.EllipticCurvePrivateKey, x509.Certificate]:
    """Generate an ECDSA P-256 Root Trust Anchor CA for ``trust_domain``."""
    ca_key = ec.generate_private_key(ec.SECP256R1())
    now = datetime.now(timezone.utc)
    subject = x509.Name(
        [
            x509.NameAttribute(NameOID.ORGANIZATION_NAME, "NT219 FL Consortium"),
            x509.NameAttribute(NameOID.COMMON_NAME, f"SPIFFE Root CA ({trust_domain})"),
        ]
    )
    ca_cert = (
        x509.CertificateBuilder()
        .subject_name(subject)
        .issuer_name(subject)
        .public_key(ca_key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(now - timedelta(minutes=2))
        .not_valid_after(now + timedelta(days=ttl_days))
        .add_extension(x509.BasicConstraints(ca=True, path_length=0), critical=True)
        .add_extension(
            x509.KeyUsage(
                digital_signature=True,
                content_commitment=False,
                key_encipherment=False,
                data_encipherment=False,
                key_agreement=False,
                key_cert_sign=True,
                crl_sign=True,
                encipher_only=False,
                decipher_only=False,
            ),
            critical=True,
        )
        .add_extension(
            x509.SubjectKeyIdentifier.from_public_key(ca_key.public_key()),
            critical=False,
        )
        .sign(private_key=ca_key, algorithm=hashes.SHA256())
    )
    return ca_key, ca_cert


def issue_x509_svid(
    ca_key: ec.EllipticCurvePrivateKey,
    ca_cert: x509.Certificate,
    spiffe_id: str,
    *,
    trust_domain: str = TRUST_DOMAIN,
    dns_names: Sequence[str] = (),
    ip_addresses: Sequence[str] = (),
    ttl_hours: int = 24,
) -> Tuple[ec.EllipticCurvePrivateKey, x509.Certificate]:
    """Issue a short-lived X.509-SVID carrying ``spiffe_id`` in its URI SAN."""
    validate_spiffe_id(spiffe_id, trust_domain=trust_domain)
    leaf_key = ec.generate_private_key(ec.SECP256R1())
    now = datetime.now(timezone.utc)
    workload_cn = spiffe_id.removeprefix("spiffe://")

    san_entries: list[x509.GeneralName] = [x509.UniformResourceIdentifier(spiffe_id)]
    for name in dns_names:
        san_entries.append(x509.DNSName(name))
    for ip_str in ip_addresses:
        san_entries.append(x509.IPAddress(ipaddress.ip_address(ip_str)))

    leaf_cert = (
        x509.CertificateBuilder()
        .subject_name(
            x509.Name(
                [
                    x509.NameAttribute(NameOID.ORGANIZATION_NAME, "NT219 FL Consortium"),
                    x509.NameAttribute(NameOID.COMMON_NAME, workload_cn),
                ]
            )
        )
        .issuer_name(ca_cert.subject)
        .public_key(leaf_key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(now - timedelta(minutes=2))
        .not_valid_after(now + timedelta(hours=ttl_hours))
        .add_extension(x509.BasicConstraints(ca=False, path_length=None), critical=True)
        .add_extension(
            x509.KeyUsage(
                digital_signature=True,
                content_commitment=False,
                key_encipherment=False,
                data_encipherment=False,
                key_agreement=False,
                key_cert_sign=False,
                crl_sign=False,
                encipher_only=False,
                decipher_only=False,
            ),
            critical=True,
        )
        .add_extension(
            x509.ExtendedKeyUsage(
                [ExtendedKeyUsageOID.CLIENT_AUTH, ExtendedKeyUsageOID.SERVER_AUTH]
            ),
            critical=False,
        )
        .add_extension(x509.SubjectAlternativeName(san_entries), critical=False)
        .add_extension(
            x509.AuthorityKeyIdentifier.from_issuer_public_key(ca_key.public_key()),
            critical=False,
        )
        .sign(private_key=ca_key, algorithm=hashes.SHA256())
    )
    return leaf_key, leaf_cert


def extract_spiffe_id_from_cert(cert: x509.Certificate) -> str:
    """Extract the unique ``spiffe://`` URI SAN from an X.509-SVID certificate."""
    try:
        san = cert.extensions.get_extension_for_class(x509.SubjectAlternativeName).value
    except x509.ExtensionNotFound as exc:
        raise ValueError("Peer certificate has no SubjectAlternativeName extension.") from exc
    uris = [u for u in san.get_values_for_type(x509.UniformResourceIdentifier) if u.startswith("spiffe://")]
    if len(uris) != 1:
        raise ValueError(f"Expected exactly 1 SPIFFE URI SAN, found {len(uris)}: {uris}")
    return uris[0]


def extract_spiffe_id_from_der(der_bytes: bytes) -> str:
    """Parse DER-encoded peer certificate bytes and extract its SPIFFE ID."""
    cert = x509.load_der_x509_certificate(der_bytes)
    return extract_spiffe_id_from_cert(cert)


def verify_spiffe_peer(der_bytes: bytes | None, allowed_spiffe_ids: Collection[str]) -> str:
    """
    Verify that a TLS peer presented an X.509-SVID whose URI SAN is in
    ``allowed_spiffe_ids``. Returns the verified SPIFFE ID or raises PermissionError.
    """
    if not der_bytes:
        raise PermissionError("Peer did not present a client/server certificate.")
    try:
        spiffe_id = extract_spiffe_id_from_der(der_bytes)
    except ValueError as exc:
        raise PermissionError(f"Peer certificate lacks a valid SPIFFE URI SAN: {exc}") from exc
    if spiffe_id not in allowed_spiffe_ids:
        raise PermissionError(
            f"Unauthorized SPIFFE ID {spiffe_id!r}; expected one of {sorted(allowed_spiffe_ids)}."
        )
    return spiffe_id


def _write_private_bytes(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        path.unlink()
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "wb") as handle:
        handle.write(data)


def _serialize_key_pem(key: ec.EllipticCurvePrivateKey) -> bytes:
    return key.private_bytes(
        encoding=serialization.Encoding.PEM,
        format=serialization.PrivateFormat.PKCS8,
        encryption_algorithm=serialization.NoEncryption(),
    )


def _serialize_cert_pem(cert: x509.Certificate) -> bytes:
    return cert.public_bytes(serialization.Encoding.PEM)


def provision_consortium_pki(
    out_dir: Path,
    *,
    trust_domain: str = TRUST_DOMAIN,
    ttl_hours: int = 24,
    ca_kek_secret: bytes | bytearray | None = None,
) -> Dict[str, Any]:
    """
    Provision isolated per-workload X.509-SVID bundles for Level 1 Zero-Trust:
        out_dir/ca/trust_bundle.pem
        out_dir/ca/root_ca.key(.enc)
        out_dir/gateway/{svid.pem, svid.key}
        out_dir/server-flower/{svid.pem, svid.key}
        out_dir/server-release/{svid.pem, svid.key}
        out_dir/clients/{bachmai,choray,hue}/{svid.pem, svid.key}
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    ca_key, ca_cert = generate_root_ca(trust_domain=trust_domain)
    ca_cert_pem = _serialize_cert_pem(ca_cert)

    ca_dir = out_dir / "ca"
    ca_dir.mkdir(parents=True, exist_ok=True)
    (ca_dir / "trust_bundle.pem").write_bytes(ca_cert_pem)

    ca_key_buf = bytearray(_serialize_key_pem(ca_key))
    try:
        if ca_kek_secret is not None:
            encrypted_ca = encrypt_secret(ca_key_buf, ca_kek_secret)
            _write_private_bytes(ca_dir / "root_ca.key.enc", encrypted_ca)
            ca_key_rel = "ca/root_ca.key.enc"
        else:
            _write_private_bytes(ca_dir / "root_ca.key", bytes(ca_key_buf))
            ca_key_rel = "ca/root_ca.key"
    finally:
        zeroize_buffer(ca_key_buf)

    issued: Dict[str, Dict[str, Any]] = {}
    for name, spec in DEFAULT_WORKLOAD_SPECS.items():
        leaf_key, leaf_cert = issue_x509_svid(
            ca_key,
            ca_cert,
            spec["spiffe_id"],
            trust_domain=trust_domain,
            dns_names=spec["dns_names"],
            ip_addresses=spec["ip_addresses"],
            ttl_hours=ttl_hours,
        )
        target_dir = out_dir / spec["subdir"]
        target_dir.mkdir(parents=True, exist_ok=True)
        (target_dir / "svid.pem").write_bytes(_serialize_cert_pem(leaf_cert))
        leaf_key_buf = bytearray(_serialize_key_pem(leaf_key))
        try:
            _write_private_bytes(target_dir / "svid.key", bytes(leaf_key_buf))
        finally:
            zeroize_buffer(leaf_key_buf)
        issued[name] = {
            "spiffe_id": spec["spiffe_id"],
            "cert": f"{spec['subdir']}/svid.pem",
            "key": f"{spec['subdir']}/svid.key",
            "not_after_utc": leaf_cert.not_valid_after_utc.isoformat(),
        }

    manifest = {
        "trust_domain": trust_domain,
        "ttl_hours": ttl_hours,
        "ca_bundle": "ca/trust_bundle.pem",
        "ca_key": ca_key_rel,
        "workloads": issued,
    }
    (out_dir / "pki_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return manifest


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Provision SPIFFE X.509-SVID PKI for NT219 FL.")
    parser.add_argument("--out", type=Path, required=True, help="Output directory for isolated PKI tree")
    parser.add_argument("--trust-domain", default=TRUST_DOMAIN)
    parser.add_argument("--ttl-hours", type=int, default=24)
    parser.add_argument("--kek-secret", type=Path, default=None, help="Encrypt Root CA key using KEK secret file")
    args = parser.parse_args(argv)

    secret_buf = read_kek_secret(args.kek_secret) if args.kek_secret else None
    try:
        manifest = provision_consortium_pki(
            args.out,
            trust_domain=args.trust_domain,
            ttl_hours=args.ttl_hours,
            ca_kek_secret=secret_buf,
        )
    finally:
        if secret_buf is not None:
            zeroize_buffer(secret_buf)
    print(f"Provisioned SPIFFE PKI ({manifest['trust_domain']}) with {len(manifest['workloads'])} SVIDs at {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
