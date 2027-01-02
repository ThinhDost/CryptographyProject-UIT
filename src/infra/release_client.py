"""Bệnh viện tải bản đã phát hành, xác minh bằng khóa đã cấp và lưu checkpoint theo phiên bản.

Hỗ trợ cả chế độ tương thích ngược (HTTP/file cục bộ) lẫn chế độ Zero-Trust
**HTTPS + mTLS 1.3** xác thực chéo bằng X.509-SVID chuẩn SPIFFE.
"""
from __future__ import annotations

import argparse
import http.client
import json
import ssl
from pathlib import Path
from typing import Optional, Tuple
from urllib.parse import urlparse
from urllib.request import urlopen

from src.common.config import PARAM_VECTOR_BYTES
from src.infra.corpus_recorder import CorpusRecorder
from src.pqc.provenance import accept_release, accept_release_encrypted
from src.pqc.spiffe_ca import verify_spiffe_peer


def _build_client_ssl_context(
    ca_bundle: Path,
    client_cert: Path,
    client_key: Path,
) -> ssl.SSLContext:
    ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
    ctx.minimum_version = ssl.TLSVersion.TLSv1_3
    ctx.verify_mode = ssl.CERT_REQUIRED
    ctx.check_hostname = True
    ctx.load_verify_locations(cafile=str(ca_bundle))
    ctx.load_cert_chain(certfile=str(client_cert), keyfile=str(client_key))
    return ctx


def _fetch_mtls(
    server: str,
    *,
    ca_bundle: Path,
    client_cert: Path,
    client_key: Path,
    expected_server_spiffe: Optional[str] = None,
    timeout: int = 30,
) -> Tuple[dict, bytes]:
    parsed = urlparse(server)
    if parsed.scheme != "https" or not parsed.hostname:
        raise ValueError(f"mTLS release fetch requires an https:// URL, got {server!r}.")
    port = parsed.port or 443
    base_path = parsed.path.rstrip("/")
    ctx = _build_client_ssl_context(ca_bundle, client_cert, client_key)

    conn = http.client.HTTPSConnection(parsed.hostname, port, timeout=timeout, context=ctx)
    try:
        conn.connect()
        if expected_server_spiffe is not None:
            peer_der = conn.sock.getpeercert(binary_form=True)
            verify_spiffe_peer(peer_der, {expected_server_spiffe})

        conn.request("GET", f"{base_path}/release.json")
        resp_env = conn.getresponse()
        env_raw = resp_env.read()
        if resp_env.status != 200:
            raise RuntimeError(f"GET /release.json failed with HTTP {resp_env.status}: {env_raw.decode('utf-8', 'ignore')}")
        envelope = json.loads(env_raw.decode("utf-8"))

        conn.request("GET", f"{base_path}/model.bin")
        resp_model = conn.getresponse()
        model = resp_model.read(PARAM_VECTOR_BYTES + 1)
        if resp_model.status != 200:
            raise RuntimeError(f"GET /model.bin failed with HTTP {resp_model.status}")
        return envelope, model
    finally:
        conn.close()


def receive(
    server: str,
    trusted_key: Path,
    state: Path,
    hospital: str,
    *,
    ca_bundle: Optional[Path] = None,
    client_cert: Optional[Path] = None,
    client_key: Optional[Path] = None,
    expected_server_spiffe: Optional[str] = None,
    storage_key: Optional[bytes | bytearray] = None,
    enable_hash_chain: bool = False,
) -> int:
    """Cổng phân phối phục vụ release.json và model.bin; khóa tin cậy đến từ tệp riêng."""
    if ca_bundle is not None or client_cert is not None or client_key is not None:
        if not (ca_bundle and client_cert and client_key):
            raise ValueError("mTLS mode requires all three: ca_bundle, client_cert, and client_key.")
        envelope, model = _fetch_mtls(
            server,
            ca_bundle=ca_bundle,
            client_cert=client_cert,
            client_key=client_key,
            expected_server_spiffe=expected_server_spiffe,
        )
    else:
        parsed = urlparse(server)
        if parsed.scheme not in ("http", "https") or not parsed.netloc:
            raise ValueError(f"Release server URL must use http:// or https://, got {server!r}.")
        with urlopen(server + "/release.json", timeout=30) as response:
            envelope = json.load(response)
        with urlopen(server + "/model.bin", timeout=30) as response:
            model = response.read(PARAM_VECTOR_BYTES + 1)

    if storage_key is not None:
        version = accept_release_encrypted(
            state / "client.sqlite",
            envelope,
            model,
            trusted_key.read_bytes(),
            storage_key,
        )
    else:
        version = accept_release(
            state / "client.sqlite",
            envelope,
            model,
            trusted_key.read_bytes(),
        )
    CorpusRecorder(str(state), enable_hash_chain=enable_hash_chain).record_entry(
        "D8",
        {
            "event": "client_accepted_release",
            "client_id": hospital,
            "version_monotonic": version,
            "round_id": envelope["metadata"]["round_id"],
            "model_hash": envelope["metadata"]["model_hash"],
            "mtls_enabled": ca_bundle is not None,
        },
    )
    return version


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--server", required=True)
    parser.add_argument("--trusted-key", type=Path, required=True)
    parser.add_argument("--state", type=Path, required=True)
    parser.add_argument("--hospital", required=True)
    parser.add_argument("--ca-bundle", type=Path, default=None)
    parser.add_argument("--client-cert", type=Path, default=None)
    parser.add_argument("--client-key", type=Path, default=None)
    parser.add_argument("--expected-server-spiffe", default=None)
    parser.add_argument("--storage-key-file", type=Path, default=None, help="Optional 32-byte key file for AES-256-GCM SQLite storage")
    parser.add_argument("--hash-chain", action="store_true")
    args = parser.parse_args()
    storage_key_buf = bytearray(args.storage_key_file.read_bytes()) if args.storage_key_file else None
    try:
        version = receive(
            args.server,
            args.trusted_key,
            args.state,
            args.hospital,
            ca_bundle=args.ca_bundle,
            client_cert=args.client_cert,
            client_key=args.client_key,
            expected_server_spiffe=args.expected_server_spiffe,
            storage_key=storage_key_buf,
            enable_hash_chain=args.hash_chain,
        )
        print("Đã nhận phiên bản", version)
    finally:
        if storage_key_buf is not None:
            from src.pqc.keystore import zeroize_buffer

            zeroize_buffer(storage_key_buf)
