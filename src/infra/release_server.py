"""
mTLS 1.3 + SPIFFE Release Distribution Server (Flow F13, Internal Port :8081)
Responsible: TV3 (Infra, Robustness & Post-Quantum Cryptography Engineer)

Serves immutable ML-DSA-65 signed release artifacts (``release.json`` and
``model.bin``) strictly over TLS 1.3 mutual authentication, verifying that
every caller presents an X.509-SVID signed by the consortium SPIFFE Root CA
with an allowlisted ``spiffe://`` URI SAN (default: Envoy Gateway
``spiffe://fl.uit/gw/envoy`` for Level 1 Hop-2 Zero-Trust).
"""
from __future__ import annotations

import argparse
import ssl
from functools import partial
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Collection, FrozenSet, Sequence

from src.pqc.spiffe_ca import GATEWAY_SPIFFE_ID, verify_spiffe_peer

ALLOWED_RELEASE_FILES: FrozenSet[str] = frozenset({"/release.json", "/model.bin"})


class _MTLSReleaseHandler(BaseHTTPRequestHandler):
    """Read-only handler serving only ``/release.json`` and ``/model.bin`` to verified SPIFFE peers."""

    def __init__(
        self,
        *args,
        release_dir: Path,
        allowed_spiffe_ids: Collection[str],
        **kwargs,
    ) -> None:
        self.release_dir = release_dir
        self.allowed_spiffe_ids = frozenset(allowed_spiffe_ids)
        super().__init__(*args, **kwargs)

    def do_GET(self) -> None:  # noqa: N802
        try:
            peer_der = self.connection.getpeercert(binary_form=True)
            peer_spiffe = verify_spiffe_peer(peer_der, self.allowed_spiffe_ids)
        except PermissionError as exc:
            self.send_error(HTTPStatus.FORBIDDEN, f"SPIFFE mTLS authorization failed: {exc}")
            return

        if self.path not in ALLOWED_RELEASE_FILES:
            self.send_error(HTTPStatus.NOT_FOUND, "Only /release.json and /model.bin are exposed.")
            return

        target = (self.release_dir / self.path.lstrip("/")).resolve()
        if not target.is_file() or target.parent != self.release_dir.resolve():
            self.send_error(HTTPStatus.NOT_FOUND, "Release artifact not found.")
            return

        payload = target.read_bytes()
        content_type = "application/json" if self.path.endswith(".json") else "application/octet-stream"
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(payload)))
        self.send_header("X-Verified-SPIFFE-ID", peer_spiffe)
        self.end_headers()
        self.wfile.write(payload)

    def log_message(self, format: str, *args) -> None:  # noqa: A002
        return


def build_server_ssl_context(ca_bundle: Path, cert_path: Path, key_path: Path) -> ssl.SSLContext:
    """Create a strict TLS 1.3 server SSLContext requiring client X.509 certificates."""
    ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    ctx.minimum_version = ssl.TLSVersion.TLSv1_3
    ctx.verify_mode = ssl.CERT_REQUIRED
    ctx.load_verify_locations(cafile=str(ca_bundle))
    ctx.load_cert_chain(certfile=str(cert_path), keyfile=str(key_path))
    return ctx


class _MTLSThreadingHTTPServer(ThreadingHTTPServer):
    """Performs TLS 1.3 handshake inside each worker thread so a stalled peer cannot block accept()."""

    def __init__(self, server_address, RequestHandlerClass, *, ssl_context: ssl.SSLContext) -> None:
        self._ssl_context = ssl_context
        super().__init__(server_address, RequestHandlerClass)

    def finish_request(self, request, client_address) -> None:
        request.settimeout(10.0)
        try:
            tls_sock = self._ssl_context.wrap_socket(request, server_side=True)
        except (ssl.SSLError, OSError):
            return
        try:
            self.RequestHandlerClass(tls_sock, client_address, self)
        finally:
            try:
                tls_sock.close()
            except OSError:
                pass


def create_mtls_release_server(
    host: str,
    port: int,
    release_dir: Path,
    *,
    ca_bundle: Path,
    cert_path: Path,
    key_path: Path,
    allowed_spiffe_ids: Collection[str] = (GATEWAY_SPIFFE_ID,),
) -> ThreadingHTTPServer:
    """Instantiate an mTLS 1.3 + SPIFFE ThreadingHTTPServer ready to serve F13 bundles."""
    handler_cls = partial(
        _MTLSReleaseHandler,
        release_dir=release_dir,
        allowed_spiffe_ids=allowed_spiffe_ids,
    )
    ctx = build_server_ssl_context(ca_bundle, cert_path, key_path)
    return _MTLSThreadingHTTPServer((host, port), handler_cls, ssl_context=ctx)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Start the mTLS 1.3 + SPIFFE F13 Release Server.")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8081)
    parser.add_argument("--directory", type=Path, required=True, help="Read-only directory with release.json & model.bin")
    parser.add_argument("--ca-bundle", type=Path, required=True)
    parser.add_argument("--cert", type=Path, required=True)
    parser.add_argument("--key", type=Path, required=True)
    parser.add_argument(
        "--allow-spiffe",
        nargs="+",
        default=[GATEWAY_SPIFFE_ID],
        help="Allowlisted client SPIFFE URI SANs",
    )
    args = parser.parse_args(argv)

    server = create_mtls_release_server(
        args.host,
        args.port,
        args.directory,
        ca_bundle=args.ca_bundle,
        cert_path=args.cert,
        key_path=args.key,
        allowed_spiffe_ids=args.allow_spiffe,
    )
    print(
        f"mTLS 1.3 Release Server listening on https://{args.host}:{args.port} "
        f"(allowed SPIFFE: {args.allow_spiffe})"
    )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
