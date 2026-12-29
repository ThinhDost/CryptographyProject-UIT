"""
Prepare an isolated Level 1 Zero-Trust run directory (Flow F0).
Responsible: TV3 (Infra, Robustness & Post-Quantum Cryptography Engineer)

Creates strictly separated folders so Docker mounts follow Least Privilege:
    <out>/ca/trust_bundle.pem          (shared public Root CA bundle)
    <out>/ca/root_ca.key.enc           (encrypted Root CA private key)
    <out>/gateway/{svid.pem, svid.key} (spiffe://fl.uit/gw/envoy)
    <out>/server-flower/{svid.pem, svid.key}
    <out>/server-release/{svid.pem, svid.key}
    <out>/clients/{bachmai,choray,hue}/{svid.pem, svid.key}
    <out>/server-keys/signing.key.enc  (AES-256-GCM encrypted ML-DSA-65 key; NO plaintext!)
    <out>/public/trusted.pub           (ML-DSA-65 public key for 3 hospitals)
    <out>/server-inputs/               (optional initial.npy, reference.npy, heldout.npz)

The KEK secret file itself is NEVER copied into <out> or the repository.
"""
from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path
from typing import Optional, Sequence

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.pqc.keystore import read_kek_secret, zeroize_buffer
from src.pqc.provision import create_identity
from src.pqc.spiffe_ca import provision_consortium_pki


def prepare_run(
    out_dir: Path,
    kek_secret_path: Path,
    *,
    ttl_hours: int = 24,
    inputs_from: Optional[Path] = None,
) -> Path:
    """Generate isolated SPIFFE PKI and AES-256-GCM encrypted ML-DSA-65 identity."""
    out_dir = out_dir.resolve()
    kek_secret_path = kek_secret_path.resolve()
    if out_dir in kek_secret_path.parents or kek_secret_path.parent == out_dir:
        raise ValueError(
            "Separation of Trust Domains violated: KEK secret file must live OUTSIDE the run directory."
        )

    secret_buf = read_kek_secret(kek_secret_path)
    try:
        out_dir.mkdir(parents=True, exist_ok=True)
        provision_consortium_pki(out_dir, ttl_hours=ttl_hours, ca_kek_secret=secret_buf)
        create_identity(
            out_dir / "server-keys",
            encrypt=True,
            kek_secret=secret_buf,
            pub_dir=out_dir / "public",
        )
    finally:
        zeroize_buffer(secret_buf)

    inputs_dir = out_dir / "server-inputs"
    inputs_dir.mkdir(parents=True, exist_ok=True)
    if inputs_from is not None:
        for fname in ("initial.npy", "reference.npy", "heldout.npz"):
            src_file = inputs_from / fname
            if src_file.exists():
                shutil.copy2(src_file, inputs_dir / fname)

    return out_dir


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Prepare isolated Zero-Trust Level 1 run directory.")
    parser.add_argument("--out", type=Path, required=True, help="New directory for the prepared run")
    parser.add_argument("--kek-secret", type=Path, required=True, help="Out-of-repo KEK secret file (>= 8 bytes)")
    parser.add_argument("--ttl-hours", type=int, default=24)
    parser.add_argument("--inputs-from", type=Path, default=None, help="Optional dir with initial.npy, reference.npy, heldout.npz")
    args = parser.parse_args(argv)

    run_dir = prepare_run(args.out, args.kek_secret, ttl_hours=args.ttl_hours, inputs_from=args.inputs_from)
    print(f"Prepared isolated Level 1 Zero-Trust run directory at: {run_dir}")
    print("Next steps (PowerShell):")
    print(f'  $env:ZT_RUN = "{run_dir}"')
    print(f'  $env:FL_KEK_FILE = "{args.kek_secret.resolve()}"')
    print("  docker compose -f docker/compose.zero_trust.yml up --build")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
