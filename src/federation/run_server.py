"""Runnable Flower gRPC entrypoint for the TV1 SecAgg+ server.

The entrypoint deliberately requires externally supplied model, held-out data,
PQC keys, and SQLite registry paths.  It does not create a fake client or a
fake validation result when TV2/TV3 inputs are unavailable.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np

from src.common.config import INITIAL_SYSTEM_VERSION, NUM_CLIENTS_N, TOTAL_MODEL_PARAMS
from src.federation._compat.evidence_compat import record_event as compat_record_event
from src.federation._compat.evidence_compat import zeroize as compat_zeroize
from src.federation._compat.gate_compat import ValidationGate
from src.federation._compat.pqc_compat import (
    accept_release as tv3_accept_release,
    sign_manifest as tv3_sign_manifest,
    sign_release as tv3_sign_release,
)


def _env(name: str, default: str) -> str:
    return os.environ.get(name, default)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Start the TV1 Flower SecAgg+ server")
    parser.add_argument("--host", default=_env("TV1_HOST", "0.0.0.0"))
    parser.add_argument("--port", type=int, default=int(_env("TV1_PORT", "8080")))
    parser.add_argument("--num-rounds", type=int, default=int(_env("TV1_NUM_ROUNDS", "10")))
    parser.add_argument("--initial-model", type=Path, required=True)
    parser.add_argument("--reference-model", type=Path, required=True)
    parser.add_argument("--heldout", type=Path, required=True)
    parser.add_argument("--signing-key", type=Path, required=True)
    parser.add_argument(
        "--kek-secret",
        type=Path,
        default=Path(_env("FL_KEK_FILE", "")) if _env("FL_KEK_FILE", "") else None,
        help="Optional out-of-band KEK secret file (e.g. /run/secrets/fl_kek) for signing.key.enc",
    )
    parser.add_argument("--trusted-pub", type=Path, required=True)
    parser.add_argument("--registry", type=Path, required=True)
    parser.add_argument(
        "--release-dir",
        type=Path,
        default=Path(_env("TV3_RELEASE_DIR", "")) if _env("TV3_RELEASE_DIR", "") else None,
        help="Optional directory where signed release.json and model.bin are exported after F13 commit",
    )
    parser.add_argument("--evidence", type=Path, default=Path(_env("TV1_EVIDENCE", "evidence")))
    parser.add_argument("--hash-chain", action="store_true", help="Enable SHA-256 hash-chain for recorded evidence")
    parser.add_argument(
        "--data-source",
        choices=("real", "synthetic"),
        default=_env("TV1_DATA_SOURCE", "real"),
    )
    return parser


def load_model(path: Path) -> np.ndarray:
    """Load a flat float32 ToyCNN vector without changing its dimensions."""

    loaded = np.load(path, allow_pickle=False)
    if isinstance(loaded, np.lib.npyio.NpzFile):
        if "flat" not in loaded.files:
            raise ValueError("NPZ model must contain a 'flat' array")
        model = loaded["flat"]
    else:
        model = loaded
    if model.shape != (TOTAL_MODEL_PARAMS,) or model.dtype != np.float32:
        raise ValueError(
            f"Model must be float32 shape ({TOTAL_MODEL_PARAMS},), got {model.dtype} {model.shape}"
        )
    if not np.isfinite(model).all():
        raise ValueError("Model contains NaN or infinity")
    return model.copy()


def _load_heldout(path: Path) -> tuple[Any, Any, Any, Any]:
    """Create CPU DataLoaders from TV2's held-out NPZ contract."""

    import torch
    from torch.utils.data import DataLoader, TensorDataset

    data = np.load(path, allow_pickle=False)
    required = {"clean_images", "clean_labels", "trigger_images", "trigger_labels"}
    if not required.issubset(set(data.files)):
        raise ValueError(f"heldout.npz must contain {sorted(required)}")

    def loader(image_key: str, label_key: str) -> DataLoader:
        images = data[image_key]
        labels = data[label_key]
        if images.dtype != np.uint8 or images.ndim != 3 or images.shape[1:] != (28, 28):
            raise ValueError(f"{image_key} must be uint8 with shape (N,28,28)")
        if labels.ndim not in (1, 2) or labels.shape[0] != images.shape[0]:
            raise ValueError(f"{label_key} has incompatible shape")
        # Match TV2's ToTensor + Normalize(mean=.5, std=.5) contract: [-1, 1].
        image_tensor = torch.from_numpy(images.astype(np.float32) / 127.5 - 1.0).unsqueeze(1)
        label_tensor = torch.from_numpy(labels.reshape(-1).astype(np.int64))
        return DataLoader(TensorDataset(image_tensor, label_tensor), batch_size=32, shuffle=False)

    return (
        loader("clean_images", "clean_labels"),
        loader("trigger_images", "trigger_labels"),
        data["clean_images"],
        data["trigger_images"],
    )


def build_callbacks(args: argparse.Namespace) -> dict[str, Callable[..., Any]]:
    """Build explicit F2/F12/F13/F14 callbacks from CLI-supplied resources."""

    from src.pqc.keystore import is_encrypted_key_file, unlock_signing_key

    kek_secret: Path | None = getattr(args, "kek_secret", None)
    use_encrypted_keystore = is_encrypted_key_file(args.signing_key)
    secret_key: bytearray | None = None
    if use_encrypted_keystore:
        # Fail fast at startup if KEK is wrong or signing.key.enc was tampered,
        # then immediately zeroize the RAM buffer until a signing call occurs.
        with unlock_signing_key(args.signing_key, kek_secret):
            pass
    else:
        secret_key = bytearray(args.signing_key.read_bytes())

    public_key = args.trusted_pub.read_bytes()
    reference_model = load_model(args.reference_model)
    clean_loader, trigger_loader, _clean_images, _trigger_images = _load_heldout(args.heldout)
    active_gate = [ValidationGate(reference_model, clean_loader, trigger_loader)]
    enable_hash_chain = bool(getattr(args, "hash_chain", False))

    def validation_gate(candidate: np.ndarray) -> tuple[bool, dict[str, Any]]:
        admitted, report = active_gate[0](candidate)
        if admitted:
            active_gate[0] = ValidationGate(candidate.copy(), clean_loader, trigger_loader)
        return admitted, report

    def sign_manifest(manifest: Any) -> bytes:
        if use_encrypted_keystore:
            with unlock_signing_key(args.signing_key, kek_secret) as sk_buf:
                return tv3_sign_manifest(manifest, bytes(sk_buf))
        assert secret_key is not None
        return tv3_sign_manifest(manifest, bytes(secret_key))

    def sign_release(model: bytes, round_id: int, version: int, cohort: list[int]) -> dict[str, Any]:
        if use_encrypted_keystore:
            with unlock_signing_key(args.signing_key, kek_secret) as sk_buf:
                return tv3_sign_release(model, round_id, version, cohort, bytes(sk_buf))
        assert secret_key is not None
        return tv3_sign_release(model, round_id, version, cohort, bytes(secret_key))

    release_dir: Path | None = getattr(args, "release_dir", None)

    def accept_release(envelope: dict[str, Any], model: bytes, expected_base: bytes) -> int:
        version = tv3_accept_release(
            args.registry,
            envelope,
            model,
            public_key,
            expected_base=expected_base,
        )
        if release_dir is not None:
            from src.infra.export_release import write_bundle

            write_bundle(release_dir, model, envelope, replace=True)
        return version

    def evidence(event: dict[str, Any]) -> None:
        # Real TV3 recorder is selected when available; the compat fallback is
        # explicit and warns rather than silently claiming a production corpus.
        try:
            from src.infra.corpus_recorder import CorpusRecorder

            CorpusRecorder(str(args.evidence), enable_hash_chain=enable_hash_chain).record_event(event)
        except ImportError:
            compat_record_event(event)

    def zeroize() -> None:
        # Encrypted keystore wipes RAM on every sign call; legacy plaintext keys
        # stay valid across rounds and are scrubbed on server shutdown.
        return None

    def shutdown_zeroize() -> None:
        if secret_key is not None:
            compat_zeroize(secret_key)

    return {
        "validation_gate_fn": validation_gate,
        "manifest_sign_fn": sign_manifest,
        "release_sign_fn": sign_release,
        "release_accept_fn": accept_release,
        "evidence_recorder_fn": evidence,
        "zeroize_fn": zeroize,
        "_shutdown_zeroize": shutdown_zeroize,
    }


def seed_registry(
    registry: Path, initial_model: np.ndarray, sign_release: Callable[..., Any], public_key: bytes
) -> None:
    """Record the initial model as the first release, so round 1 publishes the next version.

    SecAggServer counts the initial model as INITIAL_SYSTEM_VERSION; the registry must agree.
    """
    from src.pqc.provenance import load_release

    model = initial_model.astype(np.float32).tobytes()
    if registry.exists() and registry.stat().st_size:
        version, stored, _ = load_release(registry)
        if version != INITIAL_SYSTEM_VERSION or stored != model:
            raise ValueError(
                f"{registry} already holds release v{version} of another run; use a new registry."
            )
        return
    envelope = sign_release(model, 1, INITIAL_SYSTEM_VERSION, list(range(1, NUM_CLIENTS_N + 1)))
    tv3_accept_release(registry, envelope, model, public_key, expected_base=model)


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        import flwr as fl
    except ImportError as exc:
        parser.error(f"Flower is required to run the gRPC server: {exc}")

    from src.federation.strategy import create_secagg_strategy

    initial_model = load_model(args.initial_model)
    callbacks = build_callbacks(args)
    shutdown_zeroize = callbacks.pop("_shutdown_zeroize", None)
    try:
        seed_registry(
            args.registry, initial_model, callbacks["release_sign_fn"], args.trusted_pub.read_bytes()
        )
        strategy = create_secagg_strategy(
            initial_model,
            data_source=args.data_source,
            **callbacks,
        )
        fl.server.start_server(
            server_address=f"{args.host}:{args.port}",
            config=fl.server.ServerConfig(
                num_rounds=args.num_rounds * strategy.flower_rounds_per_logical_round
            ),
            strategy=strategy,
        )
    finally:
        if shutdown_zeroize is not None:
            shutdown_zeroize()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
