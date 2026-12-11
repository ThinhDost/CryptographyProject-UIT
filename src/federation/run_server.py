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

from src.common.config import TOTAL_MODEL_PARAMS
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
    parser.add_argument("--trusted-pub", type=Path, required=True)
    parser.add_argument("--registry", type=Path, required=True)
    parser.add_argument("--evidence", type=Path, default=Path(_env("TV1_EVIDENCE", "evidence")))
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

    secret_key = bytearray(args.signing_key.read_bytes())
    public_key = args.trusted_pub.read_bytes()
    reference_model = load_model(args.reference_model)
    clean_loader, trigger_loader, _clean_images, _trigger_images = _load_heldout(args.heldout)
    validation_gate = ValidationGate(reference_model, clean_loader, trigger_loader)

    def sign_manifest(manifest: Any) -> bytes:
        return tv3_sign_manifest(manifest, bytes(secret_key))

    def sign_release(model: bytes, round_id: int, version: int, cohort: list[int]) -> dict[str, Any]:
        return tv3_sign_release(model, round_id, version, cohort, bytes(secret_key))

    def accept_release(envelope: dict[str, Any], model: bytes, expected_base: bytes) -> int:
        return tv3_accept_release(
            args.registry,
            envelope,
            model,
            public_key,
            expected_base=expected_base,
        )

    def evidence(event: dict[str, Any]) -> None:
        # Real TV3 recorder is selected when available; the compat fallback is
        # explicit and warns rather than silently claiming a production corpus.
        try:
            from src.infra.corpus_recorder import CorpusRecorder

            CorpusRecorder(str(args.evidence)).record_event(event)
        except ImportError:
            compat_record_event(event)

    def zeroize() -> None:
        # The TV1 server clears its own round state.  This callback is reserved
        # for TV3 key buffers supplied by the caller.
        compat_zeroize(secret_key)

    return {
        "validation_gate_fn": validation_gate,
        "manifest_sign_fn": sign_manifest,
        "release_sign_fn": sign_release,
        "release_accept_fn": accept_release,
        "evidence_recorder_fn": evidence,
        "zeroize_fn": zeroize,
    }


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
    strategy = create_secagg_strategy(
        initial_model,
        data_source=args.data_source,
        **callbacks,
    )
    fl.server.start_server(
        server_address=f"{args.host}:{args.port}",
        # One logical FL round is driven by the strategy as four SecAgg+
        # phases plus the optional F13 release acknowledgement.
        config=fl.server.ServerConfig(
            num_rounds=args.num_rounds * strategy.flower_rounds_per_logical_round
        ),
        strategy=strategy,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
