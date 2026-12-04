"""Chạy F12 trên CPU, ký và kiểm tra ứng viên đạt cổng; lưu D7 và D8 theo từng lần đo."""

import argparse
import hashlib
from pathlib import Path

import numpy as np

from src.common import config
from src.infra.benchmark import measure
from src.infra.export_release import write_bundle
from src.infra.corpus_recorder import CorpusRecorder
from src.pqc.mldsa_signer import MLDSASigner
from src.pqc.provenance import accept_release, sign_release
from src.robustness.evaluation_harness import ValidationGate, load_heldout


def evaluate_run(reference: np.ndarray, candidate: np.ndarray, heldout: Path,
                 run: Path, source: str, round_id: int, version: int,
                 cohort: list[int], *, registry: Path | None = None,
                 key_dir: Path | None = None) -> bool:
    """Ghi minh chứng từng lượt riêng; chế độ tích hợp dùng kho phiên bản và khóa lâu dài."""
    if (registry is None) != (key_dir is None):
        raise ValueError("Cần truyền cả kho phiên bản và thư mục khóa.")
    # Ghi vào thư mục mới để tránh thay số liệu của lần đo trước.
    run.mkdir(parents=True, exist_ok=False)
    recorder = CorpusRecorder(str(run))
    with measure() as timing:
        clean, trigger = load_heldout(heldout)
        gate = ValidationGate(reference, clean, trigger)
        passed, metrics = gate(candidate)
    model = candidate.astype("<f4", copy=False).tobytes()
    common = {"round_id": round_id, "input_source": source,
              "model_hash": hashlib.sha256(model).hexdigest()}
    recorder.record_entry("D7", {**common, **metrics, **timing,
                          "reference_hash": hashlib.sha256(reference.astype("<f4").tobytes()).hexdigest(),
                          "validation_file_hash": hashlib.sha256(heldout.read_bytes()).hexdigest()})
    if not passed:
        return False

    signer = MLDSASigner()
    if key_dir is None:
        public_key, generated, keygen_ms = signer.generate_keypair()
        secret_key = bytearray(generated)
        del generated
    else:
        public_key = (key_dir / "trusted.pub").read_bytes()
        secret_key = bytearray((key_dir / "signing.key").read_bytes())
        keygen_ms = None
    try:
        with measure() as signing:
            envelope = sign_release(model, round_id, version, cohort, secret_key)
    finally:
        signer.zeroize(secret_key)
    with measure() as verifying:
        accept_release(registry or run / "server.sqlite", envelope, model, public_key,
                       expected_base=reference.astype("<f4").tobytes() if registry else None)

    # Docker chỉ nhận thư mục phát hành và khóa công khai được cấp riêng.
    write_bundle(run / "release", model, envelope)
    (run / "trusted.pub").write_bytes(public_key)
    record = {**common, "event": "verified_release", "algorithm": config.PQC_ALGORITHM_NAME,
                          "version_monotonic": version,
                          "sign_ms": signing["wall_ms"], "verify_and_store_ms": verifying["wall_ms"],
                          "signature_bytes": len(bytes.fromhex(envelope["signature"]))}
    if keygen_ms is not None:
        record["keygen_ms"] = keygen_ms
    recorder.record_entry("D8", record)
    return True


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--heldout", type=Path, required=True)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--source", required=True, help="Tên bộ dữ liệu và bản chia đã dùng")
    parser.add_argument("--round", type=int, required=True)
    parser.add_argument("--version", type=int, required=True)
    parser.add_argument("--cohort", type=int, nargs="+", required=True)
    parser.add_argument("--registry", type=Path, required=True, help="Kho SQLite bền vững của máy chủ")
    parser.add_argument("--key-dir", type=Path, required=True, help="Thư mục khóa đã cấp")
    args = parser.parse_args()
    passed = evaluate_run(np.load(args.reference, allow_pickle=False),
                          np.load(args.candidate, allow_pickle=False), args.heldout, args.run,
                          args.source, args.round, args.version, args.cohort,
                          registry=args.registry, key_dir=args.key_dir)
    print("ADMIT" if passed else "REJECT", args.run)


if __name__ == "__main__":
    main()
