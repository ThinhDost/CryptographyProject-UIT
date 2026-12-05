"""
TV3 End-to-End Controls Demonstration Runner (F5 -> F10 -> F12 -> F2/F3 & F13/F14)
Responsible: TV3 (Infra, Robustness & Post-Quantum Cryptography Engineer)

Runs all TV3 security, robustness, and post-quantum provenance controls on CPU
in a single reproducible invocation and persists structured JSON evidence
(Corpora D3, D7, D8 plus an isolated summary) into ``--run`` directory.

Usage:
    python -m src.infra.demo_tv3_all
    python -m src.infra.demo_tv3_all --run checkpoint/tv3-live-demo
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sqlite3
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict

import numpy as np
import torch

from src.common import config
from src.federation.server import RoundManifest
from src.infra.corpus_recorder import CorpusRecorder
from src.infra.secagg_benchmark import profile_round
from src.infra.tv3_evaluation import evaluate_run
from src.ml.models.toy_cnn import ToyCNN
from src.pqc.mldsa_signer import MLDSASigner
from src.pqc.provenance import accept_release, sign_manifest, verify_manifest
from src.pqc.provision import create_identity
from src.robustness.l2_clipping import clip_l2
from src.robustness.validation_gate import check_aggregate


def _build_synthetic_models_and_heldout(tmp_dir: Path) -> tuple[np.ndarray, np.ndarray, Path]:
    """Create deterministic ToyCNN reference/backdoored weight vectors and a small control heldout set."""
    heldout_path = tmp_dir / "heldout_control.npz"
    images = np.zeros((config.NUM_CLIENTS_N, *config.IMAGE_SIZE), dtype=np.uint8)
    labels = np.ones(len(images), dtype=np.int64)
    np.savez(
        heldout_path,
        clean_images=images,
        clean_labels=labels,
        trigger_images=images.copy(),
        trigger_labels=labels.copy(),
    )

    model = ToyCNN()
    with torch.no_grad():
        for param in model.parameters():
            param.zero_()
        model.fc2.bias[1] = 1.0
        reference_weights = model.get_flattened_parameters().numpy().copy()

        # Backdoored candidate flips prediction toward BACKDOOR_TARGET_LABEL (0 = Normal).
        model.fc2.bias[config.BACKDOOR_TARGET_LABEL] = 2.0
        backdoor_weights = model.get_flattened_parameters().numpy().copy()

    return reference_weights, backdoor_weights, heldout_path


def run_tv3_demo(run_dir: Path) -> Dict[str, Any]:
    """Execute F5, F10/D3, F12/D7, and F2/F3/F13/F14/D8 controls and persist all evidence."""
    run_dir = run_dir.resolve()
    run_dir.mkdir(parents=True, exist_ok=False)

    # ------------------------------------------------------------------
    # STAGE 1: Flow F5 — Local L2 Norm Clipping vs Constrain-and-Scale
    # ------------------------------------------------------------------
    rng = np.random.default_rng(42)
    raw_unit = rng.standard_normal(config.TOTAL_MODEL_PARAMS).astype(np.float64)
    raw_unit /= np.linalg.norm(raw_unit)
    # Simulate Byzantine amplification (gamma = 10 -> norm ~ 48.32)
    malicious_delta = (raw_unit * 4.832 * config.CONSTRAIN_AND_SCALE_GAMMA).astype(np.float32)
    norm_before = float(np.linalg.norm(malicious_delta.astype(np.float64)))
    clipped_delta = clip_l2(malicious_delta)
    norm_after = float(np.linalg.norm(clipped_delta.astype(np.float64)))
    if norm_after > config.L2_NORM_CLIPPING_BOUND:
        raise RuntimeError(f"F5 clipping failed: {norm_after} > {config.L2_NORM_CLIPPING_BOUND}")

    # ------------------------------------------------------------------
    # STAGE 2: Flow F10 + SecAgg+ Reference Benchmark (Corpus D3)
    # ------------------------------------------------------------------
    d3_recorder = CorpusRecorder(str(run_dir))
    for active_count in (config.NUM_CLIENTS_N, config.THRESHOLD_T):
        profile_round(active_count, d3_recorder)

    probe_total = np.zeros(config.TOTAL_MODEL_PARAMS, dtype=np.float32)
    probe_total[0] = 3.5
    ok_at_2, norm_2, bound_2 = check_aggregate(probe_total, config.THRESHOLD_T)
    ok_at_3, norm_3, bound_3 = check_aggregate(probe_total, config.NUM_CLIENTS_N)
    if ok_at_2 or not ok_at_3:
        raise RuntimeError("F10 dynamic aggregate norm boundary check failed.")

    # ------------------------------------------------------------------
    # STAGE 3: Flow F12 — Held-out Validation Gate (ADMIT vs REJECT)
    # ------------------------------------------------------------------
    registry_path = run_dir / "accepted_releases.sqlite"
    identity_dir = run_dir / "identity_demo_only"
    create_identity(identity_dir)
    cohort = list(range(1, config.NUM_CLIENTS_N + 1))

    with tempfile.TemporaryDirectory() as tmp:
        reference_weights, backdoor_weights, heldout_path = _build_synthetic_models_and_heldout(Path(tmp))
        admit_dir = run_dir / "admit"
        reject_dir = run_dir / "reject"

        admitted = evaluate_run(
            reference_weights,
            reference_weights,
            heldout_path,
            admit_dir,
            "synthetic_control",
            round_id=1,
            version=config.INITIAL_SYSTEM_VERSION,
            cohort=cohort,
            registry=registry_path,
            key_dir=identity_dir,
        )
        rejected = evaluate_run(
            reference_weights,
            backdoor_weights,
            heldout_path,
            reject_dir,
            "synthetic_control",
            round_id=2,
            version=config.INITIAL_SYSTEM_VERSION + 1,
            cohort=cohort,
            registry=registry_path,
            key_dir=identity_dir,
        )

    if not admitted or rejected or (reject_dir / "release").exists():
        raise RuntimeError("F12 Validation Gate produced unexpected ADMIT/REJECT outcome.")

    with sqlite3.connect(registry_path) as conn:
        stored_version, stored_model = conn.execute(
            "SELECT version, model FROM current_release WHERE id = 1"
        ).fetchone()
    expected_bytes = reference_weights.astype("<f4").tobytes()
    expected_hash = hashlib.sha256(expected_bytes).hexdigest()
    if stored_version != config.INITIAL_SYSTEM_VERSION or stored_model != expected_bytes:
        raise RuntimeError("SQLite release registry was mutated after F12 rejection.")

    # ------------------------------------------------------------------
    # STAGE 4: Flow F2/F3 & F13/F14 — ML-DSA-65 Tamper & Rollback Tests
    # ------------------------------------------------------------------
    public_key = (identity_dir / "trusted.pub").read_bytes()
    secret_key_buf = bytearray((identity_dir / "signing.key").read_bytes())
    signer = MLDSASigner()
    try:
        manifest = RoundManifest(
            round_id=1,
            model_hash=expected_hash,
            clipping_bound=config.L2_NORM_CLIPPING_BOUND,
            active_cohort=cohort,
            version_monotonic=config.INITIAL_SYSTEM_VERSION,
        )
        manifest_sig = sign_manifest(manifest, secret_key_buf)
    finally:
        signer.zeroize(secret_key_buf)

    manifest_valid = verify_manifest(
        manifest, manifest_sig, expected_bytes, public_key,
        expected_round=1, expected_version=config.INITIAL_SYSTEM_VERSION,
    )
    tampered_manifest = RoundManifest(
        round_id=1,
        model_hash=expected_hash,
        clipping_bound=100.0,  # Attacker tries to disable L2 clipping bound
        active_cohort=cohort,
        version_monotonic=config.INITIAL_SYSTEM_VERSION,
    )
    tampered_manifest_rejected = not verify_manifest(
        tampered_manifest, manifest_sig, expected_bytes, public_key,
        expected_round=1, expected_version=config.INITIAL_SYSTEM_VERSION,
    )

    envelope = json.loads((admit_dir / "release" / "release.json").read_text(encoding="utf-8"))
    admit_recorder = CorpusRecorder(str(admit_dir))
    attack_results: Dict[str, bool] = {}
    for attack_name, payload in [
        ("rollback_replay", expected_bytes),
        ("checkpoint_tamper_1byte", backdoor_weights.astype("<f4").tobytes()),
    ]:
        try:
            accept_release(registry_path, envelope, payload, public_key)
        except ValueError as err:
            attack_results[attack_name] = True
            admit_recorder.record_entry(
                "D8",
                {
                    "event": attack_name,
                    "input_source": "synthetic_control",
                    "round_id": 1,
                    "blocked": True,
                    "reason": str(err),
                    "retained_hash": expected_hash,
                    "version": stored_version,
                },
            )
        else:
            raise RuntimeError(f"Security attack was not blocked: {attack_name}")

    # Persist F5 clipping evidence into run_dir D7 as well
    d3_recorder.record_entry(
        "D7",
        {
            "event": "F5_L2_Clipping_Control",
            "input_source": "synthetic_byzantine_vector",
            "clipping_bound": config.L2_NORM_CLIPPING_BOUND,
            "gamma_simulated": config.CONSTRAIN_AND_SCALE_GAMMA,
            "norm_before": norm_before,
            "norm_after": norm_after,
            "f10_probe_norm": norm_2,
            "f10_rejected_at_2_nodes": not ok_at_2,
            "f10_admitted_at_3_nodes": ok_at_3,
        },
    )

    summary: Dict[str, Any] = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "run_dir": str(run_dir),
        "f5_l2_clipping": {
            "raw_norm": round(norm_before, 4),
            "clipped_norm": round(norm_after, 6),
            "bound": config.L2_NORM_CLIPPING_BOUND,
            "passed": norm_after <= config.L2_NORM_CLIPPING_BOUND,
        },
        "f10_aggregate_norm": {
            "probe_norm": norm_2,
            "bound_2_nodes": bound_2,
            "rejected_at_2_nodes": not ok_at_2,
            "bound_3_nodes": bound_3,
            "admitted_at_3_nodes": ok_at_3,
        },
        "f12_validation_gate": {
            "clean_candidate_admitted": admitted,
            "backdoor_candidate_rejected": not rejected,
            "retained_version": stored_version,
            "retained_model_sha256": expected_hash,
        },
        "pqc_mldsa65_provenance": {
            "algorithm": config.PQC_ALGORITHM_NAME,
            "public_key_bytes": len(public_key),
            "signature_bytes": len(manifest_sig),
            "manifest_verified": manifest_valid,
            "manifest_tamper_blocked": tampered_manifest_rejected,
            "rollback_replay_blocked": attack_results["rollback_replay"],
            "checkpoint_tamper_blocked": attack_results["checkpoint_tamper_1byte"],
            "secret_key_zeroized": all(b == 0 for b in secret_key_buf),
        },
        "docker_f13_admit_path": str(admit_dir),
    }

    (run_dir / "tv3_demo_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return summary


def format_demo_summary(summary: Dict[str, Any]) -> str:
    """Format a clear Vietnamese demonstration readout for live classroom presentation."""
    f5 = summary["f5_l2_clipping"]
    f10 = summary["f10_aggregate_norm"]
    f12 = summary["f12_validation_gate"]
    pqc = summary["pqc_mldsa65_provenance"]
    return "\n".join([
        "========================================================================",
        "  TRÌNH DIỄN HỆ THỐNG PHÒNG VỆ & PQC CỦA TV3 (CPU-ONLY · 4 BƯỚC)",
        "========================================================================",
        f"[1] F5 · L2 Norm Clipping (C = {f5['bound']:.2f}):",
        f"    Vector phản bội (gamma=10): chuẩn {f5['raw_norm']:.2f} -> co về {f5['clipped_norm']:.6f} | ĐẠT: {f5['passed']}",
        f"[2] F10 · Aggregate Norm Check & SecAgg+ Benchmark (Corpus D3):",
        f"    Tổng thử nghiệm ||Y||2 = {f10['probe_norm']:.2f}:",
        f"      - Khi TW Huế rớt mạng (2 nút, cận {f10['bound_2_nodes']:.2f}) -> TỪ CHỐI: {f10['rejected_at_2_nodes']}",
        f"      - Khi đủ 3 bệnh viện  (3 nút, cận {f10['bound_3_nodes']:.2f}) -> CHẤP NHẬN: {f10['admitted_at_3_nodes']}",
        f"[3] F12 · Held-out Validation Gate (Corpus D7):",
        f"    Ứng viên sạch -> ADMIT: {f12['clean_candidate_admitted']} | Ứng viên Backdoor -> REJECT: {f12['backdoor_candidate_rejected']}",
        f"    Kho SQLite bảo toàn phiên bản v{f12['retained_version']} (SHA-256: {f12['retained_model_sha256'][:16]}...)",
        f"[4] F2/F3 & F13/F14 · Hậu lượng tử {pqc['algorithm']} (NIST FIPS 204 · Corpus D8):",
        f"    PK = {pqc['public_key_bytes']} B | Sig = {pqc['signature_bytes']} B | Zeroize SK RAM: {pqc['secret_key_zeroized']}",
        f"    Xác minh Manifest hợp lệ : {pqc['manifest_verified']}",
        f"    Chặn sửa 1 tham số F2    : {pqc['manifest_tamper_blocked']}",
        f"    Chặn tấn công Rollback   : {pqc['rollback_replay_blocked']}",
        f"    Chặn sửa 1 byte Model    : {pqc['checkpoint_tamper_blocked']}",
        "------------------------------------------------------------------------",
        f"Minh chứng đã lưu tại: {summary['run_dir']}",
        "Lệnh kiểm chứng tiếp trên 4 container Docker (F13):",
        f"  $env:TV3_RUN = '{summary['docker_f13_admit_path']}'",
        "  docker compose up --build",
        "========================================================================",
    ])


def main() -> int:
    parser = argparse.ArgumentParser(description="Run all TV3 security and PQC controls in one command.")
    parser.add_argument("--run", type=Path, default=None, help="Output directory for isolated run evidence.")
    args = parser.parse_args()

    run_dir = args.run
    if run_dir is None:
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        run_dir = Path("checkpoint") / f"tv3-live-{stamp}"

    summary = run_tv3_demo(run_dir)
    print(format_demo_summary(summary))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
