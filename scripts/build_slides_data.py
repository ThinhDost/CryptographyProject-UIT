"""Deterministic offline data bundler for the Secure FL defense web slide deck.

Reads verified experimental evidence from ``evidence/`` and protocol constants
from ``src/common/config.py`` without altering any source files, emits
``slides/data/evidence_data.js`` so ``slides/index.html`` works offline over
``file://`` without CORS issues, and optionally packages a single portable HTML
file for USB/projector backup.
"""
from __future__ import annotations

import argparse
import base64
import importlib.util
import json
import re
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Tuple


def _load_json(path: Path) -> Any:
    if not path.is_file():
        raise FileNotFoundError(f"Required evidence file not found: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def _load_contract_module(config_path: Path) -> Any:
    if not config_path.is_file():
        raise FileNotFoundError(f"Shared contract file not found: {config_path}")
    spec = importlib.util.spec_from_file_location("sfl_shared_config", config_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Unable to load contract module from {config_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def collect_slides_data(repo_root: Path) -> Dict[str, Any]:
    """Collect real measured evidence and shared contract constants into one dict."""
    root = Path(repo_root).resolve()
    cfg = _load_contract_module(root / "src" / "common" / "config.py")

    ablation = _load_json(root / "evidence" / "ablation" / "ablation_results.json")
    trimmed_mean = _load_json(
        root / "evidence" / "ablation" / "tv2_trimmed_mean_baseline.json"
    )
    secagg_d3 = _load_json(root / "evidence" / "d3_secagg" / "corpus_d3_secagg.json")
    dlg_d6 = _load_json(root / "evidence" / "d6_privacy_attacks" / "tv2_dlg_study.json")
    gate_admit = _load_json(
        root / "evidence" / "d7_robustness_poisoning" / "tv3_gate_admit.json"
    )
    gate_reject = _load_json(
        root / "evidence" / "d7_robustness_poisoning" / "tv3_gate_reject.json"
    )
    pqc_bench = _load_json(
        root / "evidence" / "d8_pqc_provenance" / "corpus_d8_pqc_provenance.json"
    )
    tamper_rollback = _load_json(
        root / "evidence" / "d8_pqc_provenance" / "tv2_tamper_rollback_attacks.json"
    )

    if ablation.get("data_source") != "real":
        raise ValueError("ablation_results.json must have data_source == 'real'")
    if dlg_d6.get("data_source") != "real":
        raise ValueError("tv2_dlg_study.json must have data_source == 'real'")
    if tamper_rollback.get("data_source") != "real":
        raise ValueError("tv2_tamper_rollback_attacks.json must have data_source == 'real'")

    baseline_pqc = pqc_bench[0]
    seed_prime_bits = int(cfg.SEED_FIELD_PRIME).bit_length()

    hospitals = []
    for key, info in cfg.HOSPITAL_CLIENTS.items():
        hospitals.append(
            {
                "key": key,
                "id": info["id"],
                "name": info["name"],
                "samples": int(info["samples"]),
                "ratio": float(info["ratio"]),
                "status": info["status"],
            }
        )

    return {
        "meta": {
            "schema": "sfl.slides.bundle.v1",
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "course": "NT219 / NT2205 (UIT, ĐHQG-HCM)",
            "topic": "Topic 23, Đề tài Hẹp 1",
            "sources": [
                "src/common/config.py",
                "evidence/ablation/ablation_results.json",
                "evidence/ablation/tv2_trimmed_mean_baseline.json",
                "evidence/d3_secagg/corpus_d3_secagg.json",
                "evidence/d6_privacy_attacks/tv2_dlg_study.json",
                "evidence/d8_pqc_provenance/corpus_d8_pqc_provenance.json",
                "evidence/d8_pqc_provenance/tv2_tamper_rollback_attacks.json",
            ],
        },
        "contract": {
            "total_model_params": int(cfg.TOTAL_MODEL_PARAMS),
            "param_vector_bytes": int(cfg.PARAM_VECTOR_BYTES),
            "param_vector_kb": round(int(cfg.PARAM_VECTOR_BYTES) / 1024.0, 2),
            "threshold_t": int(cfg.THRESHOLD_T),
            "num_clients_n": int(cfg.NUM_CLIENTS_N),
            "seed_security_bits": int(cfg.SEED_SECURITY_BITS),
            "seed_field_prime_bits": seed_prime_bits,
            "reference_field_prime_bits": int(cfg.PRIME_MERSENNE_31).bit_length(),
            "dirichlet_alpha": float(cfg.DIRICHLET_ALPHA),
            "local_epochs": int(cfg.LOCAL_EPOCHS),
            "batch_size": int(cfg.BATCH_SIZE),
            "learning_rate": float(cfg.LEARNING_RATE),
            "train_samples": int(cfg.TOTAL_SAMPLES_NATIONAL),
            "val_samples": 524,
            "test_samples": 624,
            "clipping_bound": float(cfg.L2_NORM_CLIPPING_BOUND),
            "aggregate_norm_max": float(cfg.SERVER_AGGREGATE_NORM_MAX),
            "backdoor_gamma": float(cfg.CONSTRAIN_AND_SCALE_GAMMA),
            "backdoor_trigger_size": list(cfg.BACKDOOR_TRIGGER_SIZE),
            "max_allowed_asr": float(cfg.MAX_ALLOWED_ASR),
            "max_allowed_acc_drop": float(cfg.MAX_ALLOWED_ACC_DROP),
            "pqc_algorithm": str(cfg.PQC_ALGORITHM_NAME),
            "pqc_security_level": str(cfg.PQC_SECURITY_LEVEL),
            "ml_dsa_pk_bytes": int(cfg.ML_DSA_65_PUBLIC_KEY_BYTES),
            "ml_dsa_sk_bytes": int(cfg.ML_DSA_65_SECRET_KEY_BYTES),
            "ml_dsa_sig_bytes": int(cfg.ML_DSA_65_SIGNATURE_BYTES),
            "hospitals": hospitals,
        },
        "he_reference_baseline": {
            "source_type": "literature_baseline_readme_2_1",
            "source_label": "Mốc đối chiếu tài liệu (README.md mục 2.1)",
            "ckks_payload_kb": 5000.0,
            "ckks_expansion_ratio": "25x đến 30x",
            "ckks_cpu_latency_ms_min": 15000.0,
            "ckks_cpu_latency_ms_max": 20000.0,
            "secagg_payload_kb": round(int(cfg.TOTAL_MODEL_PARAMS) * cfg.SECAGG_MODULUS_BITS / 8 / 1024.0, 2),
            "secagg_overhead_note": "gấp 2 lần float32 (8 byte mỗi tham số, mod 2^64)",
        },
        "secagg_d3": {
            "source_file": "evidence/d3_secagg/corpus_d3_secagg.json",
            "cases": [
                {
                    "case": row["case"],
                    "success": bool(row["success"]),
                    "active_cohort_size": int(row["active_cohort_size"]),
                    "dropped_clients": list(row["dropped_clients"]),
                    "surviving_clients": list(row["surviving_clients"]),
                    "contributing_clients": list(row["contributing_clients"]),
                    "unmask_duration_ms": round(float(row["unmask_duration_ms"]), 3),
                    "decode_error_max_abs": row.get("decode_error_max_abs"),
                    "input_source": row.get("input_source", ""),
                    "share_submission_errors": row.get("share_submission_errors", []),
                }
                for row in secagg_d3
            ],
        },
        "dlg_d6": {
            "source_file": "evidence/d6_privacy_attacks/tv2_dlg_study.json",
            "figure_asset": "assets/tv2_dlg_study_grid.png",
            "figure_width": 1440,
            "figure_height": 1260,
            "figure_rows": list(dlg_d6["figure_rows"]),
            "summary": dlg_d6["summary"],
        },
        "ablation": {
            "source_file": "evidence/ablation/ablation_results.json",
            "schema": ablation["schema"],
            "scenarios": ablation["scenarios"],
        },
        "trimmed_mean": {
            "source_file": "evidence/ablation/tv2_trimmed_mean_baseline.json",
            "aggregator": trimmed_mean["aggregator"],
            "requires_individual_updates": bool(trimmed_mean["requires_individual_updates"]),
            "compatible_with_secagg": bool(trimmed_mean["compatible_with_secagg"]),
            "results": trimmed_mean["results"],
        },
        "gate_d7": {
            "admit_wall_ms": round(float(gate_admit[0]["wall_ms"]), 2),
            "reject_wall_ms": round(float(gate_reject[0]["wall_ms"]), 2),
        },
        "pqc_d8": {
            "source_file": "evidence/d8_pqc_provenance/corpus_d8_pqc_provenance.json",
            "algorithm": str(baseline_pqc["pqc_algorithm"]),
            "keygen_ms": float(baseline_pqc["pqc_keygen_latency_ms"]),
            "sign_ms": float(baseline_pqc["pqc_sign_latency_ms"]),
            "verify_ms": float(baseline_pqc["pqc_verify_latency_ms"]),
            "tamper_rollback": {
                "source_file": "evidence/d8_pqc_provenance/tv2_tamper_rollback_attacks.json",
                "blocked": int(tamper_rollback["blocked"]),
                "total": int(tamper_rollback["total"]),
                "attacks": tamper_rollback["attacks"],
            },
        },
    }


def write_slides_bundle(
    repo_root: Path, slides_dir: Path | None = None
) -> Tuple[Path, Path]:
    """Generate slides/data/evidence_data.js and copy the real DLG PNG asset."""
    root = Path(repo_root).resolve()
    target_dir = Path(slides_dir).resolve() if slides_dir else (root / "slides")
    data_dir = target_dir / "data"
    assets_dir = target_dir / "assets"
    data_dir.mkdir(parents=True, exist_ok=True)
    assets_dir.mkdir(parents=True, exist_ok=True)

    payload = collect_slides_data(root)
    js_path = data_dir / "evidence_data.js"
    js_content = (
        "window.SFL_SLIDES_DATA = "
        + json.dumps(payload, ensure_ascii=False, indent=2)
        + ";\n"
    )
    js_path.write_text(js_content, encoding="utf-8")

    src_img = (
        root
        / "evidence"
        / "d6_privacy_attacks"
        / "dlg_medmnist"
        / "tv2_dlg_study_grid.png"
    )
    if not src_img.is_file():
        raise FileNotFoundError(f"Required DLG image asset not found: {src_img}")
    dst_img = assets_dir / "tv2_dlg_study_grid.png"
    shutil.copy2(src_img, dst_img)

    return js_path, dst_img


def build_portable_html(
    repo_root: Path, output_path: Path | None = None
) -> Path:
    """Package slides/ into one self-contained offline HTML file with Base64 assets."""
    root = Path(repo_root).resolve()
    slides_dir = root / "slides"
    write_slides_bundle(root, slides_dir=slides_dir)

    index_path = slides_dir / "index.html"
    if not index_path.is_file():
        raise FileNotFoundError(f"Slide shell not found: {index_path}")

    html = index_path.read_text(encoding="utf-8")
    css_text = (slides_dir / "styles.css").read_text(encoding="utf-8")
    html = re.sub(
        r'<link\s+rel="stylesheet"\s+href="styles\.css"\s*/?>',
        lambda _: f"<style>\n{css_text}\n</style>",
        html,
        count=1,
    )

    for rel_script in (
        "data/evidence_data.js",
        "js/diagrams.js",
        "js/charts.js",
        "js/deck.js",
    ):
        script_file = slides_dir / rel_script
        script_text = script_file.read_text(encoding="utf-8").replace(
            "</script>", "<\\/script>"
        )
        pattern = rf'<script\s+[^>]*src="{re.escape(rel_script)}"[^>]*></script>'
        html = re.sub(
            pattern,
            lambda _, text=script_text: f"<script>\n{text}\n</script>",
            html,
            count=1,
        )

    img_bytes = (slides_dir / "assets" / "tv2_dlg_study_grid.png").read_bytes()
    b64_uri = "data:image/png;base64," + base64.b64encode(img_bytes).decode("ascii")
    html = html.replace("assets/tv2_dlg_study_grid.png", b64_uri)

    out_path = (
        Path(output_path).resolve()
        if output_path
        else (slides_dir / "dist" / "sfl_defense_deck.html")
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(html, encoding="utf-8")
    return out_path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Sync real evidence/ JSONs into the offline web slide deck."
    )
    parser.add_argument(
        "--portable",
        action="store_true",
        help="Also emit a single self-contained HTML file at slides/dist/sfl_defense_deck.html.",
    )
    args = parser.parse_args(argv)
    repo_root = Path(__file__).resolve().parents[1]

    js_path, img_path = write_slides_bundle(repo_root)
    print(f"Wrote data bundle: {js_path}")
    print(f"Copied DLG asset:  {img_path}")
    if args.portable:
        portable = build_portable_html(repo_root)
        print(f"Built portable HTML: {portable} ({portable.stat().st_size:,} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
