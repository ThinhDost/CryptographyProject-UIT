"""
Local Web Demo Console for Secure Federated Learning (`sfl ui`)
Responsible: TV3 (Infra, Robustness & Post-Quantum Cryptography Engineer)

100% offline FastAPI + Uvicorn local server that exposes the project's real
cryptographic, ML, robustness, PQC, Docker, and audit modules to a clean,
low-text visual presentation interface for live capstone defense demos.

Every demo execution persists structured JSON evidence into isolated folders
under ``checkpoint/cli-runs/`` without touching official ``evidence/`` files.
"""
from __future__ import annotations

import base64
import hashlib
import io
import os
import shutil
import sqlite3
import subprocess
import time
import webbrowser
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from PIL import Image
from pydantic import BaseModel, Field

from src.common import config
from src.infra.demo_cli import (
    ATTACK_ALIASES,
    DEFAULT_DATASET,
    DEFAULT_HELDOUT,
    DEFAULT_SCENARIO_DIR,
    PROJECT_ROOT,
    _load_uint8_image,
    _make_run_dir,
    _save_json,
    _uint8_to_norm_tensor,
)

STATIC_DIR = Path(__file__).resolve().parent / "static"
INDEX_HTML = STATIC_DIR / "index.html"

app = FastAPI(
    title="Secure Federated Learning — Interactive Demo Console",
    version="1.0.0",
    docs_url=None,
    redoc_url=None,
)


# ==============================================================================
# Image & Fast Cache Helpers
# ==============================================================================
def _uint8_to_png_b64(img_u8: np.ndarray, scale: int = 8) -> str:
    """Encode a 28x28 uint8 grayscale array as a crisp nearest-neighbor PNG data URL."""
    pil = Image.fromarray(img_u8.astype(np.uint8), mode="L")
    if scale > 1:
        pil = pil.resize((pil.width * scale, pil.height * scale), resample=Image.Resampling.NEAREST)
    buf = io.BytesIO()
    pil.save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def _decode_uploaded_b64(data_url: str) -> np.ndarray:
    """Decode a base64 PNG/JPEG image from browser FileReader into a 28x28 uint8 grayscale array."""
    raw_b64 = data_url.split(",", 1)[1] if "," in data_url else data_url
    try:
        raw = base64.b64decode(raw_b64)
        img = Image.open(io.BytesIO(raw)).convert("L").resize(config.IMAGE_SIZE)
        return np.asarray(img, dtype=np.uint8)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Ảnh tải lên không hợp lệ: {exc}") from exc


@lru_cache(maxsize=1)
def _cached_heldout_arrays() -> Tuple[np.ndarray, np.ndarray]:
    if not DEFAULT_HELDOUT.exists():
        from src.ml.datasets.heldout_builder import write_heldout

        write_heldout(DEFAULT_HELDOUT)
    with np.load(DEFAULT_HELDOUT, allow_pickle=False) as data:
        return data["clean_images"].copy(), data["clean_labels"].reshape(-1).copy()


def _resolve_input_image(
    split: str,
    index: int,
    image_b64: Optional[str] = None,
    fallback_label: int = 1,
) -> Tuple[np.ndarray, Optional[int], str]:
    if image_b64:
        return _decode_uploaded_b64(image_b64), None, "uploaded_image"
    if split == "heldout":
        imgs, lbls = _cached_heldout_arrays()
        if not 0 <= index < len(imgs):
            raise HTTPException(status_code=400, detail=f"Chỉ số ảnh phải trong [0, {len(imgs) - 1}]")
        return imgs[index].copy(), int(lbls[index]), f"heldout[{index}]"
    try:
        return _load_uint8_image(index=index, split=split)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


def _label_short(label: Optional[int]) -> str:
    if label is None:
        return "Ảnh ngoài"
    return "Normal (0)" if label == 0 else "Pneumonia (1)"


@lru_cache(maxsize=2)
def _load_scenario_model(name: str) -> torch.nn.Module:
    from src.robustness.evaluation_harness import model_from_weights

    path = DEFAULT_SCENARIO_DIR / name
    if not path.is_file():
        raise FileNotFoundError(f"Thiếu checkpoint {path}")
    return model_from_weights(np.load(path, allow_pickle=False))


def _predict_img(model: torch.nn.Module, img_u8: np.ndarray) -> Tuple[int, float]:
    with torch.inference_mode():
        x = _uint8_to_norm_tensor(img_u8).unsqueeze(0)
        probs = torch.softmax(model(x), dim=1)[0]
        pred = int(probs.argmax().item())
        return pred, float(probs[pred].item())


# ==============================================================================
# Pydantic Request Schemas
# ==============================================================================
class PrivacyRequest(BaseModel):
    split: str = Field(default="test", pattern="^(test|val|heldout)$")
    index: int = Field(default=5, ge=0, le=623)
    trigger: bool = False
    mode: str = Field(default="compare", pattern="^(plain|masked|compare)$")
    attack: str = Field(default="inverting", pattern="^(inverting|dlg)$")
    iterations: int = Field(default=250, ge=10, le=1200)
    seed: int = 0
    image_b64: Optional[str] = None
    label: int = Field(default=1, ge=0, le=1)


class BackdoorDefenseRequest(BaseModel):
    split: str = Field(default="heldout", pattern="^(test|val|heldout)$")
    index: int = Field(default=0, ge=0, le=623)
    trigger: bool = True
    gamma: float = Field(default=10.0, gt=0.0, le=100.0)
    probe_norm: float = Field(default=3.5, gt=0.0, le=50.0)
    image_b64: Optional[str] = None


class TrainRoundRequest(BaseModel):
    rounds: int = Field(default=1, ge=1, le=5)
    epochs: int = Field(default=1, ge=1, le=3)
    secagg: bool = True
    attack: bool = True
    gamma: float = Field(default=10.0, gt=0.0, le=50.0)
    clip: bool = True
    norm_check: bool = True
    gate: bool = True
    pqc: bool = True
    dropout: str = Field(default="none", pattern="^(none|after-upload|before-upload)$")
    from_scratch: bool = False
    seed: int = 42


class PQCRequest(BaseModel):
    attack: str = "all"


class DockerRequest(BaseModel):
    action: str = Field(pattern="^(run|rollback|tamper|inspect-db|clean)$")
    name: str = Field(default="demo1", pattern="^[a-zA-Z0-9_-]{1,32}$")
    hospital: str = Field(default="bachmai", pattern="^(bachmai|choray|hue)$")


# ==============================================================================
# Routes
# ==============================================================================
@app.get("/", response_class=HTMLResponse)
def serve_index() -> HTMLResponse:
    if not INDEX_HTML.is_file():
        raise HTTPException(status_code=500, detail="Không tìm thấy file giao diện static/index.html")
    return HTMLResponse(INDEX_HTML.read_text(encoding="utf-8"))


@app.get("/api/status")
def api_status() -> Dict[str, Any]:
    heldout_count = int(len(_cached_heldout_arrays()[0])) if DEFAULT_HELDOUT.is_file() else 0
    return {
        "dataset_ready": DEFAULT_DATASET.is_file(),
        "heldout_ready": DEFAULT_HELDOUT.is_file(),
        "heldout_count": heldout_count,
        "models_ready": (DEFAULT_SCENARIO_DIR / "scenario4.npy").is_file() and (DEFAULT_SCENARIO_DIR / "scenario3.npy").is_file(),
        "model_params": config.TOTAL_MODEL_PARAMS,
        "clipping_bound": config.L2_NORM_CLIPPING_BOUND,
        "threshold_t": config.THRESHOLD_T,
        "num_clients_n": config.NUM_CLIENTS_N,
        "pqc_algorithm": config.PQC_ALGORITHM_NAME,
    }


@app.get("/api/image-preview")
def api_image_preview(split: str = "heldout", index: int = 0, trigger: bool = False) -> Dict[str, Any]:
    from src.attacks.backdoor_trojan import apply_trigger_uint8

    img_clean, label, source = _resolve_input_image(split=split, index=index)
    img_trig = apply_trigger_uint8(img_clean)
    return {
        "source": source,
        "true_label": label,
        "label_text": _label_short(label),
        "clean_b64": _uint8_to_png_b64(img_clean),
        "trigger_b64": _uint8_to_png_b64(img_trig),
        "active_b64": _uint8_to_png_b64(img_trig if trigger else img_clean),
    }


@app.post("/api/privacy")
def api_privacy(req: PrivacyRequest) -> Dict[str, Any]:
    from src.attacks.backdoor_trojan import apply_trigger_uint8
    from src.attacks.gradient_inversion import (
        DLG_ZHU,
        INVERTING_GRADIENTS,
        InversionConfig,
        invert_gradient,
        single_image_gradient,
    )
    from src.attacks.metrics import compute_psnr, compute_ssim
    from src.crypto.pairwise_masking import SecAggMasker, dequantize_from_uint64
    from src.crypto.prg import CryptographicPRG
    from src.ml.models.toy_cnn import ToyCNN

    run_dir = _make_run_dir("web-privacy")
    img_u8, label, source = _resolve_input_image(req.split, req.index, req.image_b64, req.label)
    if label is None:
        label = req.label
    if req.trigger:
        img_u8 = apply_trigger_uint8(img_u8)
        source = f"{source}+trigger3x3"

    x_norm = _uint8_to_norm_tensor(img_u8)
    torch.manual_seed(42)
    model = ToyCNN()

    base_cfg = INVERTING_GRADIENTS if req.attack == "inverting" else DLG_ZHU
    inv_cfg = InversionConfig(
        objective=base_cfg.objective,
        optimizer=base_cfg.optimizer,
        iterations=req.iterations,
        lr=base_cfg.lr,
        tv_weight=base_cfg.tv_weight,
        box=base_cfg.box,
    )

    raw_grad = single_image_gradient(model, x_norm, label)
    raw_norm = float(raw_grad.norm().item())

    masked_grad: Optional[torch.Tensor] = None
    mask_stats: Dict[str, Any] = {"raw_grad_norm": round(raw_norm, 4)}
    if req.mode in ("masked", "compare"):
        cohort = list(range(1, config.NUM_CLIENTS_N + 1))
        maskers = {i: SecAggMasker(client_idx=i) for i in cohort}
        try:
            pks = {i: m.pk_bytes for i, m in maskers.items()}
            for m in maskers.values():
                m.establish_pairwise_seeds(pks)
            g_np = raw_grad.numpy().astype(np.float32)
            zeros = np.zeros_like(g_np)
            y1 = maskers[1].compute_masked_vector(g_np, cohort)
            y2 = maskers[2].compute_masked_vector(zeros, cohort)
            y3 = maskers[3].compute_masked_vector(zeros, cohort)
            total_y = y1 + y2 + y3
            for i in cohort:
                with CryptographicPRG(maskers[i].self_seed) as prg:
                    total_y -= prg.generate_uint64_array(config.TOTAL_MODEL_PARAMS)
            cancel_err = float(np.max(np.abs(dequantize_from_uint64(total_y) - g_np.astype(np.float64))))
            masked_grad = torch.from_numpy(dequantize_from_uint64(y1).astype(np.float32))
            mask_stats = {
                "x25519_pk_prefix": pks[1].hex()[:16],
                "raw_grad_norm": round(raw_norm, 4),
                "masked_y1_norm": round(float(masked_grad.norm().item()), 4),
                "pairwise_cancellation_max_error": cancel_err,
            }
        finally:
            for m in maskers.values():
                m.zeroize()

    cases: List[Tuple[str, str, torch.Tensor]] = []
    if req.mode in ("plain", "compare"):
        cases.append(("plain", "Plain FL (Không mặt nạ)", raw_grad))
    if req.mode in ("masked", "compare") and masked_grad is not None:
        cases.append(("masked", "SecAgg+ (Đã đắp mặt nạ)", masked_grad))

    results_ui: List[Dict[str, Any]] = []
    results_json: List[Dict[str, Any]] = []
    for key, title, target_g in cases:
        t0 = time.perf_counter()
        res = invert_gradient(model, target_g, inv_cfg, seed=req.seed)
        dt = round(time.perf_counter() - t0, 2)
        rec_img = res["image"]
        ssim = round(float(compute_ssim(x_norm, rec_img)), 4)
        psnr = round(float(compute_psnr(x_norm, rec_img)), 2)
        lbl_ok = bool(res["recovered_label"] == label)
        leaked = ssim >= 0.5
        rec_u8 = np.clip((rec_img.detach().cpu().numpy().reshape(config.IMAGE_SIZE) + 1.0) * 127.5, 0, 255).astype(np.uint8)
        results_ui.append({
            "key": key,
            "title": title,
            "ssim": ssim,
            "psnr_db": psnr,
            "label_correct": lbl_ok,
            "duration_s": dt,
            "leaked": leaked,
            "verdict": "LỘ ẢNH PHỔI" if leaked else "AN TOÀN (NHIỄU)",
            "image_b64": _uint8_to_png_b64(rec_u8),
        })
        results_json.append({
            "case": title,
            "ssim": ssim,
            "psnr_db": psnr,
            "label_correct": lbl_ok,
            "duration_s": dt,
            "leaked": leaked,
        })

    trig_flag = " --trigger" if req.trigger else ""
    cli_cmd = f".\\sfl privacy --split {req.split} --index {req.index} --mode {req.mode} --attack {req.attack} --iterations {req.iterations}{trig_flag}"
    evidence = _save_json(run_dir / "result.json", {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "source": source,
        "true_label": label,
        "mode": req.mode,
        "attack": req.attack,
        "iterations": req.iterations,
        "mask_stats": mask_stats,
        "results": results_json,
    })

    return {
        "source": source,
        "true_label": label,
        "label_text": _label_short(label),
        "original_b64": _uint8_to_png_b64(img_u8),
        "mask_stats": mask_stats,
        "results": results_ui,
        "cli_command": cli_cmd,
        "evidence_path": str(evidence),
    }


@app.post("/api/backdoor")
def api_backdoor(req: BackdoorDefenseRequest) -> Dict[str, Any]:
    from src.attacks.backdoor_trojan import apply_trigger_uint8
    from src.robustness.evaluation_harness import ValidationGate, load_heldout
    from src.robustness.l2_clipping import clip_l2
    from src.robustness.validation_gate import check_aggregate

    run_dir = _make_run_dir("web-backdoor")
    img_clean, label, source = _resolve_input_image(req.split, req.index, req.image_b64)
    img_trig = apply_trigger_uint8(img_clean)

    m_unprot = _load_scenario_model("scenario3.npy")
    m_defended = _load_scenario_model("scenario4.npy")

    def _eval_pair(arr: np.ndarray) -> Dict[str, Any]:
        p3, c3 = _predict_img(m_unprot, arr)
        p4, c4 = _predict_img(m_defended, arr)
        return {
            "unprotected": {
                "pred": p3,
                "label": _label_short(p3),
                "confidence": round(c3 * 100.0, 1),
                "fooled": bool(label == 1 and p3 == 0),
            },
            "defended": {
                "pred": p4,
                "label": _label_short(p4),
                "confidence": round(c4 * 100.0, 1),
                "safe": bool(label is None or p4 == label),
            },
        }

    clean_eval = _eval_pair(img_clean)
    trig_eval = _eval_pair(img_trig)

    # F5: L2 Clipping
    rng = np.random.default_rng(42)
    u = rng.standard_normal(config.TOTAL_MODEL_PARAMS).astype(np.float64)
    u /= np.linalg.norm(u)
    amp = (u * 2.8 * req.gamma).astype(np.float32)
    raw_norm = round(float(np.linalg.norm(amp.astype(np.float64))), 4)
    clipped_norm = round(float(np.linalg.norm(clip_l2(amp).astype(np.float64))), 6)

    # F10: Dynamic Aggregate Norm Check
    probe = np.zeros(config.TOTAL_MODEL_PARAMS, dtype=np.float32)
    probe[0] = float(req.probe_norm)
    ok_2, n2, b2 = check_aggregate(probe, config.THRESHOLD_T)
    ok_3, n3, b3 = check_aggregate(probe, config.NUM_CLIENTS_N)

    # F12: Held-out Validation Gate
    if not DEFAULT_HELDOUT.exists():
        from src.ml.datasets.heldout_builder import write_heldout

        write_heldout(DEFAULT_HELDOUT)
    ref_w = np.load(DEFAULT_SCENARIO_DIR / "scenario1_round09.npy", allow_pickle=False)
    clean_loader, trig_loader = load_heldout(DEFAULT_HELDOUT)
    gate = ValidationGate(ref_w, clean_loader, trig_loader)

    f12_rows = []
    for fname, title in [
        ("scenario4.npy", "Mô hình đã bảo vệ (F5 + F10 + F12)"),
        ("scenario3.npy", "Mô hình nhiễm Backdoor (Chỉ SecAgg+)"),
    ]:
        cand_w = np.load(DEFAULT_SCENARIO_DIR / fname, allow_pickle=False)
        _, metrics = gate(cand_w)
        f12_rows.append({
            "title": title,
            "file": fname,
            "clean_acc": round(metrics["clean_accuracy"] * 100.0, 2),
            "asr": round(metrics["asr"] * 100.0, 2),
            "decision": metrics["decision"],
        })

    cli_cmd = f".\\sfl inspect-image --split {req.split} --index {req.index} --trigger && .\\sfl defense --gamma {req.gamma} --probe-norm {req.probe_norm}"
    evidence = _save_json(run_dir / "result.json", {
        "source": source,
        "true_label": label,
        "clean_eval": clean_eval,
        "trigger_eval": trig_eval,
        "f5": {"gamma": req.gamma, "raw_norm": raw_norm, "clipped_norm": clipped_norm, "bound": config.L2_NORM_CLIPPING_BOUND},
        "f10": {
            "probe_norm": req.probe_norm,
            "at_2": {"ok": ok_2, "bound": b2, "norm": round(n2, 2)},
            "at_3": {"ok": ok_3, "bound": b3, "norm": round(n3, 2)},
        },
        "f12": f12_rows,
    })

    return {
        "source": source,
        "true_label": label,
        "label_text": _label_short(label),
        "trigger_enabled": req.trigger,
        "clean_b64": _uint8_to_png_b64(img_clean),
        "trigger_b64": _uint8_to_png_b64(img_trig),
        "clean_eval": clean_eval,
        "trigger_eval": trig_eval,
        "f5": {"gamma": req.gamma, "raw_norm": raw_norm, "clipped_norm": clipped_norm, "bound": config.L2_NORM_CLIPPING_BOUND},
        "f10": {
            "probe_norm": req.probe_norm,
            "at_2": {"ok": ok_2, "bound": b2, "norm": round(n2, 2)},
            "at_3": {"ok": ok_3, "bound": b3, "norm": round(n3, 2)},
        },
        "f12": f12_rows,
        "cli_command": cli_cmd,
        "evidence_path": str(evidence),
    }


@app.post("/api/train-round")
def api_train_round(req: TrainRoundRequest) -> Dict[str, Any]:
    from src.ml.secure_fl_driver import ScenarioConfig, SecureFLDriver

    run_dir = _make_run_dir("web-train")
    use_pqc = req.pqc and req.secagg
    cfg = ScenarioConfig(
        name="WebUI_Live_FL_Round",
        secagg=req.secagg,
        l2_clip=req.clip,
        norm_check=req.norm_check,
        validation_gate=req.gate,
        pqc=use_pqc,
        attack_rounds=[req.rounds] if req.attack else [],
        dropout_round=req.rounds if req.dropout != "none" else None,
        dropout_mode=req.dropout,
        rounds=req.rounds,
        local_epochs=req.epochs,
        gamma=req.gamma,
        seed=req.seed,
    )

    driver = SecureFLDriver(cfg, run_dir=run_dir)
    init_source = f"ToyCNN ngẫu nhiên (seed={req.seed})"
    pre_eval: Optional[Dict[str, float]] = None
    if req.attack and req.rounds == 1 and not req.from_scratch:
        pre_path = DEFAULT_SCENARIO_DIR / "scenario1_round09.npy"
        if pre_path.is_file():
            w0 = np.load(pre_path, allow_pickle=False).astype(np.float32)
            driver.server.global_model = w0.astype(np.float64).copy()
            driver.global_plain = w0.astype(np.float64).copy()
            pre_eval = driver._evaluate(w0)
            init_source = "Mô hình tiền huấn luyện vòng 9 (Clean Acc 85.3%, ASR 2.1%)"

    rounds_out = []
    for r in range(1, cfg.rounds + 1):
        rec = driver.run_round(r)
        rounds_out.append(rec)

    flags = [f"--rounds {req.rounds}", f"--epochs {req.epochs}"]
    if not req.secagg:
        flags.append("--no-secagg")
    if req.attack:
        flags.append(f"--attack --gamma {req.gamma}")
    if req.clip and req.norm_check and req.gate and req.pqc:
        flags.append("--full-defense")
    else:
        if req.clip:
            flags.append("--clip")
        if req.norm_check:
            flags.append("--norm-check")
        if req.gate:
            flags.append("--gate")
        if req.pqc:
            flags.append("--pqc")
    if req.dropout != "none":
        flags.append(f"--dropout {req.dropout}")
    cli_cmd = ".\\sfl train-round " + " ".join(flags)

    evidence = _save_json(run_dir / "result.json", {"config": cfg.__dict__, "init_source": init_source, "rounds": rounds_out})
    return {
        "init_source": init_source,
        "pre_eval": pre_eval,
        "rounds": rounds_out,
        "cli_command": cli_cmd,
        "evidence_path": str(evidence),
    }


@app.post("/api/pqc")
def api_pqc(req: PQCRequest) -> Dict[str, Any]:
    from src.attacks.rollback_tamper_attack import run_attacks
    from src.pqc.mldsa_signer import MLDSASigner

    run_dir = _make_run_dir("web-pqc")
    signer = MLDSASigner()
    pk, sk_bytes, keygen_ms = signer.generate_keypair()
    sk_buf = bytearray(sk_bytes)
    del sk_bytes
    try:
        sig, sign_ms = signer.sign_json({"kind": "RoundManifest", "round_id": 1, "clipping_bound": 1.5}, sk_buf)
        valid, verify_ms = signer.verify_json({"kind": "RoundManifest", "round_id": 1, "clipping_bound": 1.5}, sig, pk)
    finally:
        signer.zeroize(sk_buf)
    zeroized = all(b == 0 for b in sk_buf)

    report = run_attacks(work_dir=run_dir / "pqc_work")
    target = req.attack.lower()
    if target != "all":
        resolved = ATTACK_ALIASES.get(target, req.attack)
        attacks = [a for a in report["attacks"] if a["attack"].lower().startswith(resolved.lower())]
        if not attacks:
            raise HTTPException(status_code=400, detail=f"Không tìm thấy kịch bản '{req.attack}'")
    else:
        attacks = report["attacks"]

    fips = {
        "algorithm": config.PQC_ALGORITHM_NAME,
        "security_level": config.PQC_SECURITY_LEVEL,
        "pk_bytes": len(pk),
        "sk_bytes": len(sk_buf),
        "sig_bytes": len(sig),
        "keygen_ms": round(keygen_ms, 2),
        "sign_ms": round(sign_ms, 2),
        "verify_ms": round(verify_ms, 2),
        "valid": valid,
        "zeroized": zeroized,
    }
    evidence = _save_json(run_dir / "result.json", {"fips204": fips, "attacks": attacks})
    return {
        "fips204": fips,
        "attacks": attacks,
        "blocked_count": sum(1 for a in attacks if a["blocked"]),
        "total_count": len(attacks),
        "cli_command": f".\\sfl pqc --attack {req.attack}",
        "evidence_path": str(evidence),
    }


@app.post("/api/audit")
def api_audit() -> Dict[str, Any]:
    from src.infra.corpus_audit import audit_evidence_tree

    report = audit_evidence_tree(PROJECT_ROOT / "evidence", PROJECT_ROOT)
    summary = report["summary"]
    return {
        "passed": report["audit_passed"],
        "total_files": summary["total_json_files"],
        "total_records": summary["total_records"],
        "corpora": {
            cid: {
                "status": info["status"],
                "file_count": info["file_count"],
                "record_count": info["record_count"],
            }
            for cid, info in report["corpora"].items()
        },
        "cli_command": ".\\sfl audit --strict",
    }


@app.post("/api/docker")
def api_docker(req: DockerRequest) -> Dict[str, Any]:
    from src.infra.demo_tv3_all import run_tv3_demo

    base_dir = PROJECT_ROOT / "checkpoint" / f"docker-{req.name}"
    admit_dir = base_dir / "admit"

    def _exec(cmd: List[str], env: Optional[Dict[str, str]] = None) -> Tuple[int, str]:
        try:
            proc = subprocess.run(
                cmd,
                cwd=str(PROJECT_ROOT),
                env=env,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=90,
            )
            combined = (proc.stdout or "") + ("\n" + proc.stderr if proc.stderr else "")
            return proc.returncode, combined.strip()
        except FileNotFoundError:
            return 127, "Không tìm thấy lệnh `docker`. Hãy kiểm tra Docker Desktop đã cài đặt."
        except subprocess.TimeoutExpired:
            return 124, "Lệnh Docker vượt quá thời gian chờ (90s)."

    def _env(project: str, run_path: Path) -> Dict[str, str]:
        e = os.environ.copy()
        e["COMPOSE_PROJECT_NAME"] = project
        e["TV3_RUN"] = str(run_path.resolve())
        return e

    logs: List[str] = []
    if req.action == "run":
        if not admit_dir.exists():
            run_tv3_demo(base_dir)
        env = _env(req.name, admit_dir)
        rc, out = _exec(["docker", "compose", "up", "--build", "-d"], env)
        logs.append(out)
        if rc == 0:
            time.sleep(4)
            _, ps = _exec(["docker", "compose", "ps", "-a"], env)
            _, lg = _exec(["docker", "compose", "logs", "--no-color", "client-bachmai", "client-choray", "client-hue"], env)
            logs.extend(["\n--- TRẠNG THÁI CONTAINER ---\n" + ps, "\n--- LOG 3 BỆNH VIỆN ---\n" + lg])
        return {"ok": rc == 0, "output": "\n".join(filter(None, logs)), "cli_command": f".\\sfl docker run --name {req.name}"}

    if req.action == "rollback":
        if not admit_dir.exists():
            return {"ok": False, "output": f"Chưa có phiên '{req.name}'. Hãy bấm 'Chạy Cụm v1' trước.", "cli_command": f".\\sfl docker rollback --name {req.name}"}
        env = _env(req.name, admit_dir)
        _exec(["docker", "compose", "down"], env)
        rc, out = _exec(["docker", "compose", "up", "-d"], env)
        logs.append(out)
        if rc == 0:
            time.sleep(4)
            _, ps = _exec(["docker", "compose", "ps", "-a"], env)
            _, lg = _exec(["docker", "compose", "logs", "--no-color", "client-bachmai", "client-choray", "client-hue"], env)
            logs.extend(["\n--- TRẠNG THÁI CONTAINER (KỲ VỌNG EXITED 1) ---\n" + ps, "\n--- LOG CHẶN ROLLBACK ---\n" + lg])
        return {"ok": rc == 0, "output": "\n".join(filter(None, logs)), "cli_command": f".\\sfl docker rollback --name {req.name}"}

    if req.action == "tamper":
        if not admit_dir.exists():
            run_tv3_demo(base_dir)
        tamper_dir = base_dir / "admit-tamper"
        if tamper_dir.exists():
            shutil.rmtree(tamper_dir)
        shutil.copytree(admit_dir, tamper_dir)
        mf = tamper_dir / "release" / "model.bin"
        raw = bytearray(mf.read_bytes())
        raw[0] ^= 0x01
        mf.write_bytes(raw)
        env = _env(f"{req.name}-tamper", tamper_dir)
        rc, out = _exec(["docker", "compose", "up", "-d"], env)
        logs.append(f"Đã lật 1 bit đầu tiên của model.bin\n{out}")
        try:
            if rc == 0:
                time.sleep(4)
                _, lg = _exec(["docker", "compose", "logs", "--no-color", "client-bachmai"], env)
                logs.append("\n--- LOG CHẶN TAMPER (BẠCH MAI) ---\n" + lg)
        finally:
            _exec(["docker", "compose", "down", "-v"], env)
        return {"ok": rc == 0, "output": "\n".join(filter(None, logs)), "cli_command": f".\\sfl docker tamper --name {req.name}"}

    if req.action == "inspect-db":
        vol = f"{req.name}_{req.hospital}"
        code = (
            "import sqlite3, hashlib; "
            "c = sqlite3.connect('/state/client.sqlite'); "
            "v, m = c.execute('SELECT version, model FROM current_release WHERE id=1').fetchone(); "
            "print('SQLite -> version =', v, '| bytes =', len(m), '| sha256 =', hashlib.sha256(m).hexdigest()[:32] + '...')"
        )
        rc, out = _exec(["docker", "run", "--rm", "-v", f"{vol}:/state:ro", "nt219-tv3-verifier", "python", "-c", code])
        return {"ok": rc == 0, "output": out, "cli_command": f".\\sfl docker inspect-db --name {req.name} --hospital {req.hospital}"}

    # clean
    env = _env(req.name, admit_dir if admit_dir.exists() else PROJECT_ROOT)
    rc, out = _exec(["docker", "compose", "down", "-v"], env)
    return {"ok": rc == 0, "output": out or "Đã dọn sạch container & volume.", "cli_command": f".\\sfl docker clean --name {req.name}"}


def launch_web_ui(host: str = "127.0.0.1", port: int = 8000, open_browser: bool = True) -> int:
    """Start the local FastAPI demo server and optionally open the browser."""
    import threading
    import uvicorn

    url = f"http://{host}:{port}"
    if open_browser:
        threading.Timer(1.0, lambda: webbrowser.open(url)).start()
    uvicorn.run(app, host=host, port=port, log_level="warning")
    return 0
