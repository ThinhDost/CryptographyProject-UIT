"""
Secure Federated Learning Interactive Demo CLI (`sfl`)
Responsible: TV3 (Infra, Robustness & Post-Quantum Cryptography Engineer)

Unified command-line tool that directly invokes the project's real modules
across TV1 (SecAgg+), TV2 (MedMNIST / ToyCNN / Attacks / SecureFLDriver),
and TV3 (L2 Clipping / Validation Gate / ML-DSA-65 / Docker / Corpus Audit).

Every live command persists structured JSON evidence (and PNG figures where
applicable) into an isolated directory under ``checkpoint/cli-runs/`` without
modifying official ``evidence/`` records.

Usage from repository root:
    .\\sfl --help
    .\\sfl privacy --index 5 --compare --attack inverting --iterations 400
    .\\sfl train-round --attack --gamma 10 --full-defense --epochs 1
    .\\sfl docker run --name demo1
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sqlite3
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

from src.common import config

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CLI_RUNS_ROOT = PROJECT_ROOT / "checkpoint" / "cli-runs"
DEFAULT_HELDOUT = PROJECT_ROOT / "data" / "heldout.npz"
DEFAULT_SCENARIO_DIR = PROJECT_ROOT / "models" / "scenarios"


# ==============================================================================
# Shared formatting & artifact helpers
# ==============================================================================
def _make_run_dir(prefix: str, explicit: Optional[Path] = None) -> Path:
    if explicit is not None:
        out = explicit.resolve()
        out.mkdir(parents=True, exist_ok=True)
        return out
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S-%f")[:19]
    out = CLI_RUNS_ROOT / f"{prefix}-{stamp}"
    out.mkdir(parents=True, exist_ok=True)
    return out


def _save_json(path: Path, payload: Dict[str, Any]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return path


def _banner(title: str) -> None:
    print("\n" + "=" * 78)
    print(f"  {title}")
    print("=" * 78)


def _print_table(headers: Sequence[str], rows: Sequence[Sequence[Any]]) -> None:
    str_rows = [[str(cell) for cell in row] for row in rows]
    widths = [
        max(len(str(h)), *(len(r[i]) for r in str_rows)) if str_rows else len(str(h))
        for i, h in enumerate(headers)
    ]
    fmt = "  ".join(f"{{:<{w}}}" for w in widths)
    print(fmt.format(*headers))
    print(fmt.format(*("-" * w for w in widths)))
    for row in str_rows:
        print(fmt.format(*row))


def _load_uint8_image(
    index: int = 0,
    split: str = "test",
    image_file: Optional[Path] = None,
) -> Tuple[np.ndarray, Optional[int], str]:
    """Load a 28x28 uint8 grayscale X-ray from an external file, heldout.npz, or MedMNIST."""
    if image_file is not None:
        from PIL import Image

        img = Image.open(image_file).convert("L").resize(config.IMAGE_SIZE)
        arr = np.asarray(img, dtype=np.uint8)
        return arr, None, f"file:{image_file.name}"

    if split == "heldout":
        if not DEFAULT_HELDOUT.exists():
            from src.ml.datasets.heldout_builder import write_heldout

            write_heldout()
        with np.load(DEFAULT_HELDOUT, allow_pickle=False) as data:
            imgs = data["clean_images"]
            lbls = data["clean_labels"].reshape(-1)
            if not 0 <= index < len(imgs):
                raise ValueError(f"index phải trong khoảng [0, {len(imgs) - 1}], nhận {index}")
            return imgs[index].copy(), int(lbls[index]), f"heldout[{index}]"

    from src.ml.datasets.medmnist_loader import MedMNISTDatasetManager

    manager = MedMNISTDatasetManager()
    manager.download_and_load()
    ds = manager.test_dataset if split == "test" else manager.val_dataset
    if not 0 <= index < len(ds):
        raise ValueError(f"index phải trong khoảng [0, {len(ds) - 1}], nhận {index}")
    arr = np.asarray(ds.imgs[index], dtype=np.uint8).reshape(config.IMAGE_SIZE)
    lbl = int(np.asarray(ds.labels[index]).reshape(-1)[0])
    return arr, lbl, f"pneumoniamnist:{split}[{index}]"


def _uint8_to_norm_tensor(img_u8: np.ndarray) -> torch.Tensor:
    return torch.from_numpy(img_u8).unsqueeze(0).float() / 127.5 - 1.0


def _label_name(label: Optional[int]) -> str:
    if label is None:
        return "Không rõ (ảnh ngoài)"
    return "0 (Normal / Bình thường)" if label == 0 else "1 (Pneumonia / Viêm phổi)"


# ==============================================================================
# 1. inspect-image — Xem ảnh X-quang, gắn trigger 3x3 & so sánh Màn 3 vs Màn 4
# ==============================================================================
def cmd_inspect_image(args: argparse.Namespace) -> int:
    from src.attacks.backdoor_trojan import apply_trigger_uint8
    from src.robustness.evaluation_harness import model_from_weights

    run_dir = _make_run_dir("inspect-image", args.out_dir)
    img_clean, label, source = _load_uint8_image(args.index, args.split, args.image_file)
    img_trig = apply_trigger_uint8(img_clean)

    m3_path = Path(args.model_attacked)
    m4_path = Path(args.model_defended)
    if not m3_path.is_file() or not m4_path.is_file():
        raise FileNotFoundError(f"Không tìm thấy checkpoint: {m3_path} hoặc {m4_path}")

    m3 = model_from_weights(np.load(m3_path, allow_pickle=False))
    m4 = model_from_weights(np.load(m4_path, allow_pickle=False))

    def _predict(model: torch.nn.Module, img_u8: np.ndarray) -> Tuple[int, float]:
        with torch.inference_mode():
            x = _uint8_to_norm_tensor(img_u8).unsqueeze(0)
            probs = torch.softmax(model(x), dim=1)[0]
            pred = int(probs.argmax().item())
            return pred, float(probs[pred].item())

    variants: List[Tuple[str, np.ndarray]] = [("Ảnh sạch (không trigger)", img_clean)]
    if args.trigger:
        variants.append(("Ảnh gắn trigger 3×3 góc phải", img_trig))

    _banner(f"SOI ẢNH X-QUANG & ĐỐI CHIẾU CHẨN ĐOÁN MÀN 3 VS MÀN 4  ({source})")
    print(f"Nhãn gốc: {_label_name(label)} | Kích thước: {img_clean.shape} uint8")
    print("Luồng liên quan: F4 (ToyCNN 44.400 params) + Backdoor 3×3 vs F5/F10/F12 (TV3)\n")

    rows = []
    results: Dict[str, Any] = {"source": source, "true_label": label, "trigger_enabled": args.trigger, "predictions": []}
    for name, arr in variants:
        p3, c3 = _predict(m3, arr)
        p4, c4 = _predict(m4, arr)
        rows.append([
            name,
            f"{_label_name(p3)} ({c3 * 100:.1f}%)",
            f"{_label_name(p4)} ({c4 * 100:.1f}%)",
        ])
        results["predictions"].append({
            "input": name,
            "scenario3_no_defense": {"pred": p3, "confidence": round(c3, 4)},
            "scenario4_tv3_defense": {"pred": p4, "confidence": round(c4, 4)},
        })
    _print_table(["Đầu vào", "Màn 3 (Tắt phòng vệ TV3)", "Màn 4 (Bật F5+F10+F12)"], rows)

    png_path: Optional[Path] = None
    if not args.no_save_png:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        cols = 2 if args.trigger else 1
        fig, axes = plt.subplots(1, cols, figsize=(4.5 * cols, 4.2), dpi=160)
        if cols == 1:
            axes = [axes]
        for ax, (name, arr), pred_info in zip(axes, variants, results["predictions"]):
            ax.imshow(arr, cmap="gray", vmin=0, vmax=255)
            p3 = pred_info["scenario3_no_defense"]
            p4 = pred_info["scenario4_tv3_defense"]
            ax.set_title(
                f"{name}\nMàn 3: lớp {p3['pred']} ({p3['confidence']*100:.1f}%) | "
                f"Màn 4: lớp {p4['pred']} ({p4['confidence']*100:.1f}%)",
                fontsize=9,
            )
            ax.set_xticks([])
            ax.set_yticks([])
        fig.suptitle(f"Demo soi ảnh: {source} (Nhãn gốc: {label})", fontsize=10.5, fontweight="bold")
        plt.tight_layout()
        png_path = run_dir / "inspect_image.png"
        plt.savefig(png_path, dpi=160)
        plt.close(fig)
        results["figure_png"] = str(png_path)

    json_path = _save_json(run_dir / "result.json", results)
    print(f"\nMinh chứng JSON : {json_path}")
    if png_path:
        print(f"Ảnh trực quan   : {png_path}")
    return 0


# ==============================================================================
# 2. privacy — Đắp mặt nạ SecAgg+ & Tấn công đảo ngược ảnh (Màn 1 & Màn 2)
# ==============================================================================
def cmd_privacy(args: argparse.Namespace) -> int:
    from src.attacks.backdoor_trojan import apply_trigger_uint8
    from src.attacks.gradient_inversion import (
        DLG_ZHU,
        INVERTING_GRADIENTS,
        InversionConfig,
        invert_gradient,
        single_image_gradient,
    )
    from src.attacks.metrics import compute_psnr, compute_ssim
    from src.crypto.pairwise_masking import SecAggMasker
    from src.ml.models.toy_cnn import ToyCNN
    from src.robustness.evaluation_harness import model_from_weights

    run_dir = _make_run_dir("privacy", args.out_dir)
    img_u8, label, source = _load_uint8_image(args.index, args.split, args.image_file)
    if label is None:
        label = int(args.label)
    if args.trigger:
        img_u8 = apply_trigger_uint8(img_u8)
        source = f"{source}+trigger3x3"
    x_norm = _uint8_to_norm_tensor(img_u8)

    if args.model == "trained":
        model = model_from_weights(np.load(DEFAULT_SCENARIO_DIR / "scenario1.npy", allow_pickle=False))
    else:
        torch.manual_seed(42)
        model = ToyCNN()

    base_cfg = INVERTING_GRADIENTS if args.attack == "inverting" else DLG_ZHU
    inv_cfg = InversionConfig(
        objective=base_cfg.objective,
        optimizer=base_cfg.optimizer,
        iterations=args.iterations if args.iterations is not None else base_cfg.iterations,
        lr=base_cfg.lr,
        tv_weight=base_cfg.tv_weight,
        box=base_cfg.box,
    )

    _banner(f"DEMO ĐẮP MẶT NẠ SECAGG+ & ĐẢO NGƯỢC GRADIENT ({args.mode.upper()})")
    print(f"Ảnh đầu vào : {source} | Nhãn: {_label_name(label)} | Mô hình: {args.model}")
    print(f"Thuật toán  : {args.attack} ({inv_cfg.objective}/{inv_cfg.optimizer}, {inv_cfg.iterations} bước)")
    print("Luồng chạy  : F4 (gradient thô 44.400 params) → F0/F6 (X25519 + AES-256-CTR PRG) → F7\n")

    # Flow F4: raw single-image gradient
    raw_grad = single_image_gradient(model, x_norm, label)
    raw_norm = float(raw_grad.norm().item())
    print(f"[F4] Gradient thô từ BV Bạch Mai: shape={tuple(raw_grad.shape)}, ||g||_2 = {raw_norm:.4f}")

    # Flow F0 / F6: build 3 SecAggMasker hospitals and mask client 1's gradient
    masked_grad: Optional[torch.Tensor] = None
    mask_stats: Dict[str, Any] = {}
    if args.mode in ("masked", "compare"):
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
            # Prove pairwise mask cancellation when summing all 3 hospitals (minus self masks)
            from src.crypto.prg import CryptographicPRG

            total_y = y1 + y2 + y3
            for i in cohort:
                with CryptographicPRG(maskers[i].self_seed) as prg:
                    total_y -= prg.generate_float_array(config.TOTAL_MODEL_PARAMS).astype(np.float64)
            cancel_err = float(np.max(np.abs(total_y - g_np.astype(np.float64))))
            masked_grad = torch.from_numpy(y1.astype(np.float32))
            masked_norm = float(masked_grad.norm().item())
            mask_stats = {
                "client1_x25519_pk_prefix": pks[1].hex()[:16],
                "raw_grad_norm": round(raw_norm, 4),
                "masked_y1_norm": round(masked_norm, 4),
                "pairwise_cancellation_max_error": cancel_err,
            }
            print(
                f"[F0/F6] Bắt tay X25519 (pk1={pks[1].hex()[:12]}...) & phủ mặt nạ AES-256-CTR:"
                f"\n        ||g||_2 = {raw_norm:.4f}  --->  ||y_1||_2 = {masked_norm:.4f}"
                f"\n        Kiểm chứng triệt tiêu mặt nạ cặp (3 bệnh viện): sai số tối đa = {cancel_err:.2e}"
            )
        finally:
            for m in maskers.values():
                m.zeroize()

    runs: List[Tuple[str, torch.Tensor]] = []
    if args.mode in ("plain", "compare"):
        runs.append(("Plain FL (Không mặt nạ)", raw_grad))
    if args.mode in ("masked", "compare") and masked_grad is not None:
        runs.append(("SecAgg+ (Đã đắp mặt nạ y_1)", masked_grad))

    summary_rows = []
    reconstructions: List[Tuple[str, np.ndarray, float, float, bool]] = []
    report: Dict[str, Any] = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "source": source,
        "true_label": label,
        "attack": args.attack,
        "iterations": inv_cfg.iterations,
        "mask_stats": mask_stats,
        "results": [],
    }

    for title, target_g in runs:
        t0 = time.perf_counter()
        res = invert_gradient(model, target_g, inv_cfg, seed=args.seed)
        dt = round(time.perf_counter() - t0, 2)
        rec_img = res["image"]
        ssim = round(float(compute_ssim(x_norm, rec_img)), 4)
        psnr = round(float(compute_psnr(x_norm, rec_img)), 2)
        lbl_ok = bool(res["recovered_label"] == label)
        verdict = "LỘ ẢNH PHỔI!" if ssim >= 0.5 else "AN TOÀN (NHIỄU TUYẾT)"
        summary_rows.append([title, f"{ssim:.4f}", f"{psnr:.2f} dB", "Đúng" if lbl_ok else "Sai", f"{dt}s", verdict])
        rec_u8 = np.clip((rec_img.detach().cpu().numpy().reshape(config.IMAGE_SIZE) + 1.0) * 127.5, 0, 255).astype(np.uint8)
        reconstructions.append((title, rec_u8, ssim, psnr, lbl_ok))
        report["results"].append({
            "case": title,
            "ssim": ssim,
            "psnr_db": psnr,
            "recovered_label": int(res["recovered_label"]),
            "label_correct": lbl_ok,
            "duration_s": dt,
        })

    print()
    _print_table(["Trường hợp", "SSIM", "PSNR", "Khóa nhãn", "Thời gian", "Kết luận"], summary_rows)

    png_path: Optional[Path] = None
    if not args.no_save_png:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        cols = 1 + len(reconstructions)
        fig, axes = plt.subplots(1, cols, figsize=(4.0 * cols, 4.1), dpi=170)
        axes[0].imshow(img_u8, cmap="gray", vmin=0, vmax=255)
        axes[0].set_title(f"Ảnh X-quang gốc\n({source})", fontsize=9.5, fontweight="bold")
        axes[0].set_xticks([])
        axes[0].set_yticks([])

        for ax, (title, rec_u8, ssim, psnr, _) in zip(axes[1:], reconstructions):
            ax.imshow(rec_u8, cmap="gray", vmin=0, vmax=255)
            color = "#b91c1c" if ssim >= 0.5 else "#15803d"
            ax.set_title(f"{title}\nSSIM={ssim:.4f} | PSNR={psnr:.1f} dB", fontsize=9, color=color, fontweight="bold")
            for sp in ax.spines.values():
                sp.set_edgecolor(color)
                sp.set_linewidth(2.2)
            ax.set_xticks([])
            ax.set_yticks([])

        fig.suptitle("DEMO ĐẮP MẶT NẠ SECAGG+ VS ĐẢO NGƯỢC GRADIENT (LIVE)", fontsize=11, fontweight="bold")
        plt.tight_layout()
        png_path = run_dir / "privacy_comparison.png"
        plt.savefig(png_path, dpi=170)
        plt.close(fig)
        report["figure_png"] = str(png_path)

    json_path = _save_json(run_dir / "result.json", report)
    print(f"\nMinh chứng JSON : {json_path}")
    if png_path:
        print(f"Ảnh so sánh PNG : {png_path}")
    return 0


# ==============================================================================
# 3. secagg — Giao thức SecAgg+ 2 pha & Cứu Dropout (F6 -> F10)
# ==============================================================================
def cmd_secagg(args: argparse.Namespace) -> int:
    from src.crypto.pairwise_masking import SecAggMasker
    from src.federation.server import SecAggServer
    from src.robustness.l2_clipping import clip_l2

    run_dir = _make_run_dir("secagg", args.out_dir)
    rng = np.random.default_rng(args.seed)
    cohort = list(range(1, config.NUM_CLIENTS_N + 1))
    names = {1: "Bạch Mai", 2: "Chợ Rẫy", 3: "TW Huế"}
    weights = np.zeros(config.TOTAL_MODEL_PARAMS, dtype=np.float32)

    server = SecAggServer(weights)
    maskers = {i: SecAggMasker(client_idx=i) for i in cohort}
    _banner(f"DEMO GIAO THỨC SECAGG+ 2 PHA & DROPOUT (dropout={args.dropout}, gamma={args.attack_gamma})")
    print("Luồng chạy: F0 (X25519) → F5 (L2 Clip) → F6–F7 (chỉ gửi y_i) → F8–F9 (Shamir Unmask) → F10 (Cận động)\n")

    try:
        server.start_round(round_id=1)
        pks = {i: m.pk_bytes for i, m in maskers.items()}
        for m in maskers.values():
            m.establish_pairwise_seeds(pks)

        # ShareKeys peer-to-peer: hospital j holds share x=j of each owner's b_i and s_ik
        held_self = {j: {} for j in cohort}
        held_pair = {j: {} for j in cohort}
        for owner, m in maskers.items():
            for sh in m.generate_self_seed_shares():
                held_self[sh.x][owner] = sh
            for k in cohort:
                if k != owner:
                    for sh in m.generate_pairwise_seed_shares(k):
                        held_pair[sh.x][(owner, k)] = sh

        # F4 / F5 / F6 / F7
        raw_deltas: Dict[int, np.ndarray] = {}
        uploaded: List[int] = []
        rows = []
        for i in cohort:
            if args.dropout == "before-upload" and i == 3:
                rows.append([f"{i} ({names[i]})", "-", "-", "RỚT TRƯỚC F7 (không gửi y_3)"])
                continue
            v = rng.standard_normal(config.TOTAL_MODEL_PARAMS).astype(np.float64)
            v = (v / np.linalg.norm(v)) * (0.6 if i != 3 else 0.8 * args.attack_gamma)
            delta = v.astype(np.float32)
            raw_norm = float(np.linalg.norm(delta.astype(np.float64)))
            if args.clip and (i != 3 or args.attacker_clip):
                delta = clip_l2(delta)
            sent_norm = float(np.linalg.norm(delta.astype(np.float64)))
            raw_deltas[i] = delta
            y_i = maskers[i].compute_masked_vector(delta, cohort)
            server.receive_masked_update(i, y_i, sent_norm, cohort)
            uploaded.append(i)
            rows.append([f"{i} ({names[i]})", f"{raw_norm:.4f}", f"{sent_norm:.4f}", "Đã gửi y_i (F7 — KHÔNG gửi share)"])

        _print_table(["Bệnh viện", "||Δ|| gốc", "||Δ|| gửi", "Trạng thái F7"], rows)

        # F9: Unmasking phase
        live_submitters = [i for i in uploaded if not (args.dropout == "after-upload" and i == 3)]
        dropped_after = [i for i in uploaded if i not in live_submitters]
        dropped_before = [i for i in cohort if i not in uploaded]
        for d in dropped_before + dropped_after:
            server.report_client_dropout(d)

        allowed = server.begin_unmasking()
        print(f"\n[F9] Mở pha Unmasking | Nút sống được phép nộp share: {allowed} | Rớt: {dropped_before + dropped_after}")
        for sub in live_submitters:
            self_map = {owner: held_self[sub][owner] for owner in uploaded}
            pair_map = {}
            for d in dropped_before:
                for owner in uploaded:
                    if owner != d:
                        pair_map[(owner, d)] = held_pair[sub][(owner, d)]
            try:
                server.submit_unmasking_shares(sub, self_map, pair_map)
            except ValueError as err:
                print(f"     [BẢO VỆ AN NINH F9] Server từ chối nộp share kép từ nút {sub}: {err}")

        t0 = time.perf_counter()
        res = server.perform_secure_aggregation()
        unmask_ms = (time.perf_counter() - t0) * 1000.0

        ref_sum = sum(raw_deltas[i].astype(np.float64) for i in uploaded)
        decode_err: Optional[float] = None
        if res.success and res.global_model_update is not None:
            recovered_sum = res.global_model_update.astype(np.float64) * len(res.contributing_clients)
            decode_err = float(np.max(np.abs(recovered_sum - ref_sum)))

        print("\n[F8/F9/F10] KẾT QUẢ TỔNG HỢP AN TOÀN:")
        print(f"  Thành công       : {res.success}")
        print(f"  Nút góp tổng |U| : {res.contributing_clients} (cận F10 = {res.norm_bound:.2f})")
        print(f"  Chuẩn tổng ||Y|| : {res.aggregate_norm:.4f} | F10 đạt: {res.norm_check_passed}")
        print(f"  Thời gian unmask : {unmask_ms:.2f} ms")
        if decode_err is not None:
            print(f"  Sai số giải mã   : {decode_err:.2e} (so với tổng thực không mặt nạ)")
        if res.error_message:
            print(f"  Lý do dừng/chặn  : {res.error_message}")

        payload = {
            "dropout": args.dropout,
            "attack_gamma": args.attack_gamma,
            "success": res.success,
            "contributing_clients": res.contributing_clients,
            "dropped_clients": res.dropped_clients,
            "aggregate_norm": res.aggregate_norm,
            "norm_bound": res.norm_bound,
            "norm_check_passed": res.norm_check_passed,
            "decode_error_max_abs": decode_err,
            "unmask_ms": round(unmask_ms, 3),
            "error_message": res.error_message,
        }
        json_path = _save_json(run_dir / "result.json", payload)
        print(f"\nMinh chứng JSON : {json_path}")
    finally:
        for m in maskers.values():
            m.zeroize()
        server.zeroize_round_secrets()
    return 0


# ==============================================================================
# 4. defense — Phòng vệ Đa tầng TV3 (F5 + F10 + F12 trên heldout.npz thật)
# ==============================================================================
def cmd_defense(args: argparse.Namespace) -> int:
    from src.infra.tv3_evaluation import evaluate_run
    from src.pqc.provision import create_identity
    from src.robustness.evaluation_harness import ValidationGate, load_heldout
    from src.robustness.l2_clipping import clip_l2
    from src.robustness.validation_gate import check_aggregate

    run_dir = _make_run_dir("defense", args.out_dir)
    _banner("DEMO PHÒNG VỆ ĐA TẦNG TV3: F5 (L2 CLIP) → F10 (CẬN ĐỘNG) → F12 (VALIDATION GATE)")

    # F5: L2 Clipping
    rng = np.random.default_rng(42)
    u = rng.standard_normal(config.TOTAL_MODEL_PARAMS).astype(np.float64)
    u /= np.linalg.norm(u)
    amp = (u * 2.8 * args.gamma).astype(np.float32)
    raw_n = float(np.linalg.norm(amp.astype(np.float64)))
    clipped = clip_l2(amp)
    clip_n = float(np.linalg.norm(clipped.astype(np.float64)))
    print(f"[F5] Cắt chuẩn L2 (C = {config.L2_NORM_CLIPPING_BOUND:.2f}):")
    print(f"     Vector khuếch đại (gamma={args.gamma}): ||Δ|| = {raw_n:.4f}  --->  {clip_n:.6f} (ĐẠT: {clip_n <= config.L2_NORM_CLIPPING_BOUND})")

    # F10: Dynamic Aggregate Norm Check
    probe = np.zeros(config.TOTAL_MODEL_PARAMS, dtype=np.float32)
    probe[0] = float(args.probe_norm)
    ok_2, n2, b2 = check_aggregate(probe, config.THRESHOLD_T)
    ok_3, n3, b3 = check_aggregate(probe, config.NUM_CLIENTS_N)
    print(f"\n[F10] Kiểm tra chuẩn tổng động trên ||Y||_2 = {args.probe_norm:.2f}:")
    _print_table(
        ["Số bệnh viện thực góp |U|", "Cận động |U|·C", "Chuẩn ||Y||_2", "Kết quả F10"],
        [
            ["2 (TW Huế rớt mạng)", f"{b2:.2f}", f"{n2:.2f}", "CHẤP NHẬN" if ok_2 else "TỪ CHỐI (CHẶN!)"],
            ["3 (Đủ 3 bệnh viện)", f"{b3:.2f}", f"{n3:.2f}", "CHẤP NHẬN" if ok_3 else "TỪ CHỐI (CHẶN!)"],
        ],
    )

    # F12: Held-out Validation Gate on real heldout.npz + SQLite protection proof
    heldout_path = Path(args.heldout)
    if not heldout_path.exists():
        from src.ml.datasets.heldout_builder import write_heldout

        write_heldout(heldout_path)
    ref_path = Path(args.reference)
    ref_weights = np.load(ref_path, allow_pickle=False)
    candidates = [Path(p) for p in args.candidates] if args.candidates else [
        DEFAULT_SCENARIO_DIR / "scenario4.npy",
        DEFAULT_SCENARIO_DIR / "scenario3.npy",
    ]

    clean_loader, trig_loader = load_heldout(heldout_path)
    gate = ValidationGate(ref_weights, clean_loader, trig_loader)
    registry = run_dir / "server_registry.sqlite"
    key_dir = run_dir / "keys_demo"
    create_identity(key_dir)

    print(f"\n[F12] Cổng Kiểm định Độc lập trên {heldout_path.name} (tham chiếu: {ref_path.name}):")
    f12_rows = []
    f12_records = []
    version = config.INITIAL_SYSTEM_VERSION
    # Seed initial accepted reference into SQLite first so we can prove REJECT keeps it untouched
    evaluate_run(
        ref_weights, ref_weights, heldout_path, run_dir / "seed_ref",
        "real_heldout_ref", round_id=9, version=version, cohort=[1, 2, 3],
        registry=registry, key_dir=key_dir,
    )
    for idx, cand_path in enumerate(candidates, start=1):
        cand_w = np.load(cand_path, allow_pickle=False)
        passed, metrics = gate(cand_w)
        out_sub = run_dir / f"cand_{idx}_{cand_path.stem}"
        admitted = evaluate_run(
            ref_weights, cand_w, heldout_path, out_sub,
            f"real_heldout:{cand_path.name}", round_id=9 + idx, version=version + 1,
            cohort=[1, 2, 3], registry=registry, key_dir=key_dir,
        )
        with sqlite3.connect(registry) as conn:
            cur_v, cur_blob = conn.execute("SELECT version, model FROM current_release WHERE id=1").fetchone()
        if admitted:
            version = cur_v
            ref_weights = cand_w
        f12_rows.append([
            cand_path.name,
            f"{metrics['clean_accuracy'] * 100:.2f}%",
            f"{metrics['asr'] * 100:.2f}%",
            metrics["decision"],
            f"v{cur_v} ({hashlib.sha256(cur_blob).hexdigest()[:10]}...)",
        ])
        f12_records.append({
            "candidate": cand_path.name,
            **metrics,
            "admitted_to_sqlite": admitted,
            "registry_version_after": cur_v,
        })

    _print_table(["Checkpoint ứng viên", "Clean Acc", "Backdoor ASR", "Quyết định F12", "Bản đang lưu SQLite"], f12_rows)

    json_path = _save_json(run_dir / "result.json", {
        "f5": {"gamma": args.gamma, "raw_norm": raw_n, "clipped_norm": clip_n},
        "f10": {"probe_norm": args.probe_norm, "ok_at_2": ok_2, "bound_2": b2, "ok_at_3": ok_3, "bound_3": b3},
        "f12": f12_records,
    })
    print(f"\nMinh chứng JSON : {json_path}")
    return 0


# ==============================================================================
# 5. pqc — ML-DSA-65 (NIST FIPS 204), 9 đòn Tamper/Rollback & Zeroize
# ==============================================================================
ATTACK_ALIASES: Dict[str, str] = {
    "tamper-clip": "T1_tamper_clipping_bound",
    "tamper-hash": "T2_tamper_model_hash",
    "bitflip": "T3_bitflip_signature",
    "wrong-key": "T4_untrusted_signer",
    "manifest-rollback": "T5_manifest_rollback",
    "tamper-model": "R1_tampered_checkpoint",
    "rollback": "R2_release_rollback",
    "restart-rollback": "R3_rollback_after_restart",
    "domain-sep": "R4_domain_separation",
}


def cmd_pqc(args: argparse.Namespace) -> int:
    from src.attacks.rollback_tamper_attack import run_attacks
    from src.pqc.mldsa_signer import MLDSASigner

    run_dir = _make_run_dir("pqc", args.out_dir)
    _banner("DEMO HẬU LƯỢNG TỬ ML-DSA-65 (NIST FIPS 204) & CHỐNG ROLLBACK (F0/F2/F3/F13/F14)")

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

    print(f"[F0/F14] Thông số chuẩn NIST FIPS 204 ({config.PQC_ALGORITHM_NAME} · {config.PQC_SECURITY_LEVEL}):")
    print(f"         PK = {len(pk)} B | SK = {len(sk_buf)} B | Sig = {len(sig)} B | Verify hợp lệ: {valid}")
    print(f"         Độ trễ CPU: KeyGen = {keygen_ms:.2f} ms | Sign = {sign_ms:.2f} ms | Verify = {verify_ms:.2f} ms")
    print(f"         Zeroize xóa sạch khóa bí mật khỏi RAM (bytearray -> 0): {zeroized}\n")

    report = run_attacks(work_dir=run_dir / "pqc_work")
    target = args.attack.lower()
    if target != "all":
        resolved = ATTACK_ALIASES.get(target, args.attack)
        filtered = [a for a in report["attacks"] if a["attack"].lower().startswith(resolved.lower())]
        if not filtered:
            valid_choices = ", ".join(["all", *ATTACK_ALIASES.keys()])
            raise ValueError(f"Không tìm thấy đòn tấn công '{args.attack}'. Chọn một trong: {valid_choices}")
    else:
        filtered = report["attacks"]

    rows = [
        [a["attack"], "CHẶN (ĐẠT)" if a["blocked"] else "LỌT!", a["description"], a["reason"][:52]]
        for a in filtered
    ]
    _print_table(["Mã đòn tấn công", "Kết quả", "Kịch bản tấn công", "Thông báo chặn từ hệ thống"], rows)
    blocked = sum(1 for a in filtered if a["blocked"])
    print(f"\nTổng kết: {blocked}/{len(filtered)} cuộc tấn công bị chặn thành công.")

    json_path = _save_json(run_dir / "result.json", {
        "fips204": {
            "algorithm": config.PQC_ALGORITHM_NAME,
            "pk_bytes": len(pk),
            "sk_bytes": len(sk_buf),
            "sig_bytes": len(sig),
            "keygen_ms": round(keygen_ms, 2),
            "sign_ms": round(sign_ms, 2),
            "verify_ms": round(verify_ms, 2),
            "secret_key_zeroized": zeroized,
        },
        "selected_attack": args.attack,
        "attacks": filtered,
    })
    print(f"Minh chứng JSON : {json_path}")
    return 0


# ==============================================================================
# 6. train-round — Chạy THẬT 1 vòng (hoặc N vòng) FL trên PneumoniaMNIST
# ==============================================================================
def cmd_train_round(args: argparse.Namespace) -> int:
    from src.ml.secure_fl_driver import ScenarioConfig, SecureFLDriver

    run_dir = _make_run_dir("train-round", args.out_dir)
    use_secagg = not args.no_secagg
    l2_clip = args.clip or args.full_defense
    norm_check = args.norm_check or args.full_defense
    val_gate = args.gate or args.full_defense
    use_pqc = (args.pqc or args.full_defense) and use_secagg

    attack_rounds = [args.rounds] if args.attack else []
    dropout_round = args.rounds if args.dropout != "none" else None

    cfg = ScenarioConfig(
        name="CLI_Live_Train_Round",
        secagg=use_secagg,
        l2_clip=l2_clip,
        norm_check=norm_check,
        validation_gate=val_gate,
        pqc=use_pqc,
        attack_rounds=attack_rounds,
        dropout_round=dropout_round,
        dropout_mode=args.dropout,
        rounds=args.rounds,
        local_epochs=args.epochs,
        gamma=args.gamma,
        seed=args.seed,
    )

    _banner(f"CHẠY THẬT {args.rounds} VÒNG FEDERATED LEARNING TRÊN PNEUMONIAMNIST (CPU)")
    print(
        f"Cấu hình bật : SecAgg+={cfg.secagg} | F5 Clip={cfg.l2_clip} | F10 Norm={cfg.norm_check} "
        f"| F12 Gate={cfg.validation_gate} | PQC={cfg.pqc}"
    )
    print(
        f"Kịch bản thử : Local epochs={cfg.local_epochs} | Backdoor={bool(attack_rounds)} (gamma={cfg.gamma}) "
        f"| Dropout={cfg.dropout_mode}\n"
    )

    driver = SecureFLDriver(cfg, run_dir=run_dir)
    init_path: Optional[Path] = args.init_model
    if init_path is None and args.attack and args.rounds == 1 and not args.from_scratch:
        default_pre = DEFAULT_SCENARIO_DIR / "scenario1_round09.npy"
        if default_pre.is_file():
            init_path = default_pre
    if init_path is not None:
        w0 = np.load(init_path, allow_pickle=False).astype(np.float32)
        driver.server.global_model = w0.astype(np.float64).copy()
        driver.global_plain = w0.astype(np.float64).copy()
        pre_ev = driver._evaluate(w0)
        print(
            f"Mô hình khởi điểm : {init_path.name} "
            f"(Clean Acc = {pre_ev['clean_acc']:.2f}%, ASR = {pre_ev['asr']:.2f}%)"
        )
    else:
        print("Mô hình khởi điểm : ToyCNN ngẫu nhiên (seed=" + str(cfg.seed) + ")")
    print()

    round_records = []
    for r in range(1, cfg.rounds + 1):
        rec = driver.run_round(r)
        round_records.append(rec)

        print(f"--- Vòng {r} ({rec['duration_s']}s) | Quyết định: {rec['decision']} | Version: {rec['version_monotonic']} ---")
        if "F3_manifest_verified" in rec:
            print(f"  [F2/F3] ML-DSA-65 Manifest Verified : {rec['F3_manifest_verified']}")
        norm_rows = [
            [cid, f"{info['raw']:.4f}", f"{info['sent']:.4f}", "ĐỘC HẠI (TW Huế)" if info["malicious"] else "Trung thực"]
            for cid, info in rec["update_norms"].items()
        ]
        _print_table(["Bệnh viện (F4/F5)", "||Δ|| gốc", "||Δ|| gửi", "Vai trò"], norm_rows)
        if "D3" in rec:
            d3 = rec["D3"]
            err = d3.get("decode_error_max_abs")
            err_str = f"{err:.2e}" if isinstance(err, (int, float)) else "-"
            print(
                f"  [F8-F10] Góp tổng: {d3.get('contributing_clients')} | Rớt: {d3.get('dropped_clients')} "
                f"| ||Y||={d3.get('aggregate_norm', 0):.3f} / cận {d3.get('norm_bound')} "
                f"| sai số={err_str} | unmask={d3.get('unmask_duration_ms', 0):.2f} ms"
            )
        if "F12" in rec:
            f12 = rec["F12"]
            print(
                f"  [F12] Validation Gate: CleanAcc={f12['clean_accuracy']*100:.2f}% "
                f"(ref {f12['reference_accuracy']*100:.2f}%) | ASR={f12['asr']*100:.2f}% -> {f12['decision']}"
            )
        print(f"  [Test độc lập 624 ảnh] Clean Acc = {rec['test_clean_acc']:.2f}% | Backdoor ASR = {rec['test_asr']:.2f}%\n")

    json_path = _save_json(run_dir / "result.json", {"config": cfg.__dict__, "rounds": round_records})
    print(f"Minh chứng JSON : {json_path}")
    return 0


# ==============================================================================
# 7. docker — Điều khiển nhanh cụm 4 container Docker F13
# ==============================================================================
def _docker_env(project_name: str, tv3_run: Path) -> Dict[str, str]:
    env = os.environ.copy()
    env["COMPOSE_PROJECT_NAME"] = project_name
    env["TV3_RUN"] = str(tv3_run.resolve())
    return env


def _run_subprocess(cmd: List[str], env: Optional[Dict[str, str]] = None, check: bool = False) -> int:
    print(f"$ {' '.join(cmd)}")
    completed = subprocess.run(cmd, cwd=str(PROJECT_ROOT), env=env)
    if check and completed.returncode != 0:
        raise RuntimeError(f"Lệnh thất bại với mã {completed.returncode}: {' '.join(cmd)}")
    return completed.returncode


def cmd_docker(args: argparse.Namespace) -> int:
    from src.infra.demo_tv3_all import run_tv3_demo

    name = args.name
    base_dir = PROJECT_ROOT / "checkpoint" / f"docker-{name}"
    admit_dir = base_dir / "admit"

    if args.action == "run":
        _banner(f"DOCKER F13 · LẦN 1: DỰNG 4 CONTAINER & NHẬN PHIÊN BẢN v1 (project={name})")
        if not admit_dir.exists():
            run_tv3_demo(base_dir)
        env = _docker_env(name, admit_dir)
        _run_subprocess(["docker", "compose", "up", "--build", "-d"], env=env, check=True)
        time.sleep(5)
        _run_subprocess(["docker", "compose", "ps", "-a"], env=env)
        print("\n--- Log mạng nội bộ của Server (HTTP GET 200 từ 3 bệnh viện) ---")
        _run_subprocess(["docker", "compose", "logs", "--no-color", "server"], env=env)
        print("\n--- Log xác minh ML-DSA-65 của 3 Bệnh viện ---")
        _run_subprocess(["docker", "compose", "logs", "--no-color", "client-bachmai", "client-choray", "client-hue"], env=env)
        return 0

    if args.action == "rollback":
        _banner(f"DOCKER F13 · LẦN 2: TẮT/BẬT LẠI CONTAINER CHỨNG MINH ANTI-ROLLBACK (project={name})")
        if not admit_dir.exists():
            raise FileNotFoundError(f"Chưa thấy {admit_dir}. Hãy chạy `sfl docker run --name {name}` trước.")
        env = _docker_env(name, admit_dir)
        _run_subprocess(["docker", "compose", "down"], env=env, check=True)
        _run_subprocess(["docker", "compose", "up", "-d"], env=env, check=True)
        time.sleep(5)
        _run_subprocess(["docker", "compose", "ps", "-a"], env=env)
        _run_subprocess(["docker", "compose", "logs", "--no-color", "client-bachmai", "client-choray", "client-hue"], env=env)
        return 0

    if args.action == "tamper":
        _banner(f"DOCKER F13 · PHÁ 1 BYTE model.bin CHỨNG MINH CHẶN TAMPER (project={name}-tamper)")
        if not admit_dir.exists():
            run_tv3_demo(base_dir)
        tamper_dir = base_dir / "admit-tamper"
        if tamper_dir.exists():
            shutil.rmtree(tamper_dir)
        shutil.copytree(admit_dir, tamper_dir)
        model_file = tamper_dir / "release" / "model.bin"
        raw = bytearray(model_file.read_bytes())
        raw[0] ^= 0x01
        model_file.write_bytes(raw)
        print(f"Đã lật 1 bit đầu tiên của: {model_file}")

        tamper_proj = f"{name}-tamper"
        env = _docker_env(tamper_proj, tamper_dir)
        try:
            _run_subprocess(["docker", "compose", "up", "-d"], env=env, check=True)
            time.sleep(5)
            _run_subprocess(["docker", "compose", "ps", "-a"], env=env)
            _run_subprocess(["docker", "compose", "logs", "--no-color", "client-bachmai"], env=env)
        finally:
            _run_subprocess(["docker", "compose", "down", "-v"], env=env)
        return 0

    if args.action == "inspect-db":
        vol = f"{name}_{args.hospital}"
        _banner(f"SOI Ổ ĐĨA SQLITE & D8 JSON BÊN TRONG VOLUME: {vol}")
        code = (
            "import sqlite3, hashlib; "
            "c = sqlite3.connect('/state/client.sqlite'); "
            "v, m = c.execute('SELECT version, model FROM current_release WHERE id=1').fetchone(); "
            "print('SQLite -> version =', v, '| model_bytes =', len(m), '| sha256 =', hashlib.sha256(m).hexdigest()); "
            "print('D8 JSON ->', open('/state/evidence/d8_pqc_provenance/corpus_d8_pqc_provenance.json', encoding='utf-8').read())"
        )
        return _run_subprocess([
            "docker", "run", "--rm", "-v", f"{vol}:/state:ro",
            "nt219-tv3-verifier", "python", "-c", code,
        ])

    if args.action == "clean":
        _banner(f"DỌN SẠCH CONTAINER & VOLUME CỦA PROJECT: {name}")
        target_dir = admit_dir if admit_dir.exists() else PROJECT_ROOT
        env = _docker_env(name, target_dir)
        return _run_subprocess(["docker", "compose", "down", "-v"], env=env)

    raise ValueError(f"Hành động docker không hợp lệ: {args.action}")


# ==============================================================================
# 8. show & audit — Gọi trực tiếp demo 4 màn & kiểm toán 6 Corpus
# ==============================================================================
def cmd_show(args: argparse.Namespace) -> int:
    cmd = [sys.executable, str(PROJECT_ROOT / "scripts" / "demo_attack_defense.py")]
    if args.all or not args.scenario:
        cmd.append("--all")
    else:
        cmd.extend(["--scenario", *(str(s) for s in args.scenario)])
    if args.live:
        cmd.append("--live")
    return _run_subprocess(cmd)


def cmd_audit(args: argparse.Namespace) -> int:
    cmd = [sys.executable, "-m", "src.infra.corpus_audit"]
    if args.strict:
        cmd.append("--strict")
    return _run_subprocess(cmd)


# ==============================================================================
# 9. menu — Chế độ chọn nhanh tương tác (vẫn in ra câu lệnh CLI chuẩn)
# ==============================================================================
def cmd_menu(_args: argparse.Namespace) -> int:
    presets: List[Tuple[str, List[str]]] = [
        ("Soi ảnh phổi #5 + gắn trigger 3×3 (Màn 3 vs Màn 4)", ["inspect-image", "--index", "5", "--trigger"]),
        ("Đắp mặt nạ SecAgg+ & đảo ngược ảnh #5 (so sánh Plain vs Masked)", ["privacy", "--index", "5", "--compare", "--iterations", "300"]),
        ("SecAgg+ 2 pha & Cứu TW Huế rớt mạng sau upload", ["secagg", "--dropout", "after-upload"]),
        ("Phòng vệ Đa tầng TV3 (F5 + F10 cận động + F12 trên heldout.npz)", ["defense", "--gamma", "10", "--probe-norm", "3.5"]),
        ("Hậu lượng tử ML-DSA-65: bắn đủ 9 đòn Tamper & Rollback", ["pqc", "--attack", "all"]),
        ("Chạy THẬT 1 vòng FL trên PneumoniaMNIST (Backdoor + Full Defense)", ["train-round", "--attack", "--full-defense", "--epochs", "1"]),
        ("Chạy Live Demo 4 Màn tổng hợp (--all --live)", ["show", "--all", "--live"]),
        ("Kiểm toán 6 Evidence Corpus (D1–D8)", ["audit", "--strict"]),
    ]
    _banner("MENU DEMO NHANH — SECURE FEDERATED LEARNING (NT219)")
    for idx, (label, argv) in enumerate(presets, start=1):
        print(f"  [{idx}] {label}")
        print(f"      Lệnh tương đương: .\\sfl {' '.join(argv)}")
    print("  [0] Thoát")
    choice = input("\nChọn số (0-8): ").strip()
    if choice == "0" or not choice:
        return 0
    if not choice.isdigit() or not 1 <= int(choice) <= len(presets):
        print("Lựa chọn không hợp lệ.")
        return 1
    _, argv = presets[int(choice) - 1]
    print(f"\n>>> Đang thực thi: .\\sfl {' '.join(argv)}")
    return main(argv)


# ==============================================================================
# Argument Parser
# ==============================================================================
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="sfl",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        description=(
            "Công cụ CLI Demo Đồ án NT219 — Secure Federated Learning (SecAgg+ · Multi-Layer Defense · ML-DSA-65)\n"
            "Mọi lệnh đều gọi mã nguồn thật của dự án và lưu minh chứng cô lập trong checkpoint/cli-runs/."
        ),
        epilog=(
            "Ví dụ nhanh:\n"
            "  .\\sfl inspect-image --index 5 --trigger\n"
            "  .\\sfl privacy --index 5 --compare --attack inverting --iterations 300\n"
            "  .\\sfl secagg --dropout after-upload\n"
            "  .\\sfl defense --gamma 10 --probe-norm 3.5\n"
            "  .\\sfl pqc --attack all\n"
            "  .\\sfl train-round --attack --gamma 10 --full-defense --epochs 1\n"
            "  .\\sfl docker run --name demo1\n"
            "  .\\sfl show --all --live\n"
            "  .\\sfl menu"
        ),
    )
    sub = parser.add_subparsers(dest="command", title="Các lệnh Demo có sẵn", metavar="<lệnh>")

    # 1. inspect-image
    p_img = sub.add_parser("inspect-image", help="Soi ảnh X-quang đầu vào, gắn trigger 3×3 & so sánh Màn 3 vs Màn 4")
    p_img.add_argument("--index", type=int, default=0, help="Chỉ số ảnh trong tập PneumoniaMNIST (mặc định: 0)")
    p_img.add_argument("--split", choices=["test", "val", "heldout"], default="heldout", help="Tập dữ liệu lấy ảnh (mặc định: heldout)")
    p_img.add_argument("--image-file", type=Path, default=None, help="Đường dẫn file ảnh .png/.jpg bên ngoài (tự đổi về 28×28 xám)")
    p_img.add_argument("--trigger", action="store_true", help="Gắn thêm ô vuông trắng 3×3 góc dưới phải (Backdoor trigger)")
    p_img.add_argument("--model-attacked", type=Path, default=DEFAULT_SCENARIO_DIR / "scenario3.npy", help="Checkpoint Màn 3 (bị Backdoor)")
    p_img.add_argument("--model-defended", type=Path, default=DEFAULT_SCENARIO_DIR / "scenario4.npy", help="Checkpoint Màn 4 (đã bật TV3)")
    p_img.add_argument("--no-save-png", action="store_true", help="Không xuất ảnh PNG đối chứng")
    p_img.add_argument("--out-dir", type=Path, default=None, help="Thư mục lưu kết quả tùy chọn")
    p_img.set_defaults(func=cmd_inspect_image)

    # 2. privacy
    p_priv = sub.add_parser("privacy", help="Đắp mặt nạ SecAgg+ (X25519+AES-CTR) & tấn công đảo ngược ảnh (Màn 1–2)")
    p_priv.add_argument("--index", type=int, default=5, help="Chỉ số ảnh X-quang (mặc định: 5)")
    p_priv.add_argument("--split", choices=["test", "val", "heldout"], default="test", help="Tập dữ liệu lấy ảnh (mặc định: test)")
    p_priv.add_argument("--image-file", type=Path, default=None, help="File ảnh .png/.jpg bên ngoài")
    p_priv.add_argument("--label", type=int, choices=[0, 1], default=1, help="Nhãn dùng khi truyền --image-file (mặc định: 1)")
    p_priv.add_argument("--trigger", action="store_true", help="Gắn thêm trigger 3×3 lên ảnh trước khi trích gradient")
    p_priv.add_argument("--mode", choices=["plain", "masked", "compare"], default="compare", help="plain | masked | compare (mặc định: compare)")
    p_priv.add_argument("--attack", choices=["inverting", "dlg"], default="inverting", help="Thuật toán đảo ngược: inverting hoặc dlg")
    p_priv.add_argument("--model", choices=["init", "trained"], default="init", help="Mô hình vòng 0 (init) hoặc sau 10 vòng (trained)")
    p_priv.add_argument("--iterations", type=int, default=300, help="Số bước tối ưu (mặc định: 300 để chạy nhanh ~3-5s)")
    p_priv.add_argument("--seed", type=int, default=0, help="Seed cố định tái lập kết quả")
    p_priv.add_argument("--no-save-png", action="store_true", help="Không xuất ảnh PNG so sánh")
    p_priv.add_argument("--out-dir", type=Path, default=None)
    p_priv.set_defaults(func=cmd_privacy)

    # 3. secagg
    p_sa = sub.add_parser("secagg", help="Mô phỏng SecAgg+ 2 pha (F6–F10) & cứu bệnh viện rớt mạng (Dropout)")
    p_sa.add_argument("--dropout", choices=["none", "after-upload", "before-upload"], default="after-upload",
                      help="Kịch bản TW Huế rớt mạng: none | after-upload | before-upload")
    p_sa.add_argument("--attack-gamma", type=float, default=1.0, help="Hệ số khuếch đại cập nhật của TW Huế (mặc định: 1.0)")
    p_sa.add_argument("--no-clip", dest="clip", action="store_false", default=True, help="Tắt cắt chuẩn F5 ở bệnh viện trung thực")
    p_sa.add_argument("--attacker-clip", action="store_true", help="Cho cả TW Huế tuân thủ F5 (mặc định kẻ tấn công bỏ qua F5)")
    p_sa.add_argument("--seed", type=int, default=42)
    p_sa.add_argument("--out-dir", type=Path, default=None)
    p_sa.set_defaults(func=cmd_secagg)

    # 4. defense
    p_def = sub.add_parser("defense", help="Kiểm chứng Phòng vệ Đa tầng TV3: F5 (Clip) → F10 (Cận động) → F12 (Gate)")
    p_def.add_argument("--gamma", type=float, default=10.0, help="Hệ số khuếch đại thử nghiệm ở F5 (mặc định: 10.0)")
    p_def.add_argument("--probe-norm", type=float, default=3.5, help="Chuẩn tổng thử nghiệm cận động F10 (mặc định: 3.5)")
    p_def.add_argument("--reference", type=Path, default=DEFAULT_SCENARIO_DIR / "scenario1_round09.npy", help="Checkpoint tham chiếu F12")
    p_def.add_argument("--candidates", type=Path, nargs="+", default=None, help="Danh sách checkpoint ứng viên đưa qua F12")
    p_def.add_argument("--heldout", type=Path, default=DEFAULT_HELDOUT, help="Tập kiểm định độc lập heldout.npz")
    p_def.add_argument("--out-dir", type=Path, default=None)
    p_def.set_defaults(func=cmd_defense)

    # 5. pqc
    p_pqc = sub.add_parser("pqc", help="Demo Chữ ký Hậu lượng tử ML-DSA-65 (FIPS 204), 9 đòn Tamper/Rollback & Zeroize")
    p_pqc.add_argument("--attack", default="all",
                       help="Chọn đòn: all | tamper-clip | tamper-hash | bitflip | wrong-key | manifest-rollback | tamper-model | rollback | restart-rollback | domain-sep")
    p_pqc.add_argument("--out-dir", type=Path, default=None)
    p_pqc.set_defaults(func=cmd_pqc)

    # 6. train-round
    p_tr = sub.add_parser("train-round", help="Chạy THẬT 1 vòng (hoặc N vòng) huấn luyện FL trên PneumoniaMNIST (F2–F14)")
    p_tr.add_argument("--rounds", type=int, default=1, help="Số vòng huấn luyện FL (mặc định: 1)")
    p_tr.add_argument("--epochs", type=int, default=1, help="Số local epochs mỗi bệnh viện (1 = nhanh ~3s, 3 = chuẩn spec)")
    p_tr.add_argument("--no-secagg", action="store_true", help="Tắt SecAgg+ để chạy Plain FedAvg")
    p_tr.add_argument("--attack", action="store_true", help="Bật tấn công Backdoor Trojan tại TW Huế ở vòng cuối")
    p_tr.add_argument("--gamma", type=float, default=10.0, help="Hệ số khuếch đại Backdoor (mặc định: 10.0)")
    p_tr.add_argument("--clip", action="store_true", help="Bật F5 L2 Clipping cho bệnh viện trung thực")
    p_tr.add_argument("--norm-check", action="store_true", help="Bật F10 Aggregate Norm Check")
    p_tr.add_argument("--gate", action="store_true", help="Bật F12 Held-out Validation Gate")
    p_tr.add_argument("--pqc", action="store_true", help="Bật F2/F3/F13 ML-DSA-65 + SQLite Anti-Rollback")
    p_tr.add_argument("--full-defense", action="store_true", help="Bật nhanh toàn bộ phòng vệ (F5 + F10 + F12 + PQC)")
    p_tr.add_argument("--dropout", choices=["none", "after-upload", "before-upload"], default="none", help="Giả lập TW Huế rớt mạng")
    p_tr.add_argument("--init-model", type=Path, default=None, help="Nạp sẵn trọng số .npy làm mô hình khởi điểm")
    p_tr.add_argument("--from-scratch", action="store_true", help="Bắt buộc khởi tạo từ ToyCNN ngẫu nhiên (kể cả khi bật --attack)")
    p_tr.add_argument("--seed", type=int, default=42)
    p_tr.add_argument("--out-dir", type=Path, default=None)
    p_tr.set_defaults(func=cmd_train_round)

    # 7. docker
    p_dk = sub.add_parser("docker", help="Điều khiển nhanh cụm 4 container Docker F13 (run | rollback | tamper | inspect-db | clean)")
    p_dk.add_argument("action", choices=["run", "rollback", "tamper", "inspect-db", "clean"], help="Tác vụ Docker muốn chạy")
    p_dk.add_argument("--name", default="sfl-demo", help="Tên phiên Compose/Volume (mặc định: sfl-demo)")
    p_dk.add_argument("--hospital", choices=["bachmai", "choray", "hue"], default="bachmai", help="Bệnh viện cần soi DB với inspect-db")
    p_dk.set_defaults(func=cmd_docker)

    # 8. show & audit & menu
    p_show = sub.add_parser("show", help="Chạy kịch bản Live Demo 4 Màn tổng hợp (scripts/demo_attack_defense.py)")
    p_show.add_argument("--all", action="store_true", help="Chạy đủ cả 4 Màn")
    p_show.add_argument("--scenario", type=int, nargs="+", choices=[1, 2, 3, 4], help="Chọn riêng từng màn (1..4)")
    p_show.add_argument("--live", action="store_true", help="Chạy tính toán live trực tiếp trên CPU")
    p_show.set_defaults(func=cmd_show)

    p_aud = sub.add_parser("audit", help="Kiểm toán toàn vẹn 6 bộ Evidence Corpus (D1–D8)")
    p_aud.add_argument("--strict", action="store_true", help="Trả mã lỗi 1 nếu có JSON hỏng hoặc chứa NaN/Inf")
    p_aud.set_defaults(func=cmd_audit)

    p_menu = sub.add_parser("menu", help="Mở menu tương tác chọn nhanh kịch bản demo (in kèm câu lệnh chuẩn)")
    p_menu.set_defaults(func=cmd_menu)

    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if not getattr(args, "command", None):
        parser.print_help()
        return 0
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
