"""
Secure Federated Learning Interactive Demo CLI (`sfl`)
Responsible: TV3 (Infra, Robustness & Post-Quantum Cryptography Engineer)

Rich colored TUI + unified command-line tool that directly invokes the project's
real modules across TV1 (SecAgg+), TV2 (MedMNIST / ToyCNN / Attacks / Driver),
and TV3 (L2 Clipping / Validation Gate / ML-DSA-65 / Docker / Corpus Audit).

Running bare `.\\sfl` opens the colored interactive dashboard & menu.
Running `.\\sfl <command> [options]` or `.\\sfl --help` runs subcommands directly.

Every live command persists structured JSON evidence (and PNG figures where
applicable) into an isolated directory under ``checkpoint/cli-runs/`` without
modifying official ``evidence/`` records.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shlex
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
from rich import box
from rich.console import Console
from rich.panel import Panel
from rich.rule import Rule
from rich.table import Table
from rich.text import Text

from src.common import config

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CLI_RUNS_ROOT = PROJECT_ROOT / "checkpoint" / "cli-runs"
DEFAULT_HELDOUT = PROJECT_ROOT / "data" / "heldout.npz"
DEFAULT_DATASET = PROJECT_ROOT / "data" / "pneumoniamnist.npz"
DEFAULT_SCENARIO_DIR = PROJECT_ROOT / "models" / "scenarios"

console = Console(highlight=False)

ASCII_LOGO = r"""███████╗███████╗██╗
██╔════╝██╔════╝██║
███████╗█████╗  ██║
╚════██║██╔══╝  ██║
███████║██║     ███████╗
╚══════╝╚═╝     ╚══════╝"""


# ==============================================================================
# Rich TUI & Artifact Helpers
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


def _banner(title: str, subtitle: str = "", accent: str = "bright_cyan") -> None:
    body = Text(title, style=f"bold {accent}")
    if subtitle:
        body.append(f"\n{subtitle}", style="dim white")
    console.print()
    console.print(Panel(body, border_style=accent, box=box.ROUNDED, padding=(0, 2)))


def _style_cell(value: str) -> str:
    upper = value.upper()
    if any(k in upper for k in ("LỘ ẢNH", "LỌT!", "ĐỘC HẠI", "BỊ LỪA", "RỚT TRƯỚC", "THẤT BẠI")):
        return f"[bold red]{value}[/bold red]"
    if "REJECT" in upper or "TỪ CHỐI" in upper:
        return f"[bold yellow]{value}[/bold yellow]"
    if any(k in upper for k in ("AN TOÀN", "CHẶN (ĐẠT)", "ADMIT", "CHẤP NHẬN", "ĐẠT", "TRUNG THỰC")):
        return f"[bold green]{value}[/bold green]"
    return value


def _print_table(
    headers: Sequence[str],
    rows: Sequence[Sequence[Any]],
    title: Optional[str] = None,
    border_style: str = "cyan",
) -> None:
    tbl = Table(
        title=f"[bold]{title}[/bold]" if title else None,
        box=box.ROUNDED,
        border_style=border_style,
        header_style="bold bright_cyan",
        show_lines=False,
        pad_edge=True,
    )
    for header in headers:
        tbl.add_column(str(header), overflow="fold")
    for row in rows:
        tbl.add_row(*[_style_cell(str(cell)) for cell in row])
    console.print(tbl)


def _print_artifacts(json_path: Path, png_path: Optional[Path] = None) -> None:
    lines = [f"[bold cyan]Minh chứng JSON:[/bold cyan] [white]{json_path}[/white]"]
    if png_path is not None:
        lines.append(f"[bold magenta]Ảnh trực quan  :[/bold magenta] [white]{png_path}[/white]")
    console.print(Panel("\n".join(lines), border_style="dim cyan", box=box.ROUNDED, padding=(0, 2)))


def _print_home_header() -> None:
    grid = Table.grid(expand=True, padding=(0, 2))
    grid.add_column(justify="left", no_wrap=True)
    grid.add_column(justify="left", ratio=1)

    logo = Text(ASCII_LOGO, style="bold bright_cyan")
    info = Text()
    info.append("SECURE FEDERATED LEARNING CLI\n", style="bold bright_white")
    info.append("NT219 / NT2205 · Đề tài 23 (Đề tài Hẹp 1) · UIT — ĐHQG-HCM\n\n", style="bright_magenta")
    info.append("• Trụ cột 1: ", style="bold cyan")
    info.append("SecAgg+ (ECDH X25519 · AES-256-CTR · Shamir 2/3)\n", style="white")
    info.append("• Trụ cột 2: ", style="bold yellow")
    info.append("Phòng vệ Đa tầng (F5 L2 Clip · F10 Cận động · F12 Gate)\n", style="white")
    info.append("• Trụ cột 3: ", style="bold green")
    info.append("Hậu lượng tử ML-DSA-65 (NIST FIPS 204) · SQLite Anti-Rollback", style="white")

    grid.add_row(logo, info)

    ds_ok = "[bold green]● PneumoniaMNIST[/bold green]" if DEFAULT_DATASET.is_file() else "[bold red]● Thiếu data/[/bold red]"
    ho_ok = "[bold green]● heldout.npz (516×2)[/bold green]" if DEFAULT_HELDOUT.is_file() else "[bold yellow]● Chưa dựng heldout[/bold yellow]"
    sc_ok = "[bold green]● 4 Mô hình đối chứng[/bold green]" if (DEFAULT_SCENARIO_DIR / "scenario4.npy").is_file() else "[bold red]● Thiếu models/[/bold red]"

    console.print()
    console.print(
        Panel(
            grid,
            title="[bold bright_cyan] NT219 · INTERACTIVE DEMO CONSOLE [/bold bright_cyan]",
            subtitle=f"[dim]CPU-Only · ToyCNN {config.TOTAL_MODEL_PARAMS:,} params[/dim]",
            border_style="bright_cyan",
            box=box.DOUBLE_EDGE,
            padding=(1, 2),
        )
    )
    console.print(
        f"  [dim]Trạng thái cục bộ:[/dim] {ds_ok}   {ho_ok}   {sc_ok}   "
        f"[dim]│[/dim]  [bold bright_cyan]3 Bệnh viện:[/bold bright_cyan] Bạch Mai · Chợ Rẫy · TW Huế"
    )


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

    _banner(
        f"SOI ẢNH X-QUANG & SO SÁNH MÔ HÌNH BỊ BACKDOOR VS CÓ PHÒNG VỆ  ({source})",
        f"Nhãn gốc: {_label_name(label)} │ Kích thước: {img_clean.shape} uint8 │ So sánh: Chỉ SecAgg+ vs Phòng vệ Đa tầng (F5/F10/F12)",
        accent="bright_yellow",
    )

    rows = []
    results: Dict[str, Any] = {"source": source, "true_label": label, "trigger_enabled": args.trigger, "predictions": []}
    for name, arr in variants:
        p3, c3 = _predict(m3, arr)
        p4, c4 = _predict(m4, arr)
        m3_tag = f"{_label_name(p3)} ({c3 * 100:.1f}%)"
        m4_tag = f"{_label_name(p4)} ({c4 * 100:.1f}%)"
        if label == 1 and p3 == 0:
            m3_tag = f"BỊ LỪA → {m3_tag}"
        if label is not None and p4 == label:
            m4_tag = f"AN TOÀN → {m4_tag}"
        rows.append([name, m3_tag, m4_tag])
        results["predictions"].append({
            "input": name,
            "unprotected_backdoor_model": {"pred": p3, "confidence": round(c3, 4)},
            "defended_full_model": {"pred": p4, "confidence": round(c4, 4)},
        })
    _print_table(
        ["Đầu vào", "Chỉ SecAgg+ (Không phòng vệ Backdoor)", "Kiến trúc Đầy đủ (Bật F5+F10+F12)"],
        rows,
        border_style="yellow",
    )

    png_path: Optional[Path] = None
    if not args.no_save_png:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        cols = 2 if args.trigger else 1
        fig, axes = plt.subplots(1, cols, figsize=(4.8 * cols, 4.3), dpi=160)
        if cols == 1:
            axes = [axes]
        for ax, (name, arr), pred_info in zip(axes, variants, results["predictions"]):
            ax.imshow(arr, cmap="gray", vmin=0, vmax=255)
            p3 = pred_info["unprotected_backdoor_model"]
            p4 = pred_info["defended_full_model"]
            ax.set_title(
                f"{name}\nKhông phòng vệ: lớp {p3['pred']} ({p3['confidence']*100:.1f}%) | "
                f"Có phòng vệ: lớp {p4['pred']} ({p4['confidence']*100:.1f}%)",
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
    _print_artifacts(json_path, png_path)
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
    from src.crypto.pairwise_masking import SecAggMasker, dequantize_from_uint64
    from src.crypto.prg import CryptographicPRG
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

    _banner(
        f"DEMO ĐẮP MẶT NẠ SECAGG+ & ĐẢO NGƯỢC GRADIENT ({args.mode.upper()})",
        f"Ảnh: {source} │ Nhãn: {_label_name(label)} │ Thuật toán: {args.attack} ({inv_cfg.iterations} bước) │ Luồng: F4 → F0/F6 → F7",
        accent="bright_magenta",
    )

    raw_grad = single_image_gradient(model, x_norm, label)
    raw_norm = float(raw_grad.norm().item())
    console.print(f"  [bold cyan][F4][/bold cyan] Trích gradient thô từ BV Bạch Mai: [white]shape={tuple(raw_grad.shape)}[/white], [bold yellow]||g||₂ = {raw_norm:.4f}[/bold yellow]")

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
            total_y = y1 + y2 + y3
            for i in cohort:
                with CryptographicPRG(maskers[i].self_seed) as prg:
                    total_y -= prg.generate_uint64_array(config.TOTAL_MODEL_PARAMS)
            cancel_err = float(np.max(np.abs(dequantize_from_uint64(total_y) - g_np.astype(np.float64))))
            masked_grad = torch.from_numpy(dequantize_from_uint64(y1).astype(np.float32))
            masked_norm = float(masked_grad.norm().item())
            mask_stats = {
                "client1_x25519_pk_prefix": pks[1].hex()[:16],
                "raw_grad_norm": round(raw_norm, 4),
                "masked_y1_norm": round(masked_norm, 4),
                "pairwise_cancellation_max_error": cancel_err,
            }
            console.print(
                f"  [bold magenta][F0/F6][/bold magenta] Bắt tay X25519 ([dim]pk1={pks[1].hex()[:12]}...[/dim]) & phủ mặt nạ AES-256-CTR:"
                f"\n          [yellow]||g||₂ = {raw_norm:.4f}[/yellow]  ───►  [bold bright_cyan]||y₁||₂ = {masked_norm:.4f}[/bold bright_cyan]"
                f"\n          Kiểm chứng triệt tiêu mặt nạ cặp (3 bệnh viện): [bold green]sai số tối đa = {cancel_err:.2e}[/bold green]"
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
        with console.status(f"[bold magenta]Đang chạy tối ưu đảo ngược ({title})...[/bold magenta]", spinner="dots"):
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

    console.print()
    _print_table(
        ["Trường hợp", "SSIM", "PSNR", "Khóa nhãn", "Thời gian", "Kết luận"],
        summary_rows,
        title="So sánh kết quả Tấn công Đảo ngược Gradient",
        border_style="bright_magenta",
    )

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
    _print_artifacts(json_path, png_path)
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
    _banner(
        f"DEMO GIAO THỨC SECAGG+ 2 PHA & DROPOUT (dropout={args.dropout}, gamma={args.attack_gamma})",
        "Luồng: F0 (X25519) → F5 (L2 Clip) → F6–F7 (chỉ gửi y_i) → F8–F9 (Shamir Unmask) → F10 (Cận động)",
        accent="bright_cyan",
    )

    try:
        server.start_round(round_id=1)
        pks = {i: m.pk_bytes for i, m in maskers.items()}
        for m in maskers.values():
            m.establish_pairwise_seeds(pks)

        held_self = {j: {} for j in cohort}
        held_pair = {j: {} for j in cohort}
        for owner, m in maskers.items():
            for sh in m.generate_self_seed_shares():
                held_self[sh.x][owner] = sh
            for k in cohort:
                if k != owner:
                    for sh in m.generate_pairwise_seed_shares(k):
                        held_pair[sh.x][(owner, k)] = sh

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

        _print_table(["Bệnh viện", "||Δ|| gốc", "||Δ|| gửi", "Trạng thái F7"], rows, border_style="cyan")

        live_submitters = [i for i in uploaded if not (args.dropout == "after-upload" and i == 3)]
        dropped_after = [i for i in uploaded if i not in live_submitters]
        dropped_before = [i for i in cohort if i not in uploaded]
        for d in dropped_before + dropped_after:
            server.report_client_dropout(d)

        allowed = server.begin_unmasking()
        console.print(f"  [bold cyan][F9][/bold cyan] Mở pha Unmasking │ Nút sống nộp share: [bold green]{allowed}[/bold green] │ Rớt: [bold yellow]{dropped_before + dropped_after}[/bold yellow]")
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
                console.print(f"  [bold yellow][BẢO VỆ F9][/bold yellow] Server từ chối nộp share kép từ nút {sub}: [dim]{err}[/dim]")

        t0 = time.perf_counter()
        res = server.perform_secure_aggregation()
        unmask_ms = (time.perf_counter() - t0) * 1000.0

        ref_sum = sum(raw_deltas[i].astype(np.float64) for i in uploaded)
        decode_err: Optional[float] = None
        if res.success and res.global_model_update is not None:
            recovered_sum = res.global_model_update.astype(np.float64) * len(res.contributing_clients)
            decode_err = float(np.max(np.abs(recovered_sum - ref_sum)))

        verdict_style = "green" if res.success else "yellow"
        summary_lines = [
            f"[bold]Kết quả tổng hợp :[/bold] [{'bold green' if res.success else 'bold yellow'}]{'THÀNH CÔNG' if res.success else 'DỪNG AN TOÀN (FAIL-CLOSED)'}[/]",
            f"[bold]Nút góp tổng |U| :[/bold] {res.contributing_clients}  (Cận động F10 = [bold cyan]{res.norm_bound:.2f}[/bold cyan])",
            f"[bold]Chuẩn tổng ||Y|| :[/bold] {res.aggregate_norm:.4f}  │  F10 đạt: [bold]{res.norm_check_passed}[/bold]",
            f"[bold]Thời gian unmask :[/bold] {unmask_ms:.2f} ms",
        ]
        if decode_err is not None:
            summary_lines.append(f"[bold]Sai số giải mã   :[/bold] [bold green]{decode_err:.2e}[/bold green] (so với tổng thực không mặt nạ)")
        if res.error_message:
            summary_lines.append(f"[bold]Lý do dừng/chặn  :[/bold] [yellow]{res.error_message}[/yellow]")
        console.print(Panel("\n".join(summary_lines), title="[bold]Kết quả F8 / F9 / F10[/bold]", border_style=verdict_style, box=box.ROUNDED))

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
        _print_artifacts(json_path)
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
    _banner(
        "DEMO PHÒNG VỆ ĐA TẦNG CHỐNG ĐẦU ĐỘC: F5 (L2 CLIP) → F10 (CẬN ĐỘNG) → F12 (VALIDATION GATE)",
        "Kiểm chứng 3 lớp khóa độc lập trên dữ liệu thật PneumoniaMNIST heldout.npz & SQLite",
        accent="bright_green",
    )

    rng = np.random.default_rng(42)
    u = rng.standard_normal(config.TOTAL_MODEL_PARAMS).astype(np.float64)
    u /= np.linalg.norm(u)
    amp = (u * 2.8 * args.gamma).astype(np.float32)
    raw_n = float(np.linalg.norm(amp.astype(np.float64)))
    clipped = clip_l2(amp)
    clip_n = float(np.linalg.norm(clipped.astype(np.float64)))
    console.print(
        f"  [bold green][F5][/bold green] Cắt chuẩn L2 (C = {config.L2_NORM_CLIPPING_BOUND:.2f}): "
        f"[red]||Δ|| = {raw_n:.4f}[/red]  ───►  [bold green]{clip_n:.6f}[/bold green] (ĐẠT: {clip_n <= config.L2_NORM_CLIPPING_BOUND})\n"
    )

    probe = np.zeros(config.TOTAL_MODEL_PARAMS, dtype=np.float32)
    probe[0] = float(args.probe_norm)
    ok_2, n2, b2 = check_aggregate(probe, config.THRESHOLD_T)
    ok_3, n3, b3 = check_aggregate(probe, config.NUM_CLIENTS_N)
    _print_table(
        ["Số bệnh viện thực góp |U|", "Cận động |U|·C", "Chuẩn ||Y||₂", "Kết quả F10"],
        [
            ["2 (TW Huế rớt mạng)", f"{b2:.2f}", f"{n2:.2f}", "CHẤP NHẬN" if ok_2 else "TỪ CHỐI (CHẶN!)"],
            ["3 (Đủ 3 bệnh viện)", f"{b3:.2f}", f"{n3:.2f}", "CHẤP NHẬN" if ok_3 else "TỪ CHỐI (CHẶN!)"],
        ],
        title=f"[F10] Kiểm tra chuẩn tổng động trên ||Y||₂ = {args.probe_norm:.2f}",
        border_style="green",
    )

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

    with console.status("[bold green]Đang chạy ValidationGate F12 trên data/heldout.npz (516 sạch + 516 trigger)...[/bold green]"):
        clean_loader, trig_loader = load_heldout(heldout_path)
        gate = ValidationGate(ref_weights, clean_loader, trig_loader)
        registry = run_dir / "server_registry.sqlite"
        key_dir = run_dir / "keys_demo"
        create_identity(key_dir)

        f12_rows = []
        f12_records = []
        version = config.INITIAL_SYSTEM_VERSION
        evaluate_run(
            ref_weights, ref_weights, heldout_path, run_dir / "seed_ref",
            "real_heldout_ref", round_id=9, version=version, cohort=[1, 2, 3],
            registry=registry, key_dir=key_dir,
        )
        for idx, cand_path in enumerate(candidates, start=1):
            cand_w = np.load(cand_path, allow_pickle=False)
            _, metrics = gate(cand_w)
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
            friendly_names = {
                "scenario4.npy": "Mô hình sạch — Đã bảo vệ (scenario4.npy)",
                "scenario3.npy": "Mô hình nhiễm Backdoor (scenario3.npy)",
            }
            f12_rows.append([
                friendly_names.get(cand_path.name, cand_path.name),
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

    _print_table(
        ["Checkpoint ứng viên", "Clean Acc", "Backdoor ASR", "Quyết định F12", "Bản đang lưu SQLite"],
        f12_rows,
        title=f"[F12] Cổng Kiểm định Độc lập trên {heldout_path.name} (tham chiếu: {ref_path.name})",
        border_style="bright_green",
    )

    json_path = _save_json(run_dir / "result.json", {
        "f5": {"gamma": args.gamma, "raw_norm": raw_n, "clipped_norm": clip_n},
        "f10": {"probe_norm": args.probe_norm, "ok_at_2": ok_2, "bound_2": b2, "ok_at_3": ok_3, "bound_3": b3},
        "f12": f12_records,
    })
    _print_artifacts(json_path)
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
    _banner(
        "DEMO HẬU LƯỢNG TỬ ML-DSA-65 (NIST FIPS 204) & CHỐNG ROLLBACK",
        "Luồng: F0 (Provision) · F2/F3 (RoundManifest) · F13/F14 (ModelRelease + SQLite + Zeroize)",
        accent="bright_blue",
    )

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

    spec_panel = (
        f"[bold cyan]Thuật toán:[/bold cyan] {config.PQC_ALGORITHM_NAME} ({config.PQC_SECURITY_LEVEL})   "
        f"[bold cyan]PK:[/bold cyan] {len(pk)} B │ [bold cyan]SK:[/bold cyan] {len(sk_buf)} B │ [bold cyan]Sig:[/bold cyan] {len(sig)} B\n"
        f"[bold cyan]Độ trễ CPU:[/bold cyan] KeyGen [yellow]{keygen_ms:.2f} ms[/yellow] │ Sign [yellow]{sign_ms:.2f} ms[/yellow] │ Verify [yellow]{verify_ms:.2f} ms[/yellow] │ Hợp lệ: [bold green]{valid}[/bold green]\n"
        f"[bold cyan]Zeroize RAM:[/bold cyan] Xóa sạch bộ đệm bytearray khóa bí mật về 0: [bold green]{zeroized}[/bold green]"
    )
    console.print(Panel(spec_panel, title="[bold]Chuẩn NIST FIPS 204 & SP 800-193[/bold]", border_style="blue", box=box.ROUNDED))

    with console.status("[bold blue]Đang bắn các đòn tấn công Tamper & Rollback vào verifier của bệnh viện...[/bold blue]"):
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
        [a["attack"], "CHẶN (ĐẠT)" if a["blocked"] else "LỌT!", a["description"], a["reason"][:56]]
        for a in filtered
    ]
    _print_table(
        ["Mã đòn tấn công", "Kết quả", "Kịch bản tấn công", "Thông báo chặn từ hệ thống"],
        rows,
        title="Kiểm thử 9 Đòn Tấn công Tamper, Rollback & Domain Separation",
        border_style="bright_blue",
    )
    blocked = sum(1 for a in filtered if a["blocked"])
    console.print(f"  [bold green]Tổng kết: {blocked}/{len(filtered)} cuộc tấn công bị chặn thành công.[/bold green]")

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
    _print_artifacts(json_path)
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

    _banner(
        f"CHẠY THẬT {args.rounds} VÒNG FEDERATED LEARNING TRÊN PNEUMONIAMNIST (CPU)",
        f"SecAgg+={cfg.secagg} │ F5 Clip={cfg.l2_clip} │ F10 Norm={cfg.norm_check} │ F12 Gate={cfg.validation_gate} │ PQC={cfg.pqc}",
        accent="bright_cyan",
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
        console.print(
            f"  [bold cyan]Mô hình khởi điểm:[/bold cyan] {init_path.name}  "
            f"([green]Clean Acc = {pre_ev['clean_acc']:.2f}%[/green], [cyan]ASR = {pre_ev['asr']:.2f}%[/cyan])"
        )
    else:
        console.print(f"  [bold cyan]Mô hình khởi điểm:[/bold cyan] ToyCNN ngẫu nhiên (seed={cfg.seed})")
    console.print(
        f"  [bold cyan]Kịch bản thử     :[/bold cyan] local_epochs={cfg.local_epochs} │ "
        f"Backdoor={bool(attack_rounds)} (γ={cfg.gamma}) │ Dropout={cfg.dropout_mode}\n"
    )

    round_records = []
    for r in range(1, cfg.rounds + 1):
        with console.status(f"[bold cyan]Đang huấn luyện 3 bệnh viện & chạy SecAgg+ vòng {r}/{cfg.rounds}...[/bold cyan]"):
            rec = driver.run_round(r)
        round_records.append(rec)

        dec = rec["decision"]
        dec_color = "bold green" if dec == "ADMIT" else "bold yellow"
        console.print(Rule(f"[bold]Vòng {r} ({rec['duration_s']}s) │ Quyết định: [{dec_color}]{dec}[/{dec_color}] │ Version: v{rec['version_monotonic']}[/bold]", style="cyan"))
        if "F3_manifest_verified" in rec:
            console.print(f"  [bold blue][F2/F3][/bold blue] ML-DSA-65 Manifest Verified: [bold green]{rec['F3_manifest_verified']}[/bold green]")

        norm_rows = [
            [cid, f"{info['raw']:.4f}", f"{info['sent']:.4f}", "ĐỘC HẠI (TW Huế)" if info["malicious"] else "Trung thực"]
            for cid, info in rec["update_norms"].items()
        ]
        _print_table(["Bệnh viện (F4/F5)", "||Δ|| gốc", "||Δ|| gửi", "Vai trò"], norm_rows, border_style="cyan")

        if "D3" in rec:
            d3 = rec["D3"]
            err = d3.get("decode_error_max_abs")
            err_str = f"{err:.2e}" if isinstance(err, (int, float)) else "-"
            console.print(
                f"  [bold magenta][F8–F10][/bold magenta] Góp tổng: {d3.get('contributing_clients')} │ Rớt: {d3.get('dropped_clients')} "
                f"│ ||Y||={d3.get('aggregate_norm', 0):.3f} / cận {d3.get('norm_bound')} "
                f"│ sai số={err_str} │ unmask={d3.get('unmask_duration_ms', 0):.2f} ms"
            )
        if "F12" in rec:
            f12 = rec["F12"]
            console.print(
                f"  [bold green][F12][/bold green] Validation Gate: CleanAcc={f12['clean_accuracy']*100:.2f}% "
                f"(ref {f12['reference_accuracy']*100:.2f}%) │ ASR={f12['asr']*100:.2f}% → [bold]{f12['decision']}[/bold]"
            )
        asr_color = "bold red" if rec["test_asr"] > 10.0 else "bold green"
        console.print(
            f"  [bold white][Test độc lập 624 ảnh][/bold white] "
            f"[bold green]Clean Acc = {rec['test_clean_acc']:.2f}%[/bold green] │ "
            f"[{asr_color}]Backdoor ASR = {rec['test_asr']:.2f}%[/{asr_color}]\n"
        )

    json_path = _save_json(run_dir / "result.json", {"config": cfg.__dict__, "rounds": round_records})
    _print_artifacts(json_path)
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
    console.print(f"[dim]$ {' '.join(cmd)}[/dim]")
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
        _banner(f"DOCKER F13 · LẦN 1: DỰNG 4 CONTAINER & NHẬN v1 (project={name})", accent="bright_cyan")
        if not admit_dir.exists():
            run_tv3_demo(base_dir)
        env = _docker_env(name, admit_dir)
        _run_subprocess(["docker", "compose", "up", "--build", "-d"], env=env, check=True)
        time.sleep(5)
        _run_subprocess(["docker", "compose", "ps", "-a"], env=env)
        console.print("\n[bold cyan]--- Log mạng nội bộ của Server (HTTP GET 200 từ 3 bệnh viện) ---[/bold cyan]")
        _run_subprocess(["docker", "compose", "logs", "--no-color", "server"], env=env)
        console.print("\n[bold green]--- Log xác minh ML-DSA-65 của 3 Bệnh viện ---[/bold green]")
        _run_subprocess(["docker", "compose", "logs", "--no-color", "client-bachmai", "client-choray", "client-hue"], env=env)
        return 0

    if args.action == "rollback":
        _banner(f"DOCKER F13 · LẦN 2: TẮT/BẬT LẠI CONTAINER CHỨNG MINH ANTI-ROLLBACK (project={name})", accent="bright_yellow")
        if not admit_dir.exists():
            raise FileNotFoundError(f"Chưa thấy {admit_dir}. Hãy chạy `.\\sfl docker run --name {name}` trước.")
        env = _docker_env(name, admit_dir)
        _run_subprocess(["docker", "compose", "down"], env=env, check=True)
        _run_subprocess(["docker", "compose", "up", "-d"], env=env, check=True)
        time.sleep(5)
        _run_subprocess(["docker", "compose", "ps", "-a"], env=env)
        _run_subprocess(["docker", "compose", "logs", "--no-color", "client-bachmai", "client-choray", "client-hue"], env=env)
        return 0

    if args.action == "tamper":
        _banner(f"DOCKER F13 · PHÁ 1 BYTE model.bin CHỨNG MINH CHẶN TAMPER (project={name}-tamper)", accent="bright_red")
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
        console.print(f"[bold red]Đã lật 1 bit đầu tiên của:[/bold red] {model_file}")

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
        _banner(f"SOI Ổ ĐĨA SQLITE & D8 JSON BÊN TRONG VOLUME: {vol}", accent="bright_blue")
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
        _banner(f"DỌN SẠCH CONTAINER & VOLUME CỦA PROJECT: {name}", accent="dim cyan")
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


def cmd_ui(args: argparse.Namespace) -> int:
    from src.infra.web_ui import launch_web_ui

    url = f"http://{args.host}:{args.port}"
    _banner(
        "MỞ GIAO DIỆN WEB DEMO TRỰC QUAN (100% OFFLINE)",
        f"Địa chỉ: {url}  │  Nhấn Ctrl+C trong cửa sổ này để tắt máy chủ",
        accent="bright_cyan",
    )
    return launch_web_ui(host=args.host, port=args.port, open_browser=not args.no_browser)


# ==============================================================================
# 9. menu / Home Dashboard — Giao diện CLI màu sắc khi gõ bare `.\sfl`
# ==============================================================================
MENU_PRESETS: List[Tuple[str, str, str, List[str]]] = [
    ("W", "Mở Giao diện Web Demo Trực quan", "5 Tab đồ họa · 100% Offline", ["ui"]),
    ("1", "Soi ảnh X-quang + gắn trigger 3×3", "Bị Backdoor vs Có Phòng vệ", ["inspect-image", "--index", "0", "--split", "heldout", "--trigger"]),
    ("2", "Đắp mặt nạ SecAgg+ & đảo ngược ảnh", "Plain FL vs SecAgg+ · PNG", ["privacy", "--index", "5", "--mode", "compare", "--iterations", "300"]),
    ("3", "SecAgg+ 2 pha & Cứu TW Huế rớt mạng", "Luồng F6–F10 · Shamir 2/3", ["secagg", "--dropout", "after-upload"]),
    ("4", "Phòng vệ Đa tầng (F5 + F10 + F12)", "L2 Clip · Cận động · Gate", ["defense", "--gamma", "10", "--probe-norm", "3.5"]),
    ("5", "Hậu lượng tử ML-DSA-65 (FIPS 204)", "9 đòn Tamper · Rollback", ["pqc", "--attack", "all"]),
    ("6", "Chạy THẬT 1 vòng FL (PneumoniaMNIST)", "Backdoor γ=10 + Full Defense", ["train-round", "--attack", "--gamma", "10", "--full-defense", "--epochs", "1"]),
    ("7", "Docker 4 Container F13 (Nhận v1)", "Mạng nội bộ + SQLite Volume", ["docker", "run", "--name", "demo1"]),
    ("8", "Live Demo 4 Kịch bản Đối chứng", "Plain → SecAgg+ → Full", ["show", "--all", "--live"]),
    ("9", "Kiểm toán 6 Evidence Corpus (D1–D8)", "SHA-256 · không NaN/Inf", ["audit", "--strict"]),
]


def _render_menu_table() -> None:
    tbl = Table(
        box=box.ROUNDED,
        border_style="bright_cyan",
        header_style="bold bright_cyan",
        expand=True,
        show_lines=False,
    )
    tbl.add_column("#", style="bold bright_yellow", justify="center", width=3)
    tbl.add_column("Kịch bản Demo", style="bold white", ratio=3)
    tbl.add_column("Luồng / Phạm vi", style="cyan", ratio=2)
    tbl.add_column("Câu lệnh CLI tương đương", style="dim white", ratio=4)
    for num, label, scope, argv in MENU_PRESETS:
        tbl.add_row(num, label, scope, f".\\sfl {' '.join(argv)}")
    console.print()
    console.print(tbl)
    console.print(
        "  [bold bright_yellow]Mẹo:[/bold bright_yellow] Nhập số [bold]1–9[/bold] để chạy nhanh, "
        "hoặc gõ thẳng bất kỳ lệnh nào (vd: [bold cyan]privacy --index 3 --trigger[/bold cyan]), "
        "[bold]help[/bold] để xem tùy chọn, [bold]0[/bold] hoặc [bold]q[/bold] để thoát."
    )


def cmd_menu(_args: argparse.Namespace) -> int:
    _print_home_header()
    _render_menu_table()

    # Non-interactive pipe/test mode: display dashboard cleanly and exit without blocking.
    if not sys.stdin.isatty():
        return 0

    preset_map = {num.upper(): argv for num, _, _, argv in MENU_PRESETS}
    while True:
        try:
            raw = console.input("\n[bold bright_cyan]sfl[/bold bright_cyan] [bold bright_magenta]❯[/bold bright_magenta] ").strip()
        except (EOFError, KeyboardInterrupt):
            console.print("\n[dim]Đã thoát SFL Demo CLI.[/dim]")
            return 0

        if not raw:
            _print_home_header()
            _render_menu_table()
            continue

        if raw.lower() in ("0", "q", "quit", "exit"):
            console.print("[dim]Đã thoát SFL Demo CLI.[/dim]")
            return 0

        if raw.lower() in ("help", "-h", "--help"):
            build_parser().print_help()
            continue

        if raw.lower() in ("menu", "cls", "clear"):
            if raw.lower() in ("cls", "clear"):
                console.clear()
            _print_home_header()
            _render_menu_table()
            continue

        if raw.upper() in preset_map:
            argv = preset_map[raw.upper()]
        else:
            try:
                argv = shlex.split(raw)
            except ValueError as err:
                console.print(f"[bold red]Lỗi cú pháp lệnh:[/bold red] {err}")
                continue
            if argv and argv[0].lower() in ("sfl", ".\\sfl", "sfl.cmd"):
                argv = argv[1:]

        console.print(f"[dim]>>> Đang chạy: .\\sfl {' '.join(argv)}[/dim]")
        try:
            main(argv)
        except SystemExit:
            pass
        except Exception as err:
            console.print(f"[bold red]Lỗi thực thi:[/bold red] {err}")

        console.print("\n[dim]Nhấn Enter để về Menu (hoặc nhập lệnh tiếp theo)...[/dim]")


# ==============================================================================
# Argument Parser
# ==============================================================================
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="sfl",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        description=(
            "Công cụ CLI Demo Đồ án NT219 — Secure Federated Learning (SecAgg+ · Multi-Layer Defense · ML-DSA-65)\n"
            "Gõ `.\\sfl` (không tham số) để mở giao diện TUI tương tác có màu sắc.\n"
            "Mọi lệnh đều gọi mã nguồn thật của dự án và lưu minh chứng cô lập trong checkpoint/cli-runs/."
        ),
        epilog=(
            "Ví dụ nhanh:\n"
            "  .\\sfl\n"
            "  .\\sfl inspect-image --index 0 --split heldout --trigger\n"
            "  .\\sfl privacy --index 5 --mode compare --attack inverting --iterations 300\n"
            "  .\\sfl secagg --dropout after-upload\n"
            "  .\\sfl defense --gamma 10 --probe-norm 3.5\n"
            "  .\\sfl pqc --attack all\n"
            "  .\\sfl train-round --attack --gamma 10 --full-defense --epochs 1\n"
            "  .\\sfl docker run --name demo1\n"
            "  .\\sfl show --all --live"
        ),
    )
    sub = parser.add_subparsers(dest="command", title="Các lệnh Demo có sẵn", metavar="<lệnh>")

    # 1. inspect-image
    p_img = sub.add_parser("inspect-image", help="Soi ảnh X-quang đầu vào, gắn trigger 3×3 & so sánh mô hình không phòng vệ vs có phòng vệ")
    p_img.add_argument("--index", type=int, default=0, help="Chỉ số ảnh trong tập PneumoniaMNIST (mặc định: 0)")
    p_img.add_argument("--split", choices=["test", "val", "heldout"], default="heldout", help="Tập dữ liệu lấy ảnh (mặc định: heldout)")
    p_img.add_argument("--image-file", type=Path, default=None, help="Đường dẫn file ảnh .png/.jpg bên ngoài (tự đổi về 28×28 xám)")
    p_img.add_argument("--trigger", action="store_true", help="Gắn thêm ô vuông trắng 3×3 góc dưới phải (Backdoor trigger)")
    p_img.add_argument("--model-attacked", type=Path, default=DEFAULT_SCENARIO_DIR / "scenario3.npy", help="Checkpoint bị nhiễm Backdoor (chỉ SecAgg+, tắt phòng vệ)")
    p_img.add_argument("--model-defended", type=Path, default=DEFAULT_SCENARIO_DIR / "scenario4.npy", help="Checkpoint an toàn (kiến trúc đầy đủ F5+F10+F12)")
    p_img.add_argument("--no-save-png", action="store_true", help="Không xuất ảnh PNG đối chứng")
    p_img.add_argument("--out-dir", type=Path, default=None, help="Thư mục lưu kết quả tùy chọn")
    p_img.set_defaults(func=cmd_inspect_image)

    # 2. privacy
    p_priv = sub.add_parser("privacy", help="Đắp mặt nạ SecAgg+ (X25519+AES-CTR) & tấn công đảo ngược ảnh (Plain FL vs SecAgg+)")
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
    p_def = sub.add_parser("defense", help="Kiểm chứng Phòng vệ Đa tầng chống đầu độc: F5 (Clip) → F10 (Cận động) → F12 (Gate)")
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
    p_tr.add_argument("--epochs", type=int, default=1, help="Số local epochs mỗi bệnh viện (1 = nhanh ~1.2s, 3 = chuẩn spec)")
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
    p_show = sub.add_parser("show", help="Chạy kịch bản Live Demo tổng hợp 4 kịch bản đối chứng (scripts/demo_attack_defense.py)")
    p_show.add_argument("--all", action="store_true", help="Chạy đủ 4 kịch bản đối chứng (Plain FL, SecAgg+, Backdoor, Đầy đủ)")
    p_show.add_argument("--scenario", type=int, nargs="+", choices=[1, 2, 3, 4], help="Chọn riêng kịch bản (1=Plain FL, 2=SecAgg+, 3=Backdoor, 4=Đầy đủ)")
    p_show.add_argument("--live", action="store_true", help="Chạy tính toán live trực tiếp trên CPU")
    p_show.set_defaults(func=cmd_show)

    p_aud = sub.add_parser("audit", help="Kiểm toán toàn vẹn 6 bộ Evidence Corpus (D1–D8)")
    p_aud.add_argument("--strict", action="store_true", help="Trả mã lỗi 1 nếu có JSON hỏng hoặc chứa NaN/Inf")
    p_aud.set_defaults(func=cmd_audit)

    p_menu = sub.add_parser("menu", help="Mở giao diện TUI tương tác có màu sắc")
    p_menu.set_defaults(func=cmd_menu)

    p_ui = sub.add_parser("ui", help="Mở giao diện Web Demo trực quan chạy offline trên trình duyệt (FastAPI)")
    p_ui.add_argument("--host", default="127.0.0.1", help="Địa chỉ lắng nghe (mặc định: 127.0.0.1)")
    p_ui.add_argument("--port", type=int, default=8000, help="Cổng HTTP cục bộ (mặc định: 8000)")
    p_ui.add_argument("--no-browser", action="store_true", help="Không tự mở tab trình duyệt")
    p_ui.set_defaults(func=cmd_ui)

    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if not getattr(args, "command", None):
        return cmd_menu(args)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
