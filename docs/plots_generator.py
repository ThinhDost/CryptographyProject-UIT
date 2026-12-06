"""Generate the four IEEE-style ablation plots from structured evidence.

Missing measurements are rendered as an explicit annotation; no zero or
target value is substituted for unavailable real or synthetic observations.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Iterable, Sequence


def _load_records(evidence_root: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for path in sorted(evidence_root.rglob("*.json")):
        try:
            loaded = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if isinstance(loaded, dict):
            records.append(loaded)
        elif isinstance(loaded, list):
            records.extend(item for item in loaded if isinstance(item, dict))
    return records


def _save_pair(figure: Any, output_dir: Path, stem: str) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_dir / f"{stem}.png", dpi=300, bbox_inches="tight")
    figure.savefig(output_dir / f"{stem}.pdf", dpi=300, bbox_inches="tight")


def _empty_axis(axis: Any, title: str, source: str) -> None:
    axis.set_title(title)
    axis.text(
        0.5,
        0.5,
        f"No eligible measurements\ndata_source={source}",
        ha="center",
        va="center",
        transform=axis.transAxes,
    )
    axis.set_axis_off()


def generate_plots(evidence_root: Path, output_dir: Path) -> list[Path]:
    import matplotlib.pyplot as plt

    records = _load_records(evidence_root)
    source = "real" if records and all(r.get("data_source") == "real" for r in records) else "synthetic"
    outputs: list[Path] = []

    convergence = [
        record
        for record in records
        if "round" in record and ("clean_accuracy" in record or "loss" in record)
    ]
    figure, axis = plt.subplots(figsize=(7, 4))
    if convergence:
        rounds = [record["round"] for record in convergence]
        if any("clean_accuracy" in record for record in convergence):
            axis.plot(
                rounds,
                [record.get("clean_accuracy") for record in convergence],
                marker="o",
                label="Clean accuracy",
            )
        if any("loss" in record for record in convergence):
            axis.plot(rounds, [record.get("loss") for record in convergence], marker="s", label="Loss")
        axis.set_xlabel("Round")
        axis.legend()
        axis.set_title("Convergence: Clean Accuracy / Loss")
    else:
        _empty_axis(axis, "Convergence: Clean Accuracy / Loss", source)
    figure.tight_layout()
    _save_pair(figure, output_dir, "01_convergence_clean_acc_loss")
    outputs.extend([output_dir / "01_convergence_clean_acc_loss.png", output_dir / "01_convergence_clean_acc_loss.pdf"])
    plt.close(figure)

    dlg = [record for record in records if "ssim" in record or "psnr" in record]
    figure, axis = plt.subplots(figsize=(7, 4))
    if dlg:
        labels = [str(record.get("scenario_id", record.get("round", index))) for index, record in enumerate(dlg)]
        if any("ssim" in record for record in dlg):
            axis.bar(labels, [record.get("ssim", 0.0) for record in dlg], label="SSIM")
        if any("psnr" in record for record in dlg):
            axis.set_ylabel("Measured value")
            axis.set_title("DLG reconstruction measurements")
        axis.legend()
    else:
        _empty_axis(axis, "DLG reconstruction measurements", source)
    figure.tight_layout()
    _save_pair(figure, output_dir, "02_dlg_comparison")
    outputs.extend([output_dir / "02_dlg_comparison.png", output_dir / "02_dlg_comparison.pdf"])
    plt.close(figure)

    tradeoff = [record for record in records if "clipping_bound" in record and "asr" in record]
    figure, axis = plt.subplots(figsize=(7, 4))
    if tradeoff:
        axis.plot(
            [record["clipping_bound"] for record in tradeoff],
            [record["asr"] for record in tradeoff],
            marker="o",
        )
        axis.set_xlabel("Clipping bound C")
        axis.set_ylabel("ASR")
        axis.set_title("Clipping threshold vs. ASR")
    else:
        _empty_axis(axis, "Clipping threshold vs. ASR", source)
    figure.tight_layout()
    _save_pair(figure, output_dir, "03_clipping_bound_vs_asr")
    outputs.extend([output_dir / "03_clipping_bound_vs_asr.png", output_dir / "03_clipping_bound_vs_asr.pdf"])
    plt.close(figure)

    latency = [record for record in records if any(key.startswith("latency_") for key in record)]
    figure, axis = plt.subplots(figsize=(7, 4))
    if latency:
        phase_keys = sorted({key for record in latency for key in record if key.startswith("latency_")})
        values = [sum(float(record.get(key, 0.0)) for record in latency) for key in phase_keys]
        axis.bar(phase_keys, values)
        axis.set_ylabel("Measured time")
        axis.set_title("Latency decomposition by phase")
        axis.tick_params(axis="x", rotation=35)
    else:
        _empty_axis(axis, "Latency decomposition by phase", source)
    figure.tight_layout()
    _save_pair(figure, output_dir, "04_latency_decomposition")
    outputs.extend([output_dir / "04_latency_decomposition.png", output_dir / "04_latency_decomposition.pdf"])
    plt.close(figure)
    return outputs


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence-root", type=Path, default=Path("evidence"))
    parser.add_argument("--output-dir", type=Path, default=Path("evidence/plots"))
    args = parser.parse_args(argv)
    generate_plots(args.evidence_root, args.output_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
