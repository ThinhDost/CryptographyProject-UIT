"""Đo CA và ASR cho các checkpoint do nhóm cung cấp trên cùng một bộ kiểm định."""

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np

from src.infra.corpus_recorder import CorpusRecorder
from src.robustness.evaluation_harness import ValidationGate, load_heldout


SCENARIO_FILES = {
    1: "tv2_scenario1.json",
    2: "tv2_scenario2.json",
    3: "tv2_scenario3.json",
    4: "tv2_scenario4.json",
}


def load_real_scenario_evidence(evidence_dir: Path) -> dict[int, dict[str, Any]]:
    """Load exactly the four TV2 scenario records and reject synthetic input.

    Stub files are intentionally ignored because they are not one of the
    canonical ``tv2_scenarioN.json`` inputs.  A canonical file that is missing,
    malformed, or marked synthetic is an error rather than a reason to
    silently downgrade the report.
    """

    loaded: dict[int, dict[str, Any]] = {}
    errors: list[str] = []
    for scenario_id, filename in SCENARIO_FILES.items():
        path = evidence_dir / filename
        if not path.is_file():
            errors.append(f"missing real evidence: {path}")
            continue
        try:
            record = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            errors.append(f"cannot read {path}: {exc}")
            continue
        if not isinstance(record, dict):
            errors.append(f"{path} must contain a JSON object")
            continue
        if record.get("data_source") != "real":
            errors.append(
                f"{path} is not eligible: data_source={record.get('data_source')!r}"
            )
            continue
        if not record.get("commit_hash"):
            errors.append(f"{path} is missing commit_hash")
            continue
        loaded[scenario_id] = record
    if errors:
        raise FileNotFoundError("Real ablation evidence is incomplete:\n- " + "\n- ".join(errors))
    return loaded


def _scenario_summary(scenario_id: int, record: dict[str, Any], source: Path) -> dict[str, Any]:
    """Project only measured fields into the report schema."""

    rounds = record.get("rounds", [])
    if not isinstance(rounds, list) or not rounds:
        raise ValueError(f"{source} has no measured rounds")
    return {
        "scenario_id": f"scenario_{scenario_id}",
        "scenario": record.get("scenario"),
        "data_source": "real",
        "performance_claim_allowed": True,
        "commit_hash": record["commit_hash"],
        "source_file": str(source),
        "final_test_clean_acc": record.get("final_test_clean_acc"),
        "final_test_asr": record.get("final_test_asr"),
        "rejections": record.get("rejections", {}),
        "rounds": [
            {
                "round_id": item.get("round_id"),
                "clean_acc": item.get("test_clean_acc"),
                "asr": item.get("test_asr"),
                "duration_s": item.get("duration_s"),
                "decision": item.get("decision"),
            }
            for item in rounds
            if isinstance(item, dict)
        ],
    }


def _write_ablation_plots(summaries: list[dict[str, Any]], output_dir: Path) -> list[Path]:
    """Render four plots exclusively from the real scenario summaries."""

    import matplotlib.pyplot as plt

    output_dir.mkdir(parents=True, exist_ok=True)
    labels = [summary["scenario_id"].replace("scenario_", "S") for summary in summaries]
    outputs: list[Path] = []

    def save(fig: Any, stem: str) -> None:
        png = output_dir / f"{stem}.png"
        pdf = output_dir / f"{stem}.pdf"
        fig.savefig(png, dpi=300, bbox_inches="tight")
        fig.savefig(pdf, dpi=300, bbox_inches="tight")
        outputs.extend([png, pdf])
        plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 4))
    for summary, label in zip(summaries, labels):
        rounds = [item for item in summary["rounds"] if item["clean_acc"] is not None]
        ax.plot([item["round_id"] for item in rounds], [item["clean_acc"] for item in rounds], marker="o", label=label)
    ax.set_title("Real ablation: clean accuracy by round")
    ax.set_xlabel("Round")
    ax.set_ylabel("Clean accuracy (%)")
    ax.legend()
    fig.tight_layout()
    save(fig, "01_ablation_clean_accuracy")

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar(labels, [summary["final_test_asr"] for summary in summaries])
    ax.set_title("Real ablation: final backdoor ASR")
    ax.set_ylabel("ASR (%)")
    fig.tight_layout()
    save(fig, "02_ablation_backdoor_asr")

    fig, ax = plt.subplots(figsize=(7, 4))
    f10 = [summary["rejections"].get("F10", 0) for summary in summaries]
    f12 = [summary["rejections"].get("F12", 0) for summary in summaries]
    width = 0.35
    positions = np.arange(len(labels))
    ax.bar(positions - width / 2, f10, width, label="F10 rejects")
    ax.bar(positions + width / 2, f12, width, label="F12 rejects")
    ax.set_xticks(positions, labels)
    ax.set_title("Real ablation: robustness gate decisions")
    ax.set_ylabel("Rejected rounds")
    ax.legend()
    fig.tight_layout()
    save(fig, "03_ablation_gate_rejections")

    fig, ax = plt.subplots(figsize=(7, 4))
    durations = [
        sum(float(item["duration_s"] or 0.0) for item in summary["rounds"])
        for summary in summaries
    ]
    ax.bar(labels, durations)
    ax.set_title("Real ablation: cumulative measured runtime")
    ax.set_ylabel("Seconds")
    fig.tight_layout()
    save(fig, "04_ablation_runtime_seconds")
    return outputs


def build_real_ablation_report(
    evidence_dir: Path,
    report_path: Path,
    plots_dir: Path | None = None,
) -> dict[str, Any]:
    """Build the canonical report from TV2's four real scenario records."""

    records = load_real_scenario_evidence(evidence_dir)
    summaries = [
        _scenario_summary(scenario_id, records[scenario_id], evidence_dir / SCENARIO_FILES[scenario_id])
        for scenario_id in sorted(records)
    ]
    report: dict[str, Any] = {
        "schema": "tv1.ablation.v2",
        "data_source": "real",
        "performance_claim_allowed": all(item["performance_claim_allowed"] for item in summaries),
        "scenarios": summaries,
    }
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    if plots_dir is not None:
        _write_ablation_plots(summaries, plots_dir)
    return report


def compare(reference: Path, candidates: list[Path], heldout: Path, run: Path) -> None:
    run.mkdir(parents=True, exist_ok=False)
    reference_weights = np.load(reference, allow_pickle=False)
    clean, trigger = load_heldout(heldout)
    gate = ValidationGate(reference_weights, clean, trigger)
    recorder = CorpusRecorder(str(run))
    data_hash = hashlib.sha256(heldout.read_bytes()).hexdigest()
    for path in candidates:
        weights = np.load(path, allow_pickle=False)
        passed, metrics = gate(weights)
        recorder.record_entry("D7", {"event": "ablation_evaluation", "checkpoint": path.name,
                              "model_hash": hashlib.sha256(weights.astype("<f4").tobytes()).hexdigest(),
                              "reference_checkpoint": reference.name, "validation_hash": data_hash,
                              "passes_gate": passed, **metrics})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--candidates", nargs="+", type=Path)
    parser.add_argument("--heldout", type=Path)
    parser.add_argument("--run", type=Path)
    parser.add_argument("--evidence-dir", type=Path)
    parser.add_argument("--report", type=Path, default=Path("evidence/ablation/ablation_results.json"))
    parser.add_argument("--plots-dir", type=Path, default=Path("evidence/plots"))
    args = parser.parse_args()
    if args.evidence_dir is not None:
        build_real_ablation_report(args.evidence_dir, args.report, args.plots_dir)
    elif args.reference and args.candidates and args.heldout and args.run:
        compare(args.reference, args.candidates, args.heldout, args.run)
    else:
        parser.error(
            "use either --evidence-dir for the four real TV2 scenarios, or "
            "--reference/--candidates/--heldout/--run for checkpoint evaluation"
        )
