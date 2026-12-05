"""Evidence-driven runner for the four golden ablation scenarios.

This module never invents accuracy, ASR, DLG, or latency values.  It reads
structured JSON records from the official evidence directories and marks a
scenario as pending when the required corpus or real artifact is absent.
"""

from __future__ import annotations

import argparse
import json
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Sequence


@dataclass(frozen=True)
class ScenarioSpec:
    scenario_id: str
    title: str
    required_corpora: tuple[str, ...]


SCENARIOS: tuple[ScenarioSpec, ...] = (
    ScenarioSpec("scenario_1", "Baseline Plain FL under DLG", ("D6",)),
    ScenarioSpec("scenario_2", "SecAgg+ Shield & Dropout Recovery", ("D3", "D6")),
    ScenarioSpec("scenario_3", "SecAgg+ under Backdoor Trojan Attack", ("D3", "D7")),
    ScenarioSpec("scenario_4", "Full Proposed Architecture", ("D3", "D7", "D8")),
)


CORPUS_DIRS = {
    "D1": "d1_participants",
    "D2": "d2_local_training",
    "D3": "d3_secagg",
    "D6": "d6_privacy_attacks",
    "D7": "d7_robustness_poisoning",
    "D8": "d8_pqc_provenance",
}


def _git_commit() -> str:
    try:
        return subprocess.run(
            ["git", "rev-parse", "HEAD"],
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def _json_files(directory: Path) -> Iterable[Path]:
    if not directory.exists():
        return ()
    return sorted(path for path in directory.rglob("*.json") if path.is_file())


def load_corpora(evidence_root: Path) -> dict[str, list[dict[str, Any]]]:
    corpora: dict[str, list[dict[str, Any]]] = {}
    for corpus_id, directory in CORPUS_DIRS.items():
        records: list[dict[str, Any]] = []
        for path in _json_files(evidence_root / directory):
            try:
                loaded = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                continue
            if isinstance(loaded, dict):
                records.append({**loaded, "_source_file": str(path)})
            elif isinstance(loaded, list):
                records.extend(
                    {**item, "_source_file": str(path)}
                    for item in loaded
                    if isinstance(item, dict)
                )
        corpora[corpus_id] = records
    return corpora


def _source_label(records: Sequence[dict[str, Any]]) -> str:
    labels = {record.get("data_source") for record in records}
    return "real" if labels and labels == {"real"} else "synthetic"


def _dependency_sources(records: Sequence[dict[str, Any]]) -> dict[str, str]:
    sources: dict[str, set[str]] = {}
    for record in records:
        for name, source in record.get("dependency_source", {}).items():
            sources.setdefault(str(name), set()).add(str(source))
    return {name: ",".join(sorted(values)) for name, values in sorted(sources.items())}


def _metric_rows(records: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    allowed = {
        "round",
        "round_id",
        "clean_accuracy",
        "loss",
        "asr",
        "ssim",
        "psnr",
        "clipping_bound",
        "aggregate_norm",
        "norm_bound",
        "unmask_duration_ms",
        "duration_s",
    }
    rows = []
    for record in records:
        row = {key: record[key] for key in allowed if key in record}
        if row:
            rows.append(row)
    return rows


def run_ablation(evidence_root: Path) -> dict[str, Any]:
    corpora = load_corpora(evidence_root)
    scenarios: list[dict[str, Any]] = []
    for spec in SCENARIOS:
        records = [record for corpus in spec.required_corpora for record in corpora[corpus]]
        files = sorted({record["_source_file"] for record in records})
        data_source = _source_label(records)
        missing = [corpus for corpus in spec.required_corpora if not corpora[corpus]]
        scenarios.append(
            {
                "scenario_id": spec.scenario_id,
                "title": spec.title,
                "status": "pending_data" if missing else "measured",
                "data_source": data_source,
                "performance_claim_allowed": bool(records) and data_source == "real",
                "required_corpora": list(spec.required_corpora),
                "missing_corpora": missing,
                "dependency_source": _dependency_sources(records),
                "source_files": files,
                "metrics": _metric_rows(records),
                "notes": (
                    "No performance conclusion: required real evidence is absent."
                    if missing or data_source != "real"
                    else "Metrics copied from structured evidence without transformation."
                ),
            }
        )
    return {
        "schema": "tv1.ablation.v1",
        "commit_hash": _git_commit(),
        "data_source": "real"
        if all(item["data_source"] == "real" for item in scenarios)
        else "synthetic",
        "scenarios": scenarios,
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence-root", type=Path, default=Path("evidence"))
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("evidence/ablation/ablation_results.json"),
    )
    args = parser.parse_args(argv)
    result = run_ablation(args.evidence_root)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
