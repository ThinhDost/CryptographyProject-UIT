"""Tests for the real-only golden-scenario report path."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from src.robustness.ablation_eval import build_real_ablation_report, load_real_scenario_evidence


def _record(scenario: int, source: str = "real") -> dict:
    return {
        "scenario": f"S{scenario}",
        "data_source": source,
        "commit_hash": "abc123",
        "rounds": [{"round_id": 1, "test_clean_acc": 80.0, "test_asr": 2.0, "duration_s": 1.0}],
        "final_test_clean_acc": 80.0,
        "final_test_asr": 2.0,
        "rejections": {"F10": 0, "F12": 0},
    }


def test_real_loader_ignores_stub_files(tmp_path: Path) -> None:
    evidence = tmp_path / "ablation"
    evidence.mkdir()
    (evidence / "corpus_stub.json").write_text(json.dumps({"data_source": "synthetic"}), encoding="utf-8")
    for scenario in range(1, 5):
        (evidence / f"tv2_scenario{scenario}.json").write_text(
            json.dumps(_record(scenario)), encoding="utf-8"
        )

    loaded = load_real_scenario_evidence(evidence)
    assert sorted(loaded) == [1, 2, 3, 4]
    report = build_real_ablation_report(evidence, tmp_path / "report.json", tmp_path / "plots")
    assert report["data_source"] == "real"
    assert report["performance_claim_allowed"] is True
    assert len(report["scenarios"]) == 4
    for stem in (
        "01_ablation_clean_accuracy",
        "02_ablation_backdoor_asr",
        "03_ablation_gate_rejections",
        "04_ablation_runtime_seconds",
    ):
        assert (tmp_path / "plots" / f"{stem}.png").is_file()


def test_real_loader_fails_when_canonical_evidence_is_missing(tmp_path: Path) -> None:
    evidence = tmp_path / "ablation"
    evidence.mkdir()
    for scenario in range(1, 4):
        (evidence / f"tv2_scenario{scenario}.json").write_text(
            json.dumps(_record(scenario)), encoding="utf-8"
        )
    (evidence / "tv2_scenario4_stub.json").write_text(
        json.dumps(_record(4, source="synthetic")), encoding="utf-8"
    )

    with pytest.raises(FileNotFoundError, match="tv2_scenario4.json"):
        load_real_scenario_evidence(evidence)


def test_real_loader_rejects_synthetic_canonical_record(tmp_path: Path) -> None:
    evidence = tmp_path / "ablation"
    evidence.mkdir()
    for scenario in range(1, 5):
        source = "synthetic" if scenario == 2 else "real"
        (evidence / f"tv2_scenario{scenario}.json").write_text(
            json.dumps(_record(scenario, source=source)), encoding="utf-8"
        )

    with pytest.raises(FileNotFoundError, match="not eligible"):
        load_real_scenario_evidence(evidence)
