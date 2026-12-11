"""Persist D3 records from the current SecAgg+ implementation.

The three dropout/healthy cases are executed through the real TV2 secure FL
driver.  The below-threshold case uses the real TV1 server and maskers because
the driver models one hospital dropout at a time.  The latter is a protocol
fail-closed check, not an ML performance measurement.
"""

from __future__ import annotations

import argparse
import json
import math
import subprocess
import tempfile
from pathlib import Path
from typing import Any

import numpy as np

from src.common.config import TOTAL_MODEL_PARAMS
from src.crypto.pairwise_masking import SecAggMasker
from src.federation.server import SecAggServer
from src.ml.datasets.medmnist_loader import HospitalCohortManager, MedMNISTDatasetManager
from src.ml.secure_fl_driver import ScenarioConfig, SecureFLDriver


def _json_safe(value: Any) -> Any:
    """Encode unbounded F10 values without writing non-standard JSON Infinity."""

    if isinstance(value, float) and not math.isfinite(value):
        return "unbounded" if math.isinf(value) else "not-a-number"
    if isinstance(value, dict):
        return {key: _json_safe(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_json_safe(item) for item in value]
    return value


def _commit_hash() -> str:
    try:
        return subprocess.run(
            ["git", "rev-parse", "HEAD"],
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def _run_driver_case(name: str, *, dropout_mode: str = "none") -> dict[str, Any]:
    manager = MedMNISTDatasetManager()
    manager.download_and_load()
    cohort = HospitalCohortManager(manager)
    cohort.partition_cohort()
    config = ScenarioConfig(
        name=name,
        rounds=1,
        local_epochs=1,
        dropout_round=1 if dropout_mode != "none" else None,
        dropout_mode=dropout_mode,
    )
    with tempfile.TemporaryDirectory(prefix="tv1-d3-") as run_dir:
        report = SecureFLDriver(config, run_dir=Path(run_dir), cohort=cohort).run(verbose=False)
    d3 = dict(report["rounds"][0]["D3"])
    d3.update(
        {
            "corpus": "D3_secagg",
            "case": name,
            "data_source": "real",
            "input_source": "real_secure_fl_driver",
            "performance_claim_allowed": False,
            "commit_hash": _commit_hash(),
        }
    )
    return d3


def _run_below_threshold_case() -> dict[str, Any]:
    """Execute the real F7/F9 fail-closed path with fewer than t live clients."""

    cohort = [1, 2, 3]
    maskers = {idx: SecAggMasker(client_idx=idx) for idx in cohort}
    public_keys = {idx: masker.pk_bytes for idx, masker in maskers.items()}
    for masker in maskers.values():
        masker.establish_pairwise_seeds(public_keys)

    server = SecAggServer(np.zeros(TOTAL_MODEL_PARAMS, dtype=np.float32))
    server.start_round(round_id=1)
    server.report_client_dropout(2)
    server.report_client_dropout(3)
    delta = np.zeros(TOTAL_MODEL_PARAMS, dtype=np.float32)
    server.receive_masked_update(
        1,
        maskers[1].compute_masked_vector(delta, cohort),
        float(np.linalg.norm(delta.astype(np.float64))),
        cohort,
    )
    result = server.perform_secure_aggregation()
    record = server.get_round_evidence(result)
    record.update(
        {
            "corpus": "D3_secagg",
            "case": "live_below_threshold",
            "data_source": "real",
            "input_source": "real_protocol_fail_closed",
            "performance_claim_allowed": False,
            "commit_hash": _commit_hash(),
        }
    )
    for masker in maskers.values():
        masker.zeroize()
    server.zeroize_round_secrets()
    return record


def build_real_d3_corpus(output: Path) -> list[dict[str, Any]]:
    """Run and persist the four required D3 protocol cases."""

    records = [
        _run_driver_case("all_three_clients"),
        _run_driver_case("drop_before_upload", dropout_mode="before_upload"),
        _run_driver_case("drop_after_upload", dropout_mode="after_upload"),
        _run_below_threshold_case(),
    ]
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(_json_safe(records), indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    return records


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("evidence/d3_secagg/corpus_d3_secagg.json"),
    )
    build_real_d3_corpus(parser.parse_args().output)
