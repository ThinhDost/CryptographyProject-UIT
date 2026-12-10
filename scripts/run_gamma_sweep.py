"""
Sensitivity of the backdoor to the Constrain-and-Scale factor gamma, with and without the
full defence stack. Answers two review questions:
  * Which gamma replaces the model without wrecking clean accuracy under the TV1 update
    rule w + sum/|U| (expected gamma = |U| = 3)?
  * Does an attacker that does NOT scale (gamma = 1) slip under F10, and is F12 then the
    layer that stops it (defence in depth)?

Output: evidence/ablation/tv2_gamma_sweep.json
    python scripts/run_gamma_sweep.py [--gammas 1 3 5 10]
"""

import argparse
import json
import sys
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.ml.datasets.medmnist_loader import HospitalCohortManager, MedMNISTDatasetManager
from src.ml.secure_fl_driver import GOLDEN_SCENARIOS, SecureFLDriver, _commit


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--gammas", type=float, nargs="+", default=[1.0, 3.0, 5.0, 10.0])
    args = parser.parse_args()

    manager = MedMNISTDatasetManager()
    manager.download_and_load()
    cohort = HospitalCohortManager(manager)
    cohort.partition_cohort()

    rows = []
    for sid in (3, 4):
        for gamma in args.gammas:
            cfg = replace(GOLDEN_SCENARIOS[sid], gamma=gamma, name=f"{GOLDEN_SCENARIOS[sid].name}_g{gamma:g}")
            rep = SecureFLDriver(cfg, cohort=cohort).run(verbose=False)
            last = rep["rounds"][-1]
            d3 = last.get("D3", {})
            row = {
                "scenario": sid,
                "gamma": gamma,
                "attacker_update_norm": last["update_norms"]["hospital_hue"]["sent"],
                "aggregate_norm": d3.get("aggregate_norm"),
                "norm_bound": d3.get("norm_bound"),
                "F10_enabled": d3.get("F10_enabled"),
                "F10_passed": d3.get("norm_check_passed"),
                "F12_decision": last.get("F12", {}).get("decision"),
                "F12_heldout_asr": last.get("F12", {}).get("asr"),
                "round_decision": last["decision"],
                "pre_attack_test_clean_acc": rep["rounds"][-2]["test_clean_acc"],
                "final_test_clean_acc": last["test_clean_acc"],
                "final_test_asr": last["test_asr"],
            }
            rows.append(row)
            print(json.dumps(row), flush=True)

    out = PROJECT_ROOT / "evidence" / "ablation" / "tv2_gamma_sweep.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({
        "corpus": "D7_robustness_poisoning",
        "event": "Constrain_and_Scale_gamma_sweep",
        "data_source": "real",
        "commit_hash": _commit(),
        "update_rule": "w_{t+1} = w_t + sum_i Delta_i / |U| (TV1 F11)",
        "attack_round": 10,
        "rows": rows,
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }, indent=2), encoding="utf-8")
    print(f"-> {out.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
