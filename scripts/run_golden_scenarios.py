"""
Runs the 4 golden ablation scenarios with the team's real SecAgg+/F10/F12/PQC code
(see src/ml/secure_fl_driver.py) and writes evidence/ablation/tv2_scenario{N}.json
plus models/scenarios/scenario{N}.npy for TV3's ablation_eval.

    python scripts/run_golden_scenarios.py              # all 4 scenarios, 10 rounds
    python scripts/run_golden_scenarios.py --scenario 3 4
"""

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from dataclasses import replace

from src.ml.datasets.medmnist_loader import HospitalCohortManager, MedMNISTDatasetManager
from src.ml.secure_fl_driver import GOLDEN_SCENARIOS, SecureFLDriver, save_report


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the 4 golden ablation scenarios")
    parser.add_argument("--scenario", type=int, nargs="+", default=[1, 2, 3, 4], choices=[1, 2, 3, 4])
    parser.add_argument("--rounds", type=int, default=10)
    args = parser.parse_args()

    manager = MedMNISTDatasetManager()
    manager.download_and_load()
    cohort = HospitalCohortManager(manager)
    cohort.partition_cohort()

    summary = {}
    for sid in args.scenario:
        cfg = GOLDEN_SCENARIOS[sid]
        if args.rounds != cfg.rounds:
            shift = args.rounds - cfg.rounds
            cfg = replace(cfg, rounds=args.rounds,
                          attack_rounds=[r + shift for r in cfg.attack_rounds],
                          dropout_round=None if cfg.dropout_round is None else cfg.dropout_round + shift)
        report = SecureFLDriver(cfg, cohort=cohort).run()
        paths = save_report(report, sid)
        summary[sid] = {
            "name": cfg.name,
            "final_clean_acc": report["final_test_clean_acc"],
            "final_asr": report["final_test_asr"],
            "rejections": report["rejections"],
            **paths,
        }
        print(json.dumps(summary[sid], indent=2), flush=True)

    print("\n" + "=" * 78)
    print(f"{'Scenario':<34}{'Clean Acc':>10}{'ASR':>9}   F10/F12/aborted")
    for sid, s in summary.items():
        r = s["rejections"]
        print(f"{s['name']:<34}{s['final_clean_acc']:>9.2f}%{s['final_asr']:>8.2f}%   {r['F10']}/{r['F12']}/{r['aborted']}")


if __name__ == "__main__":
    main()
