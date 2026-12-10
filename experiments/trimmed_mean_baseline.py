"""
TV2-06: Coordinate-wise Trimmed Mean vs FedAvg on PLAIN FL under the same backdoor
(TW Hue, trigger 3x3, gamma = 10, attack in round 10). Answers the jury question
"why not Trimmed Mean / Median instead of F5 + F10 + F12?" with measurements:
  - its clean-accuracy cost on non-IID hospitals without attack,
  - whether it stops the scaled backdoor,
  - and the fact that it needs every Delta_i in the clear (incompatible with SecAgg+).

Output: evidence/ablation/tv2_trimmed_mean_baseline.json
    python experiments/trimmed_mean_baseline.py
"""

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.ml.datasets.medmnist_loader import HospitalCohortManager, MedMNISTDatasetManager
from src.ml.secure_fl_driver import ScenarioConfig, SecureFLDriver, _commit


def main() -> None:
    manager = MedMNISTDatasetManager()
    manager.download_and_load()
    cohort = HospitalCohortManager(manager)
    cohort.partition_cohort()

    runs = {
        "fedavg_clean": ScenarioConfig("plain_mean_clean", secagg=False),
        "fedavg_backdoor": ScenarioConfig("plain_mean_backdoor", secagg=False, attack_rounds=[10]),
        "trimmed_mean_clean": ScenarioConfig("plain_trimmed_clean", secagg=False, aggregator="trimmed_mean"),
        "trimmed_mean_backdoor": ScenarioConfig("plain_trimmed_backdoor", secagg=False, aggregator="trimmed_mean",
                                                attack_rounds=[10]),
    }
    rows = {}
    for key, cfg in runs.items():
        rep = SecureFLDriver(cfg, cohort=cohort).run(verbose=False)
        rows[key] = {
            "final_test_clean_acc": rep["final_test_clean_acc"],
            "final_test_asr": rep["final_test_asr"],
            "clean_acc_per_round": [r["test_clean_acc"] for r in rep["rounds"]],
            "asr_per_round": [r["test_asr"] for r in rep["rounds"]],
        }
        print(key, rows[key]["final_test_clean_acc"], rows[key]["final_test_asr"], flush=True)

    out = PROJECT_ROOT / "evidence" / "ablation" / "tv2_trimmed_mean_baseline.json"
    out.write_text(json.dumps({
        "corpus": "D7_robustness_poisoning",
        "event": "TrimmedMean_vs_FedAvg_Plain_FL",
        "data_source": "real",
        "commit_hash": _commit(),
        "aggregator": "coordinate-wise trimmed mean, beta=0.2 -> k=1 of n=3 (= coordinate-wise median)",
        "requires_individual_updates": True,
        "compatible_with_secagg": False,
        "results": rows,
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }, indent=2), encoding="utf-8")
    print(f"-> {out.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
