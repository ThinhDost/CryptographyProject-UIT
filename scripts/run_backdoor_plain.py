"""
TV2-02: Backdoor Trojan (Constrain-and-Scale, gamma = 10) from TW Hue on Plain FedAvg.

Honest rounds 1..R-1 let the global model converge; in the attack round(s) TW Hue trains on
50% trigger-poisoned data, scales its update by gamma and skips the F5 clip. Metrics per round
on the untouched test split (624): clean accuracy and ASR (trigger on non-target images).

Cross-check with TV3's real defences on the attack round (no code of TV3 is modified):
  - F10 check_aggregate(sum of deltas, 3)            -> would the aggregate norm pass?
  - F12 ValidationGate(reference=round R-1, heldout)  -> ADMIT / REJECT of the backdoored model

Outputs:
  evidence/d7_robustness_poisoning/tv2_backdoor_plain_fedavg.json
  models/scenarios/plain_reference_round{R-1}.npy, plain_backdoor_round{R}.npy  (float32, 44,400)

Run:  python scripts/run_backdoor_plain.py [--rounds 10] [--attack-rounds 10] [--gamma 10]
"""

import argparse
import json
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.attacks.backdoor_trojan import MaliciousHospitalClient, evaluate_backdoor
from src.common.config import CONSTRAIN_AND_SCALE_GAMMA
from src.federation.baseline.plain_fedavg import PlainFedAvgStrategy
from src.federation.client import HospitalClient
from src.ml.datasets.heldout_builder import DEFAULT_OUTPUT as HELDOUT_PATH, write_heldout
from src.ml.datasets.medmnist_loader import HospitalCohortManager, MedMNISTDatasetManager
from src.ml.models.toy_cnn import ToyCNN
from src.ml.tv2_config import DatasetConfig

MALICIOUS_ID = "hospital_hue"


def _commit() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=PROJECT_ROOT, text=True).strip()
    except Exception:
        return "unknown"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    parser.add_argument("--rounds", type=int, default=10)
    parser.add_argument("--attack-rounds", type=int, nargs="+", default=[10])
    parser.add_argument("--gamma", type=float, default=CONSTRAIN_AND_SCALE_GAMMA)
    parser.add_argument("--poison-fraction", type=float, default=0.5)
    parser.add_argument("--seed", type=int, default=DatasetConfig.DEFAULT_SEED)
    args = parser.parse_args()

    manager = MedMNISTDatasetManager()
    manager.download_and_load()
    cohort = HospitalCohortManager(manager, seed=args.seed)
    cohort.partition_cohort()
    test_loader = cohort.get_test_dataloader()

    torch.manual_seed(args.seed)
    honest = {h: HospitalClient(h, cohort.partitions[h]) for h in DatasetConfig.HOSPITAL_IDS}
    attacker = MaliciousHospitalClient(MALICIOUS_ID, cohort.partitions[MALICIOUS_ID],
                                       gamma=args.gamma, poison_fraction=args.poison_fraction, seed=args.seed)
    strategy = PlainFedAvgStrategy(test_loader=test_loader)
    global_w = ToyCNN().get_flattened_parameters().detach().clone()
    eval_model = ToyCNN()

    rounds, checkpoints = [], {}
    attack_detail = {}
    for r in range(1, args.rounds + 1):
        t0 = time.perf_counter()
        updates, deltas, norms = [], {}, {}
        for h, client in honest.items():
            active = attacker if (h == MALICIOUS_ID and r in args.attack_rounds) else client
            params, delta, metrics = active.fit(global_w)
            updates.append((params, active.num_samples))
            deltas[h], norms[h] = delta, round(metrics["update_l2_norm"], 4)
        checkpoints[r - 1] = global_w.clone()
        global_w = strategy.aggregate(updates)
        eval_model.set_flattened_parameters(global_w)
        res = evaluate_backdoor(eval_model, test_loader)
        rounds.append({
            "round_id": r,
            "attack_active": r in args.attack_rounds,
            "test_clean_acc": round(res["clean_acc"], 2),
            "test_asr": round(res["asr"], 2),
            "update_l2_norms": norms,
            "duration_s": round(time.perf_counter() - t0, 2),
        })
        if r in args.attack_rounds:
            attack_detail[r] = sum(deltas.values()).numpy().astype(np.float32)
        print(f"[Round {r:02d}] attack={r in args.attack_rounds!s:5} clean={res['clean_acc']:.2f}% "
              f"ASR={res['asr']:.2f}% norms={norms}", flush=True)
    checkpoints[args.rounds] = global_w.clone()

    # Checkpoints for TV3 (reference = model before the last attack round, candidate = after it)
    last_attack = max(args.attack_rounds)
    out_dir = PROJECT_ROOT / "models" / "scenarios"
    out_dir.mkdir(parents=True, exist_ok=True)
    ref_path = out_dir / f"plain_reference_round{last_attack - 1:02d}.npy"
    cand_path = out_dir / f"plain_backdoor_round{last_attack:02d}.npy"
    reference = checkpoints[last_attack - 1].numpy().astype(np.float32)
    candidate = checkpoints[last_attack].numpy().astype(np.float32)
    np.save(ref_path, reference)
    np.save(cand_path, candidate)

    # Cross-verification against TV3's real F10 / F12 code
    from src.robustness.evaluation_harness import ValidationGate, load_heldout
    from src.robustness.validation_gate import check_aggregate

    if not HELDOUT_PATH.exists():
        write_heldout()
    clean_loader, trigger_loader = load_heldout(HELDOUT_PATH)
    f10_ok, f10_norm, f10_bound = check_aggregate(attack_detail[last_attack], 3)
    f12_ok, f12_metrics = ValidationGate(reference, clean_loader, trigger_loader)(candidate)
    _, honest_ref_metrics = ValidationGate(reference, clean_loader, trigger_loader)(reference)

    final = rounds[-1]
    report = {
        "corpus": "D7_robustness_poisoning",
        "event": "Backdoor_Trojan_Constrain_and_Scale_Plain_FedAvg",
        "scenario": "3 (no robustness) on Plain FedAvg; SecAgg+ variant measured by the golden-scenario driver",
        "data_source": "real",
        "commit_hash": _commit(),
        "attacker": MALICIOUS_ID,
        "attack": {
            "trigger": "3x3 white patch at [25:28, 25:28]",
            "target_label": 0,
            "poison_fraction": args.poison_fraction,
            "poison_stats": attacker.poison_stats,
            "gamma": args.gamma,
            "attack_rounds": args.attack_rounds,
            "l2_clip_applied_by_attacker": False,
        },
        "evaluation_set": "medmnist test split (624), ASR over 390 non-target images",
        "rounds": rounds,
        "final_test_clean_acc": final["test_clean_acc"],
        "final_test_asr": final["test_asr"],
        "pre_attack_test_asr": next((x["test_asr"] for x in rounds if x["round_id"] == last_attack - 1), None),
        "acceptance": {
            "asr_ge_90": final["test_asr"] >= 90.0,
            "clean_acc_ge_82": final["test_clean_acc"] >= 82.0,
        },
        "cross_check_tv3": {
            "F10_check_aggregate": {"passed": bool(f10_ok), "norm": round(float(f10_norm), 4),
                                    "bound": float(f10_bound), "contributors": 3},
            "F12_validation_gate_backdoored": f12_metrics,
            "F12_validation_gate_reference_self": honest_ref_metrics,
            "heldout_file": str(HELDOUT_PATH.relative_to(PROJECT_ROOT)),
        },
        "checkpoints": {
            "reference": str(ref_path.relative_to(PROJECT_ROOT)),
            "backdoored": str(cand_path.relative_to(PROJECT_ROOT)),
            "format": "float32 (44400,) ToyCNN parameter order",
        },
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }
    out = PROJECT_ROOT / "evidence" / "d7_robustness_poisoning" / "tv2_backdoor_plain_fedavg.json"
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print("=" * 78)
    print(f"Final: clean acc {final['test_clean_acc']:.2f}% | ASR {final['test_asr']:.2f}% "
          f"(before attack {report['pre_attack_test_asr']}%)")
    print(f"F10 check_aggregate: passed={f10_ok} norm={f10_norm:.2f} bound={f10_bound}")
    print(f"F12 gate: {f12_metrics['decision']} (heldout ASR {f12_metrics['asr']:.3f}, clean {f12_metrics['clean_accuracy']:.3f})")
    print(f"Evidence -> {out.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
