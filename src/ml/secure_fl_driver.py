"""
In-process driver for one Federated Learning run with the team's real protocol code
(decision #1, 07/12/2026: experiments run in one process, Flower is used for the network path).

Per round r (flows F2 -> F14), every step calls the module of the member who owns it:

  F2   server.start_round(r) -> RoundManifest; sign_manifest(ML-DSA-65)              TV1 / TV3
  F3   each hospital verify_manifest(...) before training                               TV3 API, TV2 client
  F4   local SGD (HospitalClient / MaliciousHospitalClient)                             TV2
  F5   clip_l2(Delta_i) on HONEST hospitals only (an attacker controls its own code)    TV3
  F6   SecAggMasker.compute_masked_vector(Delta_i, cohort)                              TV1
  F7   server.receive_masked_update(y_i)  (server never sees Delta_i)                   TV1
  F8/9 begin_unmasking(); each live hospital submits the one share it holds per owner  TV1
  F10  check_aggregate(sum, |U|) inside perform_secure_aggregation                      TV3 via TV1
  F11  candidate = w_t + sum / |U|
  F12  ValidationGate(reference = committed model, heldout.npz)                         TV3
  F13  sign_release + accept_release into each hospital's SQLite (anti-rollback)        TV3
  F14  zeroize round secrets                                                            TV1

Defences can be switched off for the ablation scenarios. Switching F10 off is done by
replacing ``check_aggregate`` in the server module for the duration of the run only
(TV1/TV3 source files are not modified).

Update rule (all scenarios, so they are comparable): w_{t+1} = w_t + (1/|U|) * sum_i Delta_i.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
import time
from contextlib import ExitStack, nullcontext
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional
from unittest import mock

import numpy as np
import torch

from src.attacks.backdoor_trojan import MaliciousHospitalClient, evaluate_backdoor
from src.common.config import CONSTRAIN_AND_SCALE_GAMMA, HOSPITAL_CLIENTS
from src.crypto.pairwise_masking import SecAggMasker
from src.federation.client import HospitalClient
from src.federation.server import SecAggServer
from src.ml.datasets.heldout_builder import DEFAULT_OUTPUT as HELDOUT_PATH, write_heldout
from src.ml.datasets.medmnist_loader import HospitalCohortManager, MedMNISTDatasetManager
from src.ml.models.toy_cnn import ToyCNN
from src.ml.tv2_config import PROJECT_ROOT, DatasetConfig, TrainingConfig

CLIENT_INDEX: Dict[str, int] = {info["id"]: i for i, info in enumerate(HOSPITAL_CLIENTS.values(), start=1)}
INDEX_CLIENT: Dict[int, str] = {i: cid for cid, i in CLIENT_INDEX.items()}
ATTACKER = "hospital_hue"
DROPOUT_MODES = ("none", "after_upload", "before_upload")


@dataclass
class ScenarioConfig:
    name: str
    secagg: bool = True
    l2_clip: bool = False          # F5 on honest clients
    norm_check: bool = False       # F10
    validation_gate: bool = False  # F12
    pqc: bool = False              # F2/F3/F13
    attack_rounds: List[int] = field(default_factory=list)
    dropout_round: Optional[int] = None
    dropout_mode: str = "none"
    rounds: int = 10
    local_epochs: int = TrainingConfig.LOCAL_EPOCHS
    gamma: float = CONSTRAIN_AND_SCALE_GAMMA
    seed: int = DatasetConfig.DEFAULT_SEED
    aggregator: str = "mean"       # "mean" | "trimmed_mean" (plain FL only: needs each Delta_i)

    def __post_init__(self) -> None:
        if self.dropout_mode not in DROPOUT_MODES:
            raise ValueError(f"dropout_mode must be one of {DROPOUT_MODES}")
        if self.aggregator not in ("mean", "trimmed_mean"):
            raise ValueError("aggregator must be 'mean' or 'trimmed_mean'")
        if self.aggregator != "mean" and self.secagg:
            raise ValueError("robust aggregators need individual updates and cannot run under SecAgg+")
        if self.pqc and not self.secagg:
            raise ValueError("PQC control plane is wired through the SecAgg+ server")


GOLDEN_SCENARIOS: Dict[int, ScenarioConfig] = {
    1: ScenarioConfig("S1_plain_fl", secagg=False),
    2: ScenarioConfig("S2_secagg_dropout", secagg=True, dropout_round=10, dropout_mode="after_upload"),
    3: ScenarioConfig("S3_secagg_backdoor_no_defence", secagg=True, attack_rounds=[10]),
    4: ScenarioConfig("S4_full_architecture", secagg=True, l2_clip=True, norm_check=True,
                      validation_gate=True, pqc=True, attack_rounds=[10]),
}


def _commit() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=PROJECT_ROOT, text=True).strip()
    except Exception:
        return "unknown"


def _sha(arr: np.ndarray) -> str:
    return hashlib.sha256(arr.astype(np.float32).tobytes()).hexdigest()


class SecureFLDriver:
    """Runs one scenario end-to-end and returns a JSON-serialisable report."""

    def __init__(self, cfg: ScenarioConfig, run_dir: Optional[Path] = None,
                 cohort: Optional[HospitalCohortManager] = None):
        self.cfg = cfg
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        self.run_dir = run_dir or PROJECT_ROOT / "checkpoint" / "tv2-runs" / f"{cfg.name}-{stamp}"
        self.run_dir.mkdir(parents=True, exist_ok=True)

        if cohort is None:
            manager = MedMNISTDatasetManager()
            manager.download_and_load()
            cohort = HospitalCohortManager(manager, seed=cfg.seed)
            cohort.partition_cohort()
        self.cohort = cohort
        self.test_loader = cohort.get_test_dataloader()

        # Same initial model and same training RNG stream in every scenario, independent of
        # which (malicious) clients are constructed, so scenarios differ only by their switches.
        torch.manual_seed(cfg.seed)
        initial = ToyCNN().get_flattened_parameters().detach().numpy().astype(np.float32)
        self.honest = {cid: HospitalClient(cid, cohort.partitions[cid]) for cid in CLIENT_INDEX}
        self.attacker = (MaliciousHospitalClient(ATTACKER, cohort.partitions[ATTACKER], gamma=cfg.gamma, seed=cfg.seed)
                         if cfg.attack_rounds else None)
        torch.manual_seed(cfg.seed + 1)
        self.server = SecAggServer(initial.copy())
        self.global_plain = initial.astype(np.float64).copy()  # used when secagg is off
        self.eval_model = ToyCNN()

        self.gate_loaders = None
        if cfg.validation_gate:
            from src.robustness.evaluation_harness import load_heldout
            if not HELDOUT_PATH.exists():
                write_heldout()
            self.gate_loaders = load_heldout(HELDOUT_PATH)

        self.pk = self.sk = None
        self.client_versions: Dict[int, int] = {i: self.server.version_monotonic for i in INDEX_CLIENT}
        if cfg.pqc:
            from src.pqc.mldsa_signer import MLDSASigner
            self.pk, self.sk, _ = MLDSASigner().generate_keypair()

    # ------------------------------------------------------------------ helpers
    def current_model(self) -> np.ndarray:
        return self.server.get_global_model() if self.cfg.secagg else self.global_plain.astype(np.float32)

    def _evaluate(self, weights: np.ndarray) -> Dict[str, float]:
        self.eval_model.set_flattened_parameters(torch.from_numpy(weights.astype(np.float32).copy()))
        return evaluate_backdoor(self.eval_model, self.test_loader)

    def _client_for(self, cid: str, round_id: int) -> HospitalClient:
        if self.attacker is not None and cid == ATTACKER and round_id in self.cfg.attack_rounds:
            return self.attacker
        return self.honest[cid]

    def _gate(self):
        from src.robustness.evaluation_harness import ValidationGate
        clean, trigger = self.gate_loaders
        return ValidationGate(self.current_model(), clean, trigger)

    # ------------------------------------------------------------------ one round
    def run_round(self, r: int) -> Dict[str, Any]:
        cfg = self.cfg
        rec: Dict[str, Any] = {"round_id": r, "attack_active": r in cfg.attack_rounds}
        t0 = time.perf_counter()
        w_t = self.current_model()
        dropout_now = cfg.dropout_mode if cfg.dropout_round == r else "none"

        # F2 / F3
        manifest = sig = None
        if cfg.secagg:
            manifest = self.server.start_round(r)
            if cfg.pqc:
                from src.pqc.provenance import sign_manifest, verify_manifest
                sig = sign_manifest(manifest, self.sk)
                verdicts = {i: verify_manifest(manifest, sig, w_t.tobytes(), self.pk, r, self.client_versions[i])
                            for i in INDEX_CLIENT}
                rec["F3_manifest_verified"] = verdicts
                if not all(verdicts.values()):
                    raise RuntimeError(f"F3 failed in round {r}: {verdicts}")

        # Fresh X25519 keys + self seeds every round (ShareKeys)
        maskers = {i: SecAggMasker(client_idx=i) for i in INDEX_CLIENT} if cfg.secagg else {}
        if maskers:
            pks = {i: m.pk_bytes for i, m in maskers.items()}
            for m in maskers.values():
                m.establish_pairwise_seeds(pks)
            # ShareKeys, peer-to-peer: hospital j keeps share x=j of every owner's b_i and s_ik.
            # Each secret is split exactly once (one polynomial per secret).
            held_self = {j: {} for j in INDEX_CLIENT}
            held_pair = {j: {} for j in INDEX_CLIENT}
            for owner, m in maskers.items():
                for share in m.generate_self_seed_shares():
                    held_self[share.x][owner] = share
                for k in INDEX_CLIENT:
                    if k != owner:
                        for share in m.generate_pairwise_seed_shares(k):
                            held_pair[share.x][(owner, k)] = share

        # F4 / F5 / F6 / F7
        deltas: Dict[int, np.ndarray] = {}
        norms: Dict[str, Dict[str, float]] = {}
        uploaded: List[int] = []
        cohort = sorted(INDEX_CLIENT)
        for i, cid in INDEX_CLIENT.items():
            if dropout_now == "before_upload" and cid == ATTACKER:
                continue
            client = self._client_for(cid, r)
            _, delta_t, metrics = client.fit(torch.from_numpy(w_t.copy()), epochs=cfg.local_epochs)
            delta = delta_t.detach().cpu().numpy().astype(np.float32)
            raw_norm = float(np.linalg.norm(delta.astype(np.float64)))
            malicious = bool(metrics.get("malicious", False))
            if cfg.l2_clip and not malicious:
                from src.robustness.l2_clipping import clip_l2
                delta = clip_l2(delta)
            norms[cid] = {"raw": round(raw_norm, 4),
                          "sent": round(float(np.linalg.norm(delta.astype(np.float64))), 4),
                          "malicious": malicious}
            deltas[i] = delta
            if cfg.secagg:
                y = maskers[i].compute_masked_vector(delta, cohort)
                self.server.receive_masked_update(i, y, float(np.linalg.norm(delta)), cohort)
            uploaded.append(i)
        rec["update_norms"] = norms

        if dropout_now != "none":
            rec["dropout"] = {"client": ATTACKER, "mode": dropout_now}

        if cfg.secagg:
            result = self._secure_aggregate(dropout_now, held_self, held_pair, deltas, rec)
        else:
            result = self._plain_aggregate(deltas, rec)

        candidate = result.get("candidate")
        decision = "REJECT_F10" if result.get("f10_rejected") else "NO_CANDIDATE"
        if candidate is not None:
            decision = self._admit(r, candidate, result["contributors"], rec)
        rec["decision"] = decision

        if cfg.secagg:
            self.server.zeroize_round_secrets()
            for m in maskers.values():
                m.zeroize()

        committed = self.current_model()
        rec["committed_model_sha256"] = _sha(committed)
        rec["version_monotonic"] = self.server.version_monotonic if cfg.secagg else None
        ev = self._evaluate(committed)
        rec["test_clean_acc"] = round(ev["clean_acc"], 2)
        rec["test_asr"] = round(ev["asr"], 2)
        rec["duration_s"] = round(time.perf_counter() - t0, 2)
        return rec

    def _plain_aggregate(self, deltas: Dict[int, np.ndarray], rec: Dict[str, Any]) -> Dict[str, Any]:
        contributors = sorted(deltas)
        if self.cfg.aggregator == "trimmed_mean":
            from src.ml.aggregators import trimmed_mean
            total = trimmed_mean([deltas[i] for i in contributors]) * len(contributors)
        else:
            total = sum(d.astype(np.float64) for d in deltas.values())
        if self.cfg.norm_check:
            from src.robustness.validation_gate import check_aggregate
            ok, norm, bound = check_aggregate(total, len(contributors))
            rec["F10"] = {"passed": ok, "norm": round(norm, 4), "bound": bound}
            if not ok:
                return {"candidate": None, "contributors": contributors, "f10_rejected": True}
        return {"candidate": self.global_plain + total / len(contributors), "contributors": contributors}

    def _secure_aggregate(self, dropout_now, held_self, held_pair, deltas, rec) -> Dict[str, Any]:
        if dropout_now in ("after_upload", "before_upload"):
            self.server.report_client_dropout(CLIENT_INDEX[ATTACKER])
        try:
            live = self.server.begin_unmasking()
        except RuntimeError as exc:
            rec["F9"] = {"error": str(exc)}
            return {"candidate": None, "contributors": []}
        contributors = sorted(i for i, c in self.server.clients.items() if c.masked_vector is not None)
        dropped_before = sorted(i for i in INDEX_CLIENT if i not in contributors)
        submit_errors = []
        for j in live:
            self_shares = {owner: held_self[j][owner] for owner in contributors}
            pair_shares = {(owner, k): held_pair[j][(owner, k)] for owner in contributors for k in dropped_before}
            try:
                self.server.submit_unmasking_shares(j, self_seed_shares=self_shares,
                                                    pairwise_seed_shares=pair_shares or None)
            except ValueError as exc:
                submit_errors.append(f"hospital {j}: {exc}")

        patch = (nullcontext() if self.cfg.norm_check else
                 mock.patch("src.federation.server.check_aggregate",
                            lambda total, n: (True, float(np.linalg.norm(total)), float("inf"))))
        with patch:
            result = self.server.perform_secure_aggregation()

        reference = sum(deltas[i].astype(np.float64) for i in contributors) if contributors else None
        d3 = self.server.get_round_evidence(result, reference_aggregate=reference if result.success else None)
        d3["F10_enabled"] = self.cfg.norm_check
        if submit_errors:
            d3["share_submission_errors"] = submit_errors
        rec["D3"] = d3
        if not result.success:
            f10 = self.cfg.norm_check and result.aggregate_norm > 0 and result.norm_check_passed is False \
                and (result.error_message or "").startswith("Aggregate norm")
            return {"candidate": None, "contributors": contributors, "f10_rejected": f10}
        return {"candidate": result.candidate_model, "contributors": contributors}

    def _admit(self, r: int, candidate: np.ndarray, contributors: List[int], rec: Dict[str, Any]) -> str:
        cfg = self.cfg
        if not cfg.secagg:
            if cfg.validation_gate:
                passed, metrics = self._gate()(candidate.astype(np.float32))
                rec["F12"] = metrics
                if not passed:
                    return "REJECT_F12"
            self.global_plain = candidate.astype(np.float64)
            return "ADMIT"

        if cfg.validation_gate:
            passed, metrics = self.server.validate_and_maybe_commit(candidate, self._gate())
            rec["F12"] = {k: v for k, v in metrics.items() if not k.endswith("_hash")}
            if not passed:
                return "REJECT_F12"
        else:
            self.server.commit_candidate(candidate)

        if cfg.pqc:
            from src.pqc.provenance import accept_release, sign_release
            model_bytes = self.server.get_global_model().tobytes()
            env = sign_release(model_bytes, r, self.server.version_monotonic, contributors, self.sk)
            accepted = {}
            for i, cid in INDEX_CLIENT.items():
                v = accept_release(self.run_dir / f"{cid}_release.sqlite", env, model_bytes, self.pk)
                self.client_versions[i] = v
                accepted[cid] = v
            rec["F13_release"] = {"version": self.server.version_monotonic, "accepted_by": accepted}
        return "ADMIT"

    # ------------------------------------------------------------------ full run
    def run(self, verbose: bool = True) -> Dict[str, Any]:
        cfg = self.cfg
        rounds, models = [], {0: self.current_model().copy()}
        init = self._evaluate(models[0])
        for r in range(1, cfg.rounds + 1):
            rec = self.run_round(r)
            models[r] = self.current_model().copy()
            rounds.append(rec)
            if verbose:
                print(f"[{cfg.name} r{r:02d}] {rec['decision']:<12} clean={rec['test_clean_acc']:.2f}% "
                      f"ASR={rec['test_asr']:.2f}% norms={ {k: v['sent'] for k, v in rec['update_norms'].items()} }",
                      flush=True)
        return {
            "scenario": cfg.name,
            "config": asdict(cfg),
            "data_source": "real",
            "commit_hash": _commit(),
            "evaluation_set": "medmnist test split (624); ASR over 390 non-target images",
            "initial_test_clean_acc": round(init["clean_acc"], 2),
            "rounds": rounds,
            "final_test_clean_acc": rounds[-1]["test_clean_acc"],
            "final_test_asr": rounds[-1]["test_asr"],
            "rejections": {
                "F10": sum(1 for x in rounds if x["decision"] == "REJECT_F10"),
                "F12": sum(1 for x in rounds if x["decision"] == "REJECT_F12"),
                "aborted": sum(1 for x in rounds if x["decision"] == "NO_CANDIDATE"),
            },
            "_models": models,
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }


def save_report(report: Dict[str, Any], scenario_id: int) -> Dict[str, str]:
    """Write evidence JSON + checkpoints; returns the written paths."""
    models = report.pop("_models")
    out_models = PROJECT_ROOT / "models" / "scenarios"
    out_models.mkdir(parents=True, exist_ok=True)
    last = max(models)
    paths = {
        "final": out_models / f"scenario{scenario_id}.npy",
        "pre_final": out_models / f"scenario{scenario_id}_round{last - 1:02d}.npy",
    }
    np.save(paths["final"], models[last].astype(np.float32))
    np.save(paths["pre_final"], models[last - 1].astype(np.float32))
    report["checkpoints"] = {k: str(v.relative_to(PROJECT_ROOT)) for k, v in paths.items()}
    report["checkpoint_sha256"] = {k: _sha(models[m]) for k, m in (("final", last), ("pre_final", last - 1))}
    ev = PROJECT_ROOT / "evidence" / "ablation" / f"tv2_scenario{scenario_id}.json"
    ev.parent.mkdir(parents=True, exist_ok=True)
    ev.write_text(json.dumps(report, indent=2, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)),
                  encoding="utf-8")
    return {"evidence": str(ev.relative_to(PROJECT_ROOT)), **report["checkpoints"]}
