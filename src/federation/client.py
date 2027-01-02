"""
Hospital Client implementation for Federated Learning on MedMNIST.
Wraps local SGD training, parameter serialization, and gradient updates.
"""

import time
from typing import Dict, Any, Tuple
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from src.ml.tv2_config import TrainingConfig, ModelConfig
from src.ml.models.toy_cnn import ToyCNN
from src.ml.datasets.medmnist_loader import HospitalPartition


class HospitalClient:
    """
    Federated Learning Client representing one hospital node.
    Trains ToyCNN locally using SGD on its non-IID PneumoniaMNIST partition.
    """

    def __init__(
        self,
        client_id: str,
        partition: HospitalPartition,
        device: str = "cpu"
    ):
        self.client_id = client_id
        self.partition = partition
        self.device = torch.device(device)
        self.model = ToyCNN(num_classes=ModelConfig.NUM_CLASSES).to(self.device)
        self.criterion = nn.CrossEntropyLoss()

    @property
    def num_samples(self) -> int:
        return self.partition.num_samples

    def get_parameters(self) -> torch.Tensor:
        """Returns 1D flattened float32 parameter vector of length 44,400."""
        return self.model.get_flattened_parameters().detach().clone()

    def set_parameters(self, flat_parameters: torch.Tensor) -> None:
        """Loads 1D flattened float32 parameter vector into model."""
        self.model.set_flattened_parameters(flat_parameters)

    def _train_loader(self, batch_size: int) -> DataLoader:
        """Local training data (F4). Subclasses (e.g. the backdoor client) override this."""
        return self.partition.get_dataloader(batch_size=batch_size, shuffle=True)

    def fit(
        self,
        global_parameters: torch.Tensor,
        epochs: int = TrainingConfig.LOCAL_EPOCHS,
        batch_size: int = TrainingConfig.BATCH_SIZE,
        learning_rate: float = TrainingConfig.LEARNING_RATE,
        momentum: float = TrainingConfig.MOMENTUM,
    ) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, Any]]:
        """
        Executes local SGD training starting from the global model parameters.
        Returns:
            - updated_parameters: flattened tensor w_i^{(t+1)}
            - delta_update: flattened tensor Delta_i = w_i^{(t+1)} - w_t
            - fit_metrics: dictionary containing loss, local accuracy, update L2 norm, and duration.
        """
        start_time = time.perf_counter()
        
        # Load global model weights
        initial_params = global_parameters.detach().clone().to(self.device)
        self.set_parameters(initial_params)
        
        self.model.train()
        optimizer = torch.optim.SGD(
            self.model.parameters(),
            lr=learning_rate,
            momentum=momentum,
            weight_decay=TrainingConfig.WEIGHT_DECAY
        )

        dataloader = self._train_loader(batch_size)
        total_loss = 0.0
        correct = 0
        total_samples = 0

        for _ in range(epochs):
            for images, labels in dataloader:
                images = images.to(self.device)
                labels = labels.squeeze().long().to(self.device)
                if labels.dim() == 0:
                    labels = labels.unsqueeze(0)
                optimizer.zero_grad()
                logits = self.model(images)
                loss = self.criterion(logits, labels)
                loss.backward()
                optimizer.step()

                total_loss += loss.item() * len(labels)
                preds = logits.argmax(dim=1)
                correct += (preds == labels).sum().item()
                total_samples += len(labels)

        avg_loss = total_loss / max(1, total_samples)
        accuracy = (correct / max(1, total_samples)) * 100.0

        updated_params = self.get_parameters()
        delta = updated_params - initial_params
        l2_norm = torch.norm(delta, p=2).item()
        duration = time.perf_counter() - start_time

        metrics = {
            "client_id": self.client_id,
            "samples": self.num_samples,
            "train_loss": avg_loss,
            "train_acc": accuracy,
            "update_l2_norm": l2_norm,
            "payload_bytes": ModelConfig.PAYLOAD_BYTES,
            "duration_s": duration,
        }

        return updated_params, delta, metrics

    def evaluate(self, dataloader: DataLoader) -> Tuple[float, float]:
        """Evaluates current model parameters on a given DataLoader."""
        self.model.eval()
        total_loss = 0.0
        correct = 0
        total = 0

        with torch.no_grad():
            for images, labels in dataloader:
                images = images.to(self.device)
                labels = labels.squeeze().long().to(self.device)
                if labels.dim() == 0:
                    labels = labels.unsqueeze(0)
                logits = self.model(images)
                loss = self.criterion(logits, labels)
                total_loss += loss.item() * len(labels)
                preds = logits.argmax(dim=1)
                correct += (preds == labels).sum().item()
                total += len(labels)

        avg_loss = total_loss / max(1, total)
        acc = (correct / max(1, total)) * 100.0
        return avg_loss, acc


# =============================================================================
# SecAgg+ client session (F6/F7/F9 on the hospital side) and Flower wrapper.
# =============================================================================

import hashlib
import json
import os
from typing import Callable, List, Optional, Sequence

import numpy as np
from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from cryptography.hazmat.primitives.kdf.hkdf import HKDF

from src.common.config import INITIAL_SYSTEM_VERSION, NUM_CLIENTS_N
from src.crypto.pairwise_masking import SecAggMasker, compute_ecdh_shared_secret
from src.crypto.shamir_math import ShamirShare


def _envelope_key(shared_secret: bytes, round_id: int, sender: int, receiver: int) -> bytes:
    """AES-256-GCM key for one directed share envelope: HKDF-SHA256(ECDH, info=round|i|j)."""
    info = f"SecAggPlus:ShareEnvelope:{round_id}:{sender}->{receiver}".encode()
    return HKDF(algorithm=hashes.SHA256(), length=32, salt=None, info=info).derive(shared_secret)


class SecAggClientSession:
    """
    Hospital-side state for one SecAgg+ round (Bonawitz et al. CCS 2017; Bell et al. CCS 2020).

      1. AdvertiseKeys   new X25519 key pair + self seed b_i                         -> pk_i
      2. ShareKeys       split b_i and every s_ij with Shamir (t=2, n=3); peer j gets
                         share x=j inside an AES-GCM envelope keyed by ECDH(i, j)      -> {j: c_ij}
      3. Receive         decrypt the envelopes addressed to me; keep one share per secret
      4. MaskedInput     y_i = Delta_i + PRG(b_i) + sum_{j>i} PRG(s_ij) - sum_{j<i} PRG(s_ji)
      5. Unmasking       reveal my share of b_o for every contributor o, and my share of
                         s_ok only for contributors o that masked with a client k which dropped
                         before upload. Never both for the same owner (TV1 server rule).
    The server only relays opaque envelopes, so it holds no share before step 5.
    """

    def __init__(self, client_idx: int, round_id: int):
        self.client_idx = client_idx
        self.round_id = round_id
        self.masker = SecAggMasker(client_idx=client_idx)
        self.peer_pks: Dict[int, bytes] = {}
        self.held_self: Dict[int, ShamirShare] = {}             # owner -> my share of b_owner
        self.held_pair: Dict[Tuple[int, int], ShamirShare] = {}  # (owner, k) -> my share of s_owner,k
        self._unmasked: bool = False

    @property
    def public_key(self) -> bytes:
        return self.masker.pk_bytes

    def share_keys(self, peer_public_keys: Dict[int, bytes]) -> Dict[int, bytes]:
        if set(peer_public_keys) != set(range(1, NUM_CLIENTS_N + 1)):
            raise ValueError("ShareKeys needs the public key of every hospital in the cohort")
        if peer_public_keys[self.client_idx] != self.public_key:
            raise ValueError("Server relayed a public key for me that is not mine")
        self.peer_pks = dict(peer_public_keys)
        self.masker.establish_pairwise_seeds(self.peer_pks)
        self_shares = {s.x: s for s in self.masker.generate_self_seed_shares()}
        pair_shares = {k: {s.x: s for s in self.masker.generate_pairwise_seed_shares(k)}
                       for k in self.peer_pks if k != self.client_idx}
        envelopes: Dict[int, bytes] = {}
        for j in self.peer_pks:
            payload = {"owner": self.client_idx, "round_id": self.round_id,
                       "b": [self_shares[j].x, self_shares[j].y],
                       "s": {str(k): [sh[j].x, sh[j].y] for k, sh in pair_shares.items()}}
            if j == self.client_idx:
                self._store(payload)
                continue
            key = _envelope_key(compute_ecdh_shared_secret(self.masker.sk, self.peer_pks[j]),
                                self.round_id, self.client_idx, j)
            nonce = os.urandom(12)
            aad = f"{self.round_id}|{self.client_idx}|{j}".encode()
            envelopes[j] = nonce + AESGCM(key).encrypt(nonce, json.dumps(payload).encode(), aad)
        return envelopes

    def receive_envelopes(self, envelopes: Dict[int, bytes]) -> None:
        """Decrypt envelopes c_{o->me}. Raises on tampering, replay from another round or misrouting."""
        for owner, blob in envelopes.items():
            if owner == self.client_idx:
                continue
            key = _envelope_key(compute_ecdh_shared_secret(self.masker.sk, self.peer_pks[owner]),
                                self.round_id, owner, self.client_idx)
            aad = f"{self.round_id}|{owner}|{self.client_idx}".encode()
            payload = json.loads(AESGCM(key).decrypt(blob[:12], blob[12:], aad))
            if payload["owner"] != owner or payload["round_id"] != self.round_id:
                raise ValueError("Envelope header does not match its sender/round")
            self._store(payload)

    def _store(self, payload: Dict[str, Any]) -> None:
        owner = payload["owner"]
        x, y = payload["b"]
        if x != self.client_idx:
            raise ValueError("Received a share that belongs to another hospital")
        self.held_self[owner] = ShamirShare(x=x, y=y)
        for k, (x, y) in payload["s"].items():
            self.held_pair[(owner, int(k))] = ShamirShare(x=x, y=y)

    def masked_input(self, delta: np.ndarray, cohort: Sequence[int]) -> np.ndarray:
        if len(self.held_self) != len(self.peer_pks):
            raise RuntimeError("Masking before every peer's shares were received")
        return self.masker.compute_masked_vector(delta.astype(np.float32), list(cohort))

    def unmasking_shares(self, contributors: Sequence[int], dropped_before_upload: Sequence[int]
                         ) -> Tuple[Dict[int, ShamirShare], Dict[Tuple[int, int], ShamirShare]]:
        if self._unmasked:
            raise RuntimeError("Unmasking shares were already revealed for this round")
        dropped = set(dropped_before_upload)
        if dropped & set(contributors):
            raise ValueError("A client cannot both contribute and be dropped before upload")
        pair = {(o, k): self.held_pair[(o, k)] for o in contributors for k in dropped}
        owners_with_pair = {o for o, _ in pair}
        selfs = {o: self.held_self[o] for o in contributors if o not in owners_with_pair}
        self._unmasked = True
        return selfs, pair

    def zeroize(self) -> None:
        self.masker.zeroize()
        self.held_self.clear()
        self.held_pair.clear()
        self._unmasked = False


def _shares_to_json(selfs: Dict[int, ShamirShare], pairs: Dict[Tuple[int, int], ShamirShare]) -> Tuple[str, str]:
    return (json.dumps({str(o): {"x": s.x, "y": s.y} for o, s in selfs.items()}),
            json.dumps({f"{o}:{k}": {"x": s.x, "y": s.y} for (o, k), s in pairs.items()}))


try:
    import flwr as fl
    _NumPyClient = fl.client.NumPyClient
except ImportError:  # Flower is optional for the in-process experiments
    fl = None
    _NumPyClient = object


class FlowerHospitalClient(_NumPyClient):
    """
    Flower NumPyClient for one hospital. Every config/metrics value is a Flower Scalar
    (str/int/float/bool/bytes); structured fields travel as JSON strings or hex.

    ``config["stage"]`` selects the SecAgg+ phase so the strategy can run one Flower
    round-trip per phase:
      advertise_keys  -> metrics: client_id, client_idx, pk_hex
      share_keys      config: peer_public_keys_json {idx: hex}
                      -> metrics: envelopes_json {to_idx: hex}
      masked_input    config: round_id, model_hash, clipping_bound, version_monotonic,
                              active_cohort_json, manifest_signature (hex), envelopes_json {from_idx: hex}
                      parameters: [w_t]
                      -> F3 verify, F4 train, F5 clip (honest), F6 mask
                      -> metrics: client_id, masked_vector_hex (uint64 little-endian), delta_norm, masking_cohort_json
      unmask          config: contributors_json, dropped_before_json
                      -> metrics: unmasking_self_seed_shares_json, unmasking_pairwise_seed_shares_json
      release         config: release_envelope_json; parameters: [w_{t+1}]
                      -> F13 accept_release into the hospital's own SQLite (anti-rollback)
    """

    def __init__(self, hospital: HospitalClient, client_idx: int,
                 trusted_public_key: Optional[bytes] = None,
                 release_db: Optional["os.PathLike[str]"] = None,
                 l2_clip: bool = True,
                 attacker: Optional[HospitalClient] = None,
                 attack_rounds: Sequence[int] = (),
                 dropout: Optional[Tuple[int, str]] = None,
                 local_epochs: int = TrainingConfig.LOCAL_EPOCHS):
        self.hospital = hospital
        self.client_idx = client_idx
        self.trusted_public_key = trusted_public_key
        self.release_db = release_db
        self.l2_clip = l2_clip
        self.attacker = attacker
        self.attack_rounds = set(attack_rounds)
        self.dropout = dropout  # (round_id, "before_upload" | "after_upload")
        self.local_epochs = local_epochs
        self.known_version = INITIAL_SYSTEM_VERSION
        self.session: Optional[SecAggClientSession] = None
        self.last_delta: Optional[np.ndarray] = None

    # -- Flower API --------------------------------------------------------------
    def get_parameters(self, config):
        return [self.hospital.get_parameters().numpy().astype(np.float32)]

    def evaluate(self, parameters, config):
        self.hospital.set_parameters(torch.from_numpy(np.asarray(parameters[0], dtype=np.float32)))
        loader = self.hospital.partition.get_dataloader(shuffle=False)
        loss, acc = self.hospital.evaluate(loader)
        return float(loss), self.hospital.num_samples, {"local_acc": float(acc)}

    def fit(self, parameters, config):
        stage = str(config.get("stage", "masked_input"))
        handler = {
            "advertise_keys": self._advertise,
            "share_keys": self._share_keys,
            "masked_input": self._masked_input,
            "unmask": self._unmask,
            "release": self._release,
        }.get(stage)
        if handler is None:
            raise ValueError(f"Unknown SecAgg+ stage {stage!r}")
        return handler(parameters, config)

    # -- stages ------------------------------------------------------------------
    def _empty(self):
        return [np.zeros(0, dtype=np.float32)]

    def _advertise(self, parameters, config):
        round_id = int(config["round_id"])
        if self.session is not None:
            self.session.zeroize()
        self.session = SecAggClientSession(self.client_idx, round_id)
        return self._empty(), 0, {"client_id": self.hospital.client_id, "client_idx": self.client_idx,
                                  "pk_hex": self.session.public_key.hex()}

    def _share_keys(self, parameters, config):
        pks = {int(k): bytes.fromhex(v) for k, v in json.loads(config["peer_public_keys_json"]).items()}
        envelopes = self.session.share_keys(pks)
        return self._empty(), 0, {"client_id": self.hospital.client_id,
                                  "envelopes_json": json.dumps({str(j): c.hex() for j, c in envelopes.items()})}

    def verify_manifest(self, config, model: np.ndarray) -> None:
        """F3: refuse the round unless the ML-DSA-65 manifest matches round, version, C and model hash."""
        if self.trusted_public_key is None:
            return
        from src.federation.server import RoundManifest
        from src.pqc.provenance import verify_manifest
        manifest = RoundManifest(
            round_id=int(config["round_id"]),
            model_hash=str(config["model_hash"]),
            clipping_bound=float(config["clipping_bound"]),
            active_cohort=list(json.loads(config["active_cohort_json"])),
            version_monotonic=int(config["version_monotonic"]),
        )
        ok = verify_manifest(manifest, bytes.fromhex(str(config["manifest_signature"])),
                             model.astype(np.float32).tobytes(), self.trusted_public_key,
                             self.session.round_id, self.known_version)
        if not ok:
            raise PermissionError(f"F3: manifest rejected by {self.hospital.client_id} (round {manifest.round_id})")

    def _masked_input(self, parameters, config):
        round_id = self.session.round_id
        if self.dropout and self.dropout == (round_id, "before_upload"):
            raise ConnectionAbortedError(f"{self.hospital.client_id} dropped before upload")
        w_t = np.asarray(parameters[0], dtype=np.float32)
        self.verify_manifest(config, w_t)
        envs = {int(k): bytes.fromhex(v) for k, v in json.loads(config["envelopes_json"]).items()}
        self.session.receive_envelopes(envs)

        trainer = self.attacker if (self.attacker is not None and round_id in self.attack_rounds) else self.hospital
        _, delta_t, metrics = trainer.fit(torch.from_numpy(w_t.copy()), epochs=self.local_epochs)
        delta = delta_t.detach().cpu().numpy().astype(np.float32)
        malicious = bool(metrics.get("malicious", False))
        if self.l2_clip and not malicious:
            from src.robustness.l2_clipping import clip_l2
            delta = clip_l2(delta)
        self.last_delta = delta
        cohort = sorted(json.loads(config["active_cohort_json"]))
        y = self.session.masked_input(delta, cohort)
        return self._empty(), self.hospital.num_samples, {
            "client_id": self.hospital.client_id,
            "masked_vector_hex": y.astype("<u8").tobytes().hex(),
            "masking_cohort_json": json.dumps(cohort),
            "train_loss": float(metrics["train_loss"]),
        }

    def _unmask(self, parameters, config):
        if self.dropout and self.dropout == (self.session.round_id, "after_upload"):
            raise ConnectionAbortedError(f"{self.hospital.client_id} dropped after upload")
        selfs, pairs = self.session.unmasking_shares(json.loads(config["contributors_json"]),
                                                     json.loads(config.get("dropped_before_json", "[]")))
        s_json, p_json = _shares_to_json(selfs, pairs)
        return self._empty(), 0, {"client_id": self.hospital.client_id,
                                  "unmasking_self_seed_shares_json": s_json,
                                  "unmasking_pairwise_seed_shares_json": p_json}

    def _release(self, parameters, config):
        """F13 at the hospital: verify ML-DSA-65 release and enforce a strictly increasing version."""
        from src.pqc.provenance import accept_release
        model = np.asarray(parameters[0], dtype=np.float32)
        envelope = json.loads(config["release_envelope_json"])
        version = accept_release(self.release_db, envelope, model.tobytes(), self.trusted_public_key)
        self.known_version = version
        self.hospital.set_parameters(torch.from_numpy(model.copy()))
        if self.session is not None:
            self.session.zeroize()
        return self._empty(), 0, {"client_id": self.hospital.client_id, "accepted_version": int(version)}
