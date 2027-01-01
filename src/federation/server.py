"""
FL Server Orchestrator implementing SecAgg+ Protocol.
Topic 23 - Course Project: Secure Federated Learning with SecAgg+, Robustness & PQC ML-DSA-65.
Lead Author: TV1 (Crypto Architecture & SecAgg+ Lead).

Server-side SecAgg+ operations (Flows F8, F9, F10, F11, F14):
- F8: Secure Aggregation - sum masked vectors from clients
- F9: Dropout Unmasking - recover seeds from Shamir shares when clients drop
- F10: Aggregate Norm Verification - verify ||Δ_agg||_2 ≤ |U| * C
- F11: Global Optimization - w_{t+1} = w_t + Δ_agg / |U|
- F14: Audit & Zeroization - record metrics, zeroize secrets

Integrates with:
- TV2: src/federation/client.py (client-side SecAgg+ masking)
- TV3: src/robustness/ (norm checks, validation gate), src/pqc/ (ML-DSA-65 signatures)
"""
import hashlib
import secrets
import subprocess
import time
from typing import Callable, Dict, List, Mapping, Optional, Tuple, Sequence, Any
from dataclasses import dataclass, field
from enum import Enum
import numpy as np

from src.common.config import (
    SEED_FIELD_PRIME,
    THRESHOLD_T,
    NUM_CLIENTS_N,
    TOTAL_MODEL_PARAMS,
    L2_NORM_CLIPPING_BOUND,
    HOSPITAL_CLIENTS,
)
from src.crypto.pairwise_masking import dequantize_from_uint64
from src.crypto.shamir_math import ShamirMath, ShamirShare
from src.crypto.prg import CryptographicPRG, zeroize_bytes
from src.federation._compat.gate_compat import CHECK_AGGREGATE_SOURCE, check_aggregate


def _repository_commit_hash() -> str:
    """Return the commit that produced an evidence record, if available."""

    try:
        return subprocess.run(
            ["git", "rev-parse", "HEAD"],
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


class ClientStatus(Enum):
    ACTIVE = "active"
    DROPPED = "dropped"
    BYZANTINE = "byzantine"


class RoundPhase(Enum):
    """SecAgg+ server phases relevant to F7-F9."""

    MASKED_COLLECTION = "masked_collection"
    UNMASKING = "unmasking"
    FINALIZED = "finalized"


@dataclass
class ClientState:
    """Tracks per-client state during a SecAgg+ round."""
    client_idx: int
    client_id: str  # e.g., "hospital_bach_mai"
    status: ClientStatus = ClientStatus.ACTIVE
    pk_bytes: Optional[bytes] = None
    masked_vector: Optional[np.ndarray] = None
    masking_cohort: Tuple[int, ...] = field(default_factory=tuple)
    delta_norm: float = 0.0


@dataclass
class RoundManifest:
    """Round manifest signed by ML-DSA-65 (Flow F2)."""
    round_id: int
    model_hash: str  # SHA-256 of global model parameters
    clipping_bound: float
    active_cohort: List[int]
    version_monotonic: int


@dataclass
class SecAggRoundResult:
    """Result of a SecAgg+ round."""
    round_id: int
    success: bool
    global_model_update: Optional[np.ndarray] = None
    candidate_model: Optional[np.ndarray] = None
    aggregate_norm: float = 0.0
    norm_check_passed: bool = False
    dropped_clients: List[int] = field(default_factory=list)
    surviving_clients: List[int] = field(default_factory=list)
    contributing_clients: List[int] = field(default_factory=list)
    norm_bound: float = 0.0
    unmask_duration_ms: float = 0.0
    error_message: Optional[str] = None


class SecAggServer:
    """
    Server-side SecAgg+ orchestrator.

    Manages the secure aggregation protocol across 3 hospital clients:
    1. Collect public keys (Flow F0/F1)
    2. Dispatch RoundManifest signed by ML-DSA-65 (Flow F2)
    3. Receive masked updates y_i from clients (Flow F7)
    4. Perform Secure Aggregation (Flow F8): sum y_i
    5. Handle Dropout Unmasking (Flow F9): recover seeds via Shamir shares
    6. Verify Aggregate Norm (Flow F10): ||Δ_agg||_2 ≤ |U| * C
    7. Apply Global Update (Flow F11): w_{t+1} = w_t + Δ_agg / |U|
    8. Forward to Validation Gate (Flow F12) - TV3 responsibility
    9. Sign ModelRelease with ML-DSA-65 (Flow F13) - TV3 responsibility
    10. Audit & Zeroize (Flow F14)
    """

    def __init__(
        self,
        model_params: np.ndarray,
        version_monotonic: int = 1,
        p: int = SEED_FIELD_PRIME,
        t: int = THRESHOLD_T,
        n: int = NUM_CLIENTS_N,
        param_dimension: int = TOTAL_MODEL_PARAMS,
        clipping_bound: float = L2_NORM_CLIPPING_BOUND,
    ):
        """
        Initialize SecAgg+ Server.

        Args:
            model_params: Initial global model parameters (float32, shape 44,400).
            version_monotonic: NIST SP 800-193 monotonic version counter.
            p: Seed-sharing field modulus (2^521 - 1), large enough for
                256-bit self and pairwise seeds.
            t: Shamir threshold (default 2).
            n: Total clients (default 3).
            param_dimension: Model parameter count (44,400).
            clipping_bound: L2 norm clipping bound C (default 1.50).
        """
        if model_params.shape != (param_dimension,):
            raise ValueError(f"Model params must be shape ({param_dimension},), got {model_params.shape}")
        if model_params.dtype != np.float32:
            raise ValueError(f"Model params must be float32, got {model_params.dtype}")

        self.p: int = p
        self.t: int = t
        self.n: int = n
        self.param_dimension: int = param_dimension
        self.clipping_bound: float = clipping_bound

        # Global model state
        self.global_model: np.ndarray = model_params.astype(np.float64).copy()  # Use float64 for accumulation
        self.version_monotonic: int = version_monotonic

        # Shamir SSS for dropout recovery
        self.shamir = ShamirMath(p=p, t=t, n=n)

        # Client registry
        self.clients: Dict[int, ClientState] = {}
        self._initialize_clients()

        # Round state
        self.current_round: int = 0
        self.active_cohort: List[int] = list(range(1, n + 1))
        self.round_phase: RoundPhase = RoundPhase.MASKED_COLLECTION
        # These maps are intentionally empty during F7 masked collection.
        # They are populated only after begin_unmasking() (F9).
        self._unmasking_self_shares: Dict[int, Dict[int, ShamirShare]] = {}
        self._unmasking_pairwise_shares: Dict[Tuple[int, int], Dict[int, ShamirShare]] = {}
        self._unmasking_started_at: Optional[float] = None

    def _initialize_clients(self) -> None:
        """Register the 3 hospital clients with fixed indices 1, 2, 3."""
        for idx, (key, info) in enumerate(HOSPITAL_CLIENTS.items(), start=1):
            self.clients[idx] = ClientState(
                client_idx=idx,
                client_id=info["id"],
                status=ClientStatus.ACTIVE,
            )

    def register_client_public_key(self, client_idx: int, pk_bytes: bytes) -> None:
        """
        Flow F0/F1: Client registers X25519 public key.
        Called during provisioning/enrollment phase.
        """
        if client_idx not in self.clients:
            raise ValueError(f"Unknown client index: {client_idx}")
        if len(pk_bytes) != 32:
            raise ValueError(f"X25519 public key must be 32 bytes, got {len(pk_bytes)}")
        self.clients[client_idx].pk_bytes = pk_bytes

    def get_all_public_keys(self) -> Dict[int, bytes]:
        """Return all registered public keys for client-to-client distribution."""
        return {idx: c.pk_bytes for idx, c in self.clients.items() if c.pk_bytes is not None}

    def start_round(self, round_id: int) -> RoundManifest:
        """
        Flow F2: Create and return RoundManifest for the new round.
        The manifest will be signed by TV3's ML-DSA-65 before dispatch.
        """
        self.current_round = round_id
        self.round_phase = RoundPhase.MASKED_COLLECTION
        self._unmasking_self_shares = {}
        self._unmasking_pairwise_shares = {}
        self._unmasking_started_at = None
        for client in self.clients.values():
            client.status = ClientStatus.ACTIVE
            client.masked_vector = None
            client.masking_cohort = ()
            client.delta_norm = 0.0
        self.active_cohort = [idx for idx, c in self.clients.items() if c.status == ClientStatus.ACTIVE]

        if len(self.active_cohort) < self.t:
            raise RuntimeError(f"Insufficient active clients: {len(self.active_cohort)} < threshold {self.t}")

        # Compute model hash for integrity
        model_bytes = self.global_model.astype(np.float32).tobytes()
        model_hash = hashlib.sha256(model_bytes).hexdigest()

        manifest = RoundManifest(
            round_id=round_id,
            model_hash=model_hash,
            clipping_bound=self.clipping_bound,
            active_cohort=self.active_cohort.copy(),
            version_monotonic=self.version_monotonic,
        )
        return manifest

    def receive_masked_update(
        self,
        client_idx: int,
        masked_vector: np.ndarray,
        delta_norm: float,
        masking_cohort: Optional[Sequence[int]] = None,
    ) -> None:
        """
        Flow F7 / MaskedCollection: receive only the masked vector ``y_i``.

        Shamir shares are deliberately not accepted in this phase.  Clients
        distribute them to peers out-of-band or as opaque envelopes.  Live
        clients submit one share each only after ``begin_unmasking()``.

        Args:
            client_idx: Client index (1, 2, or 3).
            masked_vector: y_i = masked Delta_i in Z_{2^64} (uint64, shape 44,400).
            delta_norm: L2 norm of original Delta_i (for verification).
            masking_cohort: Public peer set used when constructing ``y_i``.
        """
        if self.round_phase != RoundPhase.MASKED_COLLECTION:
            raise RuntimeError("Masked updates are closed; submit shares during F9 unmasking")
        if client_idx not in self.clients:
            raise ValueError(f"Unknown client index: {client_idx}")
        if self.clients[client_idx].status != ClientStatus.ACTIVE:
            raise ValueError(f"Client {client_idx} is not active")

        if masked_vector.shape != (self.param_dimension,):
            raise ValueError(f"Masked vector shape mismatch: expected ({self.param_dimension},), got {masked_vector.shape}")
        if masked_vector.dtype != np.uint64:
            raise TypeError(f"Masked vector must be np.uint64, got {masked_vector.dtype}")

        cohort = tuple(sorted(set(masking_cohort or self.active_cohort)))
        if client_idx not in cohort or not cohort or any(idx not in self.clients for idx in cohort):
            raise ValueError("masking_cohort must contain valid client indices including the sender")

        self.clients[client_idx].masked_vector = masked_vector.copy()
        self.clients[client_idx].masking_cohort = cohort
        self.clients[client_idx].delta_norm = delta_norm

    def begin_unmasking(self) -> List[int]:
        """Open F9 and return the live clients allowed to submit one share each."""

        if self.round_phase == RoundPhase.FINALIZED:
            raise RuntimeError("Round has already been finalized")
        if self.round_phase == RoundPhase.UNMASKING:
            return self.active_cohort.copy()

        surviving_clients = [
            idx for idx, client in self.clients.items() if client.status == ClientStatus.ACTIVE
        ]
        if len(surviving_clients) < self.t:
            raise RuntimeError(
                f"Insufficient surviving clients for unmasking: {len(surviving_clients)} < {self.t}"
            )

        self.active_cohort = sorted(surviving_clients)
        self.round_phase = RoundPhase.UNMASKING
        self._unmasking_started_at = time.perf_counter()
        self._unmasking_self_shares = {}
        self._unmasking_pairwise_shares = {}
        return self.active_cohort.copy()

    def submit_unmasking_shares(
        self,
        submitter_idx: int,
        self_seed_shares: Optional[Mapping[int, ShamirShare]] = None,
        pairwise_seed_shares: Optional[Mapping[Tuple[int, int], ShamirShare]] = None,
    ) -> None:
        """Submit one peer-held share per secret during F9.

        ``self_seed_shares`` maps an owner ``i`` to the submitter's share of
        ``b_i``.  ``pairwise_seed_shares`` maps ``(i, k)`` to the submitter's
        share of ``s_{ik}``, where ``k`` is a client that dropped before upload.
        A single submitter cannot be asked for both ``b_i`` and ``s_{i,k}`` for
        the same owner in one request; this keeps the two recovery roles
        separate and makes the handoff auditable.
        """

        if self.round_phase != RoundPhase.UNMASKING:
            raise RuntimeError("Unmasking shares are accepted only after begin_unmasking()")
        if submitter_idx not in self.active_cohort:
            raise ValueError("Only live clients may submit unmasking shares")

        self_shares = dict(self_seed_shares or {})
        pairwise_shares = dict(pairwise_seed_shares or {})
        pairwise_owner_ids = {key[0] for key in pairwise_shares}
        if set(self_shares).intersection(pairwise_owner_ids):
            raise ValueError("A submitter cannot provide both b_i and s_i* for the same owner")

        contributors = {
            idx for idx, client in self.clients.items() if client.masked_vector is not None
        }
        dropped_before_upload = {
            idx
            for idx, client in self.clients.items()
            if client.status == ClientStatus.DROPPED and client.masked_vector is None
        }

        for owner_idx, share in self_shares.items():
            if owner_idx not in contributors:
                raise ValueError(f"No masked contribution exists for self-seed owner {owner_idx}")
            if share.x != submitter_idx:
                raise ValueError("Share x-coordinate does not match its live submitter")
            self._unmasking_self_shares.setdefault(owner_idx, {})[submitter_idx] = share

        for pair_key, share in pairwise_shares.items():
            if not isinstance(pair_key, tuple) or len(pair_key) != 2:
                raise ValueError("Pairwise share keys must be (owner_idx, dropped_idx)")
            owner_idx, dropped_idx = pair_key
            if owner_idx not in contributors or owner_idx not in self.active_cohort:
                raise ValueError("Pairwise share owner must be a live contributor")
            if dropped_idx not in dropped_before_upload:
                raise ValueError("Pairwise recovery is only needed for a client dropped before upload")
            if dropped_idx not in self.clients[owner_idx].masking_cohort:
                raise ValueError("Owner did not declare a masking relationship with dropped client")
            if share.x != submitter_idx:
                raise ValueError("Share x-coordinate does not match its live submitter")
            self._unmasking_pairwise_shares.setdefault(pair_key, {})[submitter_idx] = share

    def has_pre_unmasking_secret_material(self) -> bool:
        """Return whether the server has any reconstructible share before F9."""

        return bool(self._unmasking_self_shares or self._unmasking_pairwise_shares)

    def report_client_dropout(self, client_idx: int) -> None:
        """
        Flow F9 trigger: Mark a client as dropped out.
        Called when client fails to submit masked update or explicitly drops.

        A masked vector already present is retained so a client that drops
        after F7 remains an actual contributor; only its unmasking shares are
        supplied by live peers in F9.
        """
        if client_idx not in self.clients:
            raise ValueError(f"Unknown client index: {client_idx}")
        if self.round_phase == RoundPhase.FINALIZED:
            raise RuntimeError("Cannot change dropout state after finalization")
        self.clients[client_idx].status = ClientStatus.DROPPED
        if client_idx in self.active_cohort:
            self.active_cohort.remove(client_idx)

    def _recover_seed_from_shares(self, shares: List[ShamirShare]) -> int:
        """Recover a seed from t Shamir shares submitted by surviving clients."""
        if len(shares) < self.t:
            raise ValueError(f"Insufficient shares for recovery: {len(shares)} < {self.t}")
        # Use first t shares (clients are indexed 1..n, shares[0] from client 1, etc.)
        return self.shamir.recover_secret(shares[:self.t])

    def _recover_submitted_seed(self, owner_idx: int) -> int:
        """Recover one seed from shares submitted after F9 opened."""

        submitted = self._unmasking_self_shares.get(owner_idx, {})
        if len(submitted) < self.t:
            raise ValueError(
                f"Insufficient self-seed shares for client {owner_idx}: "
                f"{len(submitted)} < {self.t}"
            )
        shares = [submitted[idx] for idx in sorted(submitted)[: self.t]]
        return self._recover_seed_from_shares(shares)

    def _recover_submitted_pairwise_seed(self, owner_idx: int, dropped_idx: int) -> int:
        """Recover a dropped-peer seed from live peer submissions."""

        submitted = self._unmasking_pairwise_shares.get((owner_idx, dropped_idx), {})
        if len(submitted) < self.t:
            raise ValueError(
                f"Insufficient pairwise shares for ({owner_idx}, {dropped_idx}): "
                f"{len(submitted)} < {self.t}"
            )
        shares = [submitted[idx] for idx in sorted(submitted)[: self.t]]
        return self._recover_seed_from_shares(shares)

    def perform_secure_aggregation(self) -> SecAggRoundResult:
        """
        Flow F8 + F9 + F10 + F11: Execute the complete SecAgg+ aggregation round.

        Steps:
        1. Sum all uploaded masked vectors (F8)
        2. Recover self-seeds only from shares submitted after F9 opens
        3. Recover pairwise seeds only for clients dropped before F7
        4. Verify aggregate norm (F10)
        5. Compute the update for the global model (F11)

        Returns:
            SecAggRoundResult with updated global model or error info.
        """
        dropped_clients = sorted(
            idx for idx, c in self.clients.items() if c.status == ClientStatus.DROPPED
        )
        surviving_clients = sorted(
            idx for idx, c in self.clients.items() if c.status == ClientStatus.ACTIVE
        )

        if self.round_phase == RoundPhase.MASKED_COLLECTION:
            try:
                self.begin_unmasking()
            except RuntimeError as exc:
                return SecAggRoundResult(
                    round_id=self.current_round,
                    success=False,
                    dropped_clients=dropped_clients,
                    surviving_clients=surviving_clients,
                    norm_bound=len(surviving_clients) * self.clipping_bound,
                    error_message=str(exc),
                )
            surviving_clients = self.active_cohort.copy()

        if self.round_phase != RoundPhase.UNMASKING:
            return SecAggRoundResult(
                round_id=self.current_round,
                success=False,
                dropped_clients=dropped_clients,
                surviving_clients=surviving_clients,
                error_message="Round is not in the F9 unmasking phase",
            )

        if len(surviving_clients) < self.t:
            return SecAggRoundResult(
                round_id=self.current_round,
                success=False,
                error_message=f"Insufficient surviving clients: {len(surviving_clients)} < {self.t}",
                dropped_clients=dropped_clients,
                surviving_clients=surviving_clients,
                norm_bound=len(surviving_clients) * self.clipping_bound,
            )

        contributing_clients = sorted(
            idx for idx, client in self.clients.items() if client.masked_vector is not None
        )
        if not contributing_clients:
            return SecAggRoundResult(
                round_id=self.current_round,
                success=False,
                error_message="No uploaded masked vectors",
                dropped_clients=dropped_clients,
                surviving_clients=surviving_clients,
                norm_bound=0.0,
            )

        # Step 1: Sum uploaded masked vectors (F8 - Secure Aggregation).
        # A client that dropped after F7 remains in this sum.
        # uint64 array arithmetic wraps around, which is exactly the sum mod 2^64.
        Y_mod = np.zeros(self.param_dimension, dtype=np.uint64)
        for idx in contributing_clients:
            client = self.clients[idx]
            if client.masked_vector is None:
                raise RuntimeError(f"Missing masked vector from client {idx}")
            Y_mod += client.masked_vector

        try:
            # Step 2: Recover and subtract self-masks for every uploaded vector.
            for idx in contributing_clients:
                recovered_b = self._recover_submitted_seed(idx)

                with CryptographicPRG(recovered_b) as prg:
                    Y_mod -= prg.generate_uint64_array(self.param_dimension)

            # Step 3: Remove pairwise masks from live uploaders that masked with a
            # client that dropped before F7.  Pairwise masks between two uploaded
            # clients already cancel in Y_mod and require no reveal.
            dropped_before_upload = {
                idx for idx in dropped_clients if self.clients[idx].masked_vector is None
            }
            for owner_idx in contributing_clients:
                owner = self.clients[owner_idx]
                for dropped_idx in sorted(dropped_before_upload.intersection(owner.masking_cohort)):
                    recovered_s = self._recover_submitted_pairwise_seed(owner_idx, dropped_idx)

                    with CryptographicPRG(recovered_s) as prg:
                        mask = prg.generate_uint64_array(self.param_dimension)
                        # Determine sign based on lexicographical ordering
                        if owner_idx < dropped_idx:
                            # owner added +PRG(s_{i,dropped}), so SUBTRACT it
                            Y_mod -= mask
                        else:
                            # owner subtracted -PRG(s_{dropped,i}), so ADD it back
                            Y_mod += mask
        except (RuntimeError, ValueError) as exc:
            # Missing or malformed F9 material stops this round without ever
            # exposing a partially unmasked model or changing committed state.
            return SecAggRoundResult(
                round_id=self.current_round,
                success=False,
                dropped_clients=dropped_clients,
                surviving_clients=surviving_clients,
                contributing_clients=contributing_clients,
                norm_bound=len(contributing_clients) * self.clipping_bound,
                unmask_duration_ms=(time.perf_counter() - self._unmasking_started_at) * 1000.0
                if self._unmasking_started_at is not None
                else 0.0,
                error_message=f"Unmasking failed: {exc}",
            )

        # Every mask is gone: decode once to get the float64 sum of the uploaded deltas.
        Y = dequantize_from_uint64(Y_mod)

        # Step 4: Aggregate Norm Verification (Flow F10)
        norm_check_passed, aggregate_norm, norm_bound = check_aggregate(
            Y, len(contributing_clients)
        )
        unmask_duration_ms = (
            (time.perf_counter() - self._unmasking_started_at) * 1000.0
            if self._unmasking_started_at is not None
            else 0.0
        )

        if not norm_check_passed:
            return SecAggRoundResult(
                round_id=self.current_round,
                success=False,
                aggregate_norm=aggregate_norm,
                norm_check_passed=False,
                dropped_clients=dropped_clients,
                surviving_clients=surviving_clients,
                contributing_clients=contributing_clients,
                norm_bound=norm_bound,
                unmask_duration_ms=unmask_duration_ms,
                error_message=f"Aggregate norm {aggregate_norm:.6f} exceeds bound {norm_bound}",
            )

        # Step 5: Global Optimization (Flow F11).
        # Δ_agg = Y, candidate = w_t + Δ_agg / |U|.
        # The candidate is deliberately not committed here: F12 owns the
        # admission decision and F13 must never sign a rejected candidate.
        num_contributors = len(contributing_clients)
        delta_agg = Y / num_contributors
        candidate_model = self.global_model + delta_agg

        return SecAggRoundResult(
            round_id=self.current_round,
            success=True,
            global_model_update=delta_agg.astype(np.float32),
            candidate_model=candidate_model.astype(np.float64),
            aggregate_norm=aggregate_norm,
            norm_check_passed=True,
            dropped_clients=dropped_clients,
            surviving_clients=surviving_clients,
            contributing_clients=contributing_clients,
            norm_bound=norm_bound,
            unmask_duration_ms=unmask_duration_ms,
        )

    def commit_candidate(self, candidate_model: np.ndarray) -> None:
        """Commit an F12-admitted candidate and advance the anti-rollback version."""

        if candidate_model.shape != (self.param_dimension,):
            raise ValueError(
                f"Candidate model must be shape ({self.param_dimension},), got {candidate_model.shape}"
            )
        if not np.isfinite(candidate_model).all():
            raise ValueError("Candidate model contains NaN or infinity")
        self.global_model = candidate_model.astype(np.float64).copy()
        self.version_monotonic += 1

    def restore_committed_state(self, model: np.ndarray, version: int) -> None:
        """Restore the pre-release state when F13 acceptance fails atomically."""

        if model.shape != (self.param_dimension,) or not np.isfinite(model).all():
            raise ValueError("Invalid rollback model")
        if version < 1:
            raise ValueError("Invalid rollback version")
        self.global_model = model.astype(np.float64).copy()
        self.version_monotonic = version

    def validate_and_maybe_commit(
        self,
        candidate_model: np.ndarray,
        validation_gate_fn: Callable[[np.ndarray], Any],
    ) -> Tuple[bool, Dict[str, Any]]:
        """Run F12 and commit only on an explicit ADMIT decision."""

        previous_model = self.get_global_model()
        previous_hash = hashlib.sha256(previous_model.astype(np.float32).tobytes()).hexdigest()
        candidate_hash = hashlib.sha256(candidate_model.astype(np.float32).tobytes()).hexdigest()
        gate_result = validation_gate_fn(candidate_model.astype(np.float32))
        if isinstance(gate_result, tuple):
            passed, gate_metrics = gate_result
        else:
            passed, gate_metrics = bool(gate_result), {}
        metrics: Dict[str, Any] = {
            "decision": "ADMIT" if passed else "REJECT",
            "validation_passed": bool(passed),
            "previous_model_hash": previous_hash,
            "candidate_model_hash": candidate_hash,
            "version_before": self.version_monotonic,
            **(gate_metrics or {}),
        }
        if not passed:
            return False, metrics
        self.commit_candidate(candidate_model)
        metrics["version_after"] = self.version_monotonic
        return True, metrics

    def get_global_model(self) -> np.ndarray:
        """Return current global model as float32 array."""
        return self.global_model.astype(np.float32)

    def zeroize_round_secrets(self) -> None:
        """
        Flow F14: Zeroize all sensitive data in memory after round completion.
        """
        for client in self.clients.values():
            client.masked_vector = None
            client.masking_cohort = ()
            client.delta_norm = 0.0
        self._unmasking_self_shares = {}
        self._unmasking_pairwise_shares = {}
        self._unmasking_started_at = None
        self.round_phase = RoundPhase.FINALIZED

    def get_round_evidence(
        self,
        result: SecAggRoundResult,
        reference_aggregate: Optional[np.ndarray] = None,
    ) -> Dict[str, Any]:
        """
        Generate evidence record for this round (Corpus D3 - SecAgg+ Protocol).

        ``reference_aggregate`` is supplied only by a controlled reference
        harness, never by production clients.  When present, the measured
        maximum absolute decoding error is recorded without giving the
        production server a second view of private client updates.
        """
        evidence: Dict[str, Any] = {
            "round_id": result.round_id,
            "commit_hash": _repository_commit_hash(),
            "success": result.success,
            "active_cohort_size": len(result.surviving_clients),
            "dropped_clients": result.dropped_clients,
            "surviving_clients": result.surviving_clients,
            "contributing_clients": result.contributing_clients,
            "aggregate_norm": result.aggregate_norm,
            "norm_bound": result.norm_bound,
            "norm_check_passed": result.norm_check_passed,
            "unmask_duration_ms": result.unmask_duration_ms,
            "dependency_source": {
                "check_aggregate": CHECK_AGGREGATE_SOURCE,
            },
            "version_monotonic": self.version_monotonic,
            "clipping_bound": self.clipping_bound,
            "prime_modulus": self.p,
            "shamir_threshold": self.t,
            "shamir_total_shares": self.n,
            "model_parameter_count": self.param_dimension,
        }
        if reference_aggregate is not None:
            if result.global_model_update is None:
                raise ValueError("A successful aggregate is required for decode-error measurement")
            if reference_aggregate.shape != (self.param_dimension,):
                raise ValueError("reference_aggregate has an invalid model shape")
            recovered = result.global_model_update.astype(np.float64) * len(
                result.contributing_clients
            )
            evidence["decode_error_max_abs"] = float(
                np.max(np.abs(recovered - reference_aggregate.astype(np.float64)))
            )
        return evidence


# Convenience function for testing/integration
def create_server_with_random_model() -> "SecAggServer":
    """Create a server with randomly initialized ToyCNN parameters."""
    model_params = np.random.randn(TOTAL_MODEL_PARAMS).astype(np.float32) * 0.01
    return SecAggServer(model_params=model_params)


if __name__ == "__main__":
    # Quick sanity test
    print("Testing SecAggServer...")
    server = create_server_with_random_model()
    manifest = server.start_round(1)
    print(f"Round {manifest.round_id} started, cohort: {manifest.active_cohort}")
    print(f"Model hash: {manifest.model_hash[:16]}...")
    print("SecAggServer initialized successfully.")
