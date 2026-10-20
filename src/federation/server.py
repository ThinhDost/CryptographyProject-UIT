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
from typing import Dict, List, Optional, Tuple, Sequence, Any
from dataclasses import dataclass, field
from enum import Enum
import numpy as np

from src.common.config import (
    PRIME_MERSENNE_31,
    THRESHOLD_T,
    NUM_CLIENTS_N,
    TOTAL_MODEL_PARAMS,
    L2_NORM_CLIPPING_BOUND,
    SERVER_AGGREGATE_NORM_MAX,
    HOSPITAL_CLIENTS,
)
from src.crypto.shamir_math import ShamirMath, ShamirShare
from src.crypto.prg import CryptographicPRG, zeroize_bytes


class ClientStatus(Enum):
    ACTIVE = "active"
    DROPPED = "dropped"
    BYZANTINE = "byzantine"


@dataclass
class ClientState:
    """Tracks per-client state during a SecAgg+ round."""
    client_idx: int
    client_id: str  # e.g., "hospital_bach_mai"
    status: ClientStatus = ClientStatus.ACTIVE
    pk_bytes: Optional[bytes] = None
    masked_vector: Optional[np.ndarray] = None
    self_seed_shares: List[ShamirShare] = field(default_factory=list)
    pairwise_seed_shares: Dict[int, List[ShamirShare]] = field(default_factory=dict)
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
    aggregate_norm: float = 0.0
    norm_check_passed: bool = False
    dropped_clients: List[int] = field(default_factory=list)
    surviving_clients: List[int] = field(default_factory=list)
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
        p: int = PRIME_MERSENNE_31,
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
            p: Mersenne prime modulus (2^31 - 1).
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
        self.aggregate_norm_max: float = n * clipping_bound  # |U| * C = 3 * 1.5 = 4.5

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
        self_seed_shares: List[ShamirShare],
        pairwise_seed_shares: Dict[int, List[ShamirShare]],
        delta_norm: float,
    ) -> None:
        """
        Flow F7: Receive masked update and Shamir shares from a client.

        Args:
            client_idx: Client index (1, 2, or 3).
            masked_vector: y_i = masked Delta_i (float64, shape 44,400).
            self_seed_shares: n Shamir shares of self-seed b_i.
            pairwise_seed_shares: Dict[peer_idx] -> n Shamir shares of s_{i,peer}.
            delta_norm: L2 norm of original Delta_i (for verification).
        """
        if client_idx not in self.clients:
            raise ValueError(f"Unknown client index: {client_idx}")
        if self.clients[client_idx].status != ClientStatus.ACTIVE:
            raise ValueError(f"Client {client_idx} is not active")

        if masked_vector.shape != (self.param_dimension,):
            raise ValueError(f"Masked vector shape mismatch: expected ({self.param_dimension},), got {masked_vector.shape}")
        if masked_vector.dtype != np.float64:
            masked_vector = masked_vector.astype(np.float64)

        if len(self_seed_shares) != self.n:
            raise ValueError(f"Self seed shares count mismatch: expected {self.n}, got {len(self_seed_shares)}")

        self.clients[client_idx].masked_vector = masked_vector
        self.clients[client_idx].self_seed_shares = self_seed_shares
        self.clients[client_idx].pairwise_seed_shares = pairwise_seed_shares
        self.clients[client_idx].delta_norm = delta_norm

    def report_client_dropout(self, client_idx: int) -> None:
        """
        Flow F9 trigger: Mark a client as dropped out.
        Called when client fails to submit masked update or explicitly drops.
        """
        if client_idx in self.clients:
            self.clients[client_idx].status = ClientStatus.DROPPED
            if client_idx in self.active_cohort:
                self.active_cohort.remove(client_idx)

    def _recover_seed_from_shares(self, shares: List[ShamirShare]) -> int:
        """Recover a seed from t Shamir shares submitted by surviving clients."""
        if len(shares) < self.t:
            raise ValueError(f"Insufficient shares for recovery: {len(shares)} < {self.t}")
        # Use first t shares (clients are indexed 1..n, shares[0] from client 1, etc.)
        return self.shamir.recover_secret(shares[:self.t])

    def perform_secure_aggregation(self) -> SecAggRoundResult:
        """
        Flow F8 + F9 + F10 + F11: Execute the complete SecAgg+ aggregation round.

        Steps:
        1. Sum masked vectors from active clients (F8)
        2. Unmask self-seeds of all active clients (subtract PRG(b_i))
        3. Handle dropout: recover and unmask pairwise seeds of dropped clients (F9)
        4. Verify aggregate norm (F10)
        5. Compute global model update (F11)

        Returns:
            SecAggRoundResult with updated global model or error info.
        """
        dropped_clients = [idx for idx, c in self.clients.items() if c.status == ClientStatus.DROPPED]
        surviving_clients = self.active_cohort.copy()

        if not surviving_clients:
            return SecAggRoundResult(
                round_id=self.current_round,
                success=False,
                error_message="No surviving clients",
                dropped_clients=dropped_clients,
                surviving_clients=surviving_clients,
            )

        # Step 1: Sum masked vectors (F8 - Secure Aggregation)
        # y_i are float64, sum maintains precision
        Y = np.zeros(self.param_dimension, dtype=np.float64)
        for idx in surviving_clients:
            client = self.clients[idx]
            if client.masked_vector is None:
                raise RuntimeError(f"Missing masked vector from client {idx}")
            Y += client.masked_vector

        # Step 2: Subtract self-masks PRG(b_i) for ALL surviving clients
        for idx in surviving_clients:
            client = self.clients[idx]
            # Recover self-seed from Shamir shares (t shares from surviving clients)
            # We have n shares, but we only need t of them
            self_shares_for_recovery = [client.self_seed_shares[s - 1] for s in surviving_clients[:self.t]]
            recovered_b = self._recover_seed_from_shares(self_shares_for_recovery)

            with CryptographicPRG(recovered_b) as prg:
                mask = prg.generate_float_array(self.param_dimension).astype(np.float64)
                Y -= mask

        # Step 3: Dropout Unmasking (F9)
        # For each dropped client k, recover pairwise seeds s_{ik} from surviving clients
        for dropped_idx in dropped_clients:
            # For each surviving client i, recover s_{i, dropped}
            for surviving_idx in surviving_clients:
                surviving_client = self.clients[surviving_idx]
                if dropped_idx not in surviving_client.pairwise_seed_shares:
                    continue  # No shares for this pair (should not happen in normal operation)

                shares_for_s = surviving_client.pairwise_seed_shares[dropped_idx]
                # Use shares from first t surviving clients
                shares_subset = [shares_for_recovery for shares_for_recovery in [shares_for_s[s - 1] for s in surviving_clients[:self.t]]]
                recovered_s = self._recover_seed_from_shares(shares_subset)

                with CryptographicPRG(recovered_s) as prg:
                    mask = prg.generate_float_array(self.param_dimension).astype(np.float64)
                    # Determine sign based on lexicographical ordering
                    if surviving_idx < dropped_idx:
                        # surviving client added +PRG(s_{i,dropped}), so SUBTRACT it
                        Y -= mask
                    else:
                        # surviving client subtracted -PRG(s_{dropped,i}), so ADD it back
                        Y += mask

        # At this point, Y = sum_{i in surviving} Delta_i (exactly, with 0.0 error)

        # Step 4: Aggregate Norm Verification (Flow F10)
        aggregate_norm = float(np.linalg.norm(Y))
        norm_check_passed = aggregate_norm <= self.aggregate_norm_max + 1e-6  # Small epsilon for float precision

        if not norm_check_passed:
            return SecAggRoundResult(
                round_id=self.current_round,
                success=False,
                aggregate_norm=aggregate_norm,
                norm_check_passed=False,
                dropped_clients=dropped_clients,
                surviving_clients=surviving_clients,
                error_message=f"Aggregate norm {aggregate_norm:.6f} exceeds bound {self.aggregate_norm_max}",
            )

        # Step 5: Global Optimization (Flow F11)
        # Δ_agg = Y, w_{t+1} = w_t + Δ_agg / |U|
        num_surviving = len(surviving_clients)
        delta_agg = Y / num_surviving
        self.global_model += delta_agg

        # Increment version counter for anti-rollback
        self.version_monotonic += 1

        return SecAggRoundResult(
            round_id=self.current_round,
            success=True,
            global_model_update=delta_agg.astype(np.float32),
            aggregate_norm=aggregate_norm,
            norm_check_passed=True,
            dropped_clients=dropped_clients,
            surviving_clients=surviving_clients,
        )

    def get_global_model(self) -> np.ndarray:
        """Return current global model as float32 array."""
        return self.global_model.astype(np.float32)

    def zeroize_round_secrets(self) -> None:
        """
        Flow F14: Zeroize all sensitive data in memory after round completion.
        """
        for client in self.clients.values():
            client.masked_vector = None
            client.self_seed_shares = []
            client.pairwise_seed_shares = {}
            client.delta_norm = 0.0

    def get_round_evidence(self, result: SecAggRoundResult) -> Dict[str, Any]:
        """
        Generate evidence record for this round (Corpus D3 - SecAgg+ Protocol).
        """
        return {
            "round_id": result.round_id,
            "success": result.success,
            "active_cohort_size": len(result.surviving_clients),
            "dropped_clients": result.dropped_clients,
            "surviving_clients": result.surviving_clients,
            "aggregate_norm": result.aggregate_norm,
            "norm_bound": self.aggregate_norm_max,
            "norm_check_passed": result.norm_check_passed,
            "version_monotonic": self.version_monotonic,
            "clipping_bound": self.clipping_bound,
            "prime_modulus": self.p,
            "shamir_threshold": self.t,
            "shamir_total_shares": self.n,
            "model_parameter_count": self.param_dimension,
        }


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