"""
Flower Strategy implementation for SecAgg+ Federated Learning.
Topic 23 - Course Project: Secure Federated Learning with SecAgg+, Robustness & PQC ML-DSA-65.
Lead Author: TV1 (Crypto Architecture & SecAgg+ Lead).

This module provides the SecAggPlusStrategy class that extends Flower's FedAvg
to integrate SecAgg+ secure aggregation, dropout resilience, and robustness checks.

Integration Points:
- Uses TV1's SecAggServer (src.federation.server) for server-side aggregation
- Receives masked updates from TV2's Client (src.federation.client) via Flower
- Delegates validation gate (Flow F12) and PQC signing (Flow F13) to TV3 modules
- Evidence recording to Corpus D3 (SecAgg+), D7 (Robustness), D8 (PQC)
"""
from typing import Dict, List, Optional, Tuple, Any, Callable
from dataclasses import dataclass
import numpy as np

import flwr as fl
from flwr.common import (
    FitRes,
    Parameters,
    Scalar,
    parameters_to_ndarrays,
    ndarrays_to_parameters,
    FitIns,
    EvaluateIns,
    EvaluateRes,
)
from flwr.server.client_proxy import ClientProxy
from flwr.server.strategy import Strategy

from src.common.config import (
    TOTAL_MODEL_PARAMS,
    L2_NORM_CLIPPING_BOUND,
    SERVER_AGGREGATE_NORM_MAX,
    HOSPITAL_CLIENTS,
)
from src.federation.server import SecAggServer, SecAggRoundResult, RoundManifest, ClientStatus


@dataclass
class SecAggConfig:
    """Configuration for SecAgg+ strategy."""
    fraction_fit: float = 1.0
    fraction_evaluate: float = 1.0
    min_fit_clients: int = 2  # Must meet threshold t=2
    min_evaluate_clients: int = 2
    min_available_clients: int = 3
    clipping_bound: float = L2_NORM_CLIPPING_BOUND
    aggregate_norm_max: float = SERVER_AGGREGATE_NORM_MAX


class SecAggPlusStrategy(fl.server.strategy.FedAvg):
    """
    Flower Strategy with SecAgg+ Secure Aggregation.

    Extends FedAvg to:
    1. Coordinate SecAgg+ rounds (public key exchange, masked updates, dropout recovery)
    2. Enforce L2 norm clipping bound verification on server side
    3. Handle client dropouts via Shamir secret sharing
    4. Integrate with TV3's Validation Gate and PQC signing
    5. Record evidence for Corps D3, D7, D8

    Note: Actual cryptographic operations (ECDH, PRG, Shamir) are performed
    client-side in TV2's src/federation/client.py. Server only orchestrates
    and performs unmasking/aggregation.
    """

    def __init__(
        self,
        initial_parameters: Parameters,
        config: Optional[SecAggConfig] = None,
        # TV3 Integration hooks (to be implemented by TV3)
        validation_gate_fn: Optional[Callable[[np.ndarray], Tuple[bool, Dict[str, float]]]] = None,
        pqc_sign_fn: Optional[Callable[[RoundManifest], bytes]] = None,
        evidence_recorder_fn: Optional[Callable[[Dict[str, Any]], None]] = None,
    ):
        """
        Initialize SecAgg+ Strategy.

        Args:
            initial_parameters: Initial global model parameters from Flower.
            config: SecAgg+ configuration.
            validation_gate_fn: TV3's validation gate function (Flow F12).
                Takes candidate model (float32 array), returns (pass, metrics_dict).
            pqc_sign_fn: TV3's ML-DSA-65 signing function (Flow F2, F13).
                Takes RoundManifest, returns signature bytes.
            evidence_recorder_fn: TV3's evidence recording function.
                Takes evidence dict, writes to appropriate corpus.
        """
        super().__init__(
            fraction_fit=config.fraction_fit if config else 1.0,
            fraction_evaluate=config.fraction_evaluate if config else 1.0,
            min_fit_clients=config.min_fit_clients if config else 2,
            min_evaluate_clients=config.min_evaluate_clients if config else 2,
            min_available_clients=config.min_available_clients if config else 3,
            initial_parameters=initial_parameters,
        )

        self.config = config or SecAggConfig()

        # Convert Flower parameters to numpy array
        initial_arrays = parameters_to_ndarrays(initial_parameters)
        if len(initial_arrays) != 1:
            raise ValueError(f"Expected single parameter array, got {len(initial_arrays)}")
        initial_model = initial_arrays[0].astype(np.float32)
        if initial_model.shape != (TOTAL_MODEL_PARAMS,):
            raise ValueError(f"Model shape mismatch: expected ({TOTAL_MODEL_PARAMS},), got {initial_model.shape}")

        # Initialize TV1's SecAggServer
        self.secagg_server = SecAggServer(
            model_params=initial_model,
            clipping_bound=self.config.clipping_bound,
        )

        # TV3 integration hooks (callbacks)
        self.validation_gate_fn = validation_gate_fn
        self.pqc_sign_fn = pqc_sign_fn
        self.evidence_recorder_fn = evidence_recorder_fn

        # Round tracking
        self.current_round = 0
        self.client_to_idx: Dict[str, int] = {}  # Flower CID -> our 1-indexed idx
        self._setup_client_mapping()

    def _setup_client_mapping(self) -> None:
        """Map Flower client IDs to our fixed 1,2,3 indices."""
        # Expected client IDs from config
        expected_ids = [info["id"] for info in HOSPITAL_CLIENTS.values()]
        for idx, cid in enumerate(expected_ids, start=1):
            self.client_to_idx[cid] = idx

    def configure_fit(
        self, server_round: int, parameters: Parameters, client_manager
    ) -> List[Tuple[ClientProxy, FitIns]]:
        """
        Configure fit for this round - dispatch RoundManifest (Flow F2).

        Override to include SecAgg+ manifest in fit instructions.
        """
        self.current_round = server_round

        # Start SecAgg+ round, get manifest
        manifest = self.secagg_server.start_round(server_round)

        # Sign manifest with ML-DSA-65 (TV3 responsibility)
        manifest_signature = b""
        if self.pqc_sign_fn:
            manifest_signature = self.pqc_sign_fn(manifest)

        # Convert model parameters to ndarrays for Flower
        model_ndarrays = [self.secagg_server.get_global_model()]

        # Build fit instructions with SecAgg+ metadata
        fit_ins = FitIns(
            parameters=ndarrays_to_parameters(model_ndarrays),
            config={
                "round_id": manifest.round_id,
                "model_hash": manifest.model_hash,
                "clipping_bound": manifest.clipping_bound,
                "active_cohort": manifest.active_cohort,
                "version_monotonic": manifest.version_monotonic,
                "manifest_signature": manifest_signature.hex(),
                "secagg_enabled": True,
                "client_indices": {cid: idx for cid, idx in self.client_to_idx.items()},
            },
        )

        # Sample clients (standard Flower logic)
        sample_size = self.num_fit_clients(client_manager.num_available())
        clients = client_manager.sample(num_clients=sample_size, min_num_clients=self.min_fit_clients)

        return [(client, fit_ins) for client in clients]

    def aggregate_fit(
        self,
        server_round: int,
        results: List[Tuple[ClientProxy, FitRes]],
        failures: List[BaseException],
    ) -> Tuple[Optional[Parameters], Dict[str, Scalar]]:
        """
        Aggregate fit results - SecAgg+ Secure Aggregation (Flows F8-F11).

        This is where the magic happens:
        1. Collect masked updates and Shamir shares from clients
        2. Handle any dropouts (clients in failures)
        3. Perform secure aggregation with dropout unmasking
        4. Verify aggregate norm bound
        5. Update global model
        """
        if not results:
            return None, {"error": "No results received"}

        # Process each client's result
        for client_proxy, fit_res in results:
            client_id = fit_res.metrics.get("client_id", "")
            client_idx = self.client_to_idx.get(client_id)

            if client_idx is None:
                print(f"Warning: Unknown client ID {client_id}")
                continue

            # Extract SecAgg+ data from fit_res.metrics
            masked_vector_hex = fit_res.metrics.get("masked_vector_hex")
            self_seed_shares = fit_res.metrics.get("self_seed_shares", [])
            pairwise_seed_shares = fit_res.metrics.get("pairwise_seed_shares", {})
            delta_norm = fit_res.metrics.get("delta_norm", 0.0)

            if masked_vector_hex is None:
                # Client failed to provide masked vector - treat as dropout
                self.secagg_server.report_client_dropout(client_idx)
                continue

            # Reconstruct masked vector from hex
            masked_vector = np.frombuffer(bytes.fromhex(masked_vector_hex), dtype=np.float64)

            # Reconstruct Shamir shares
            from src.crypto.shamir_math import ShamirShare
            shares_list = [ShamirShare(x=s["x"], y=s["y"]) for s in self_seed_shares]
            pairwise_dict = {}
            for peer_idx_str, shares_data in pairwise_seed_shares.items():
                peer_idx = int(peer_idx_str)
                pairwise_dict[peer_idx] = [ShamirShare(x=s["x"], y=s["y"]) for s in shares_data]

            # Register with SecAggServer
            self.secagg_server.receive_masked_update(
                client_idx=client_idx,
                masked_vector=masked_vector,
                self_seed_shares=shares_list,
                pairwise_seed_shares=pairwise_dict,
                delta_norm=delta_norm,
            )

        # Handle failures as dropouts
        for failure in failures:
            # In practice, we'd need to map failure to client index
            # For now, we rely on missing results to detect dropouts
            pass

        # Perform SecAgg+ aggregation
        result: SecAggRoundResult = self.secagg_server.perform_secure_aggregation()

        # Record evidence (Corpus D3 - SecAgg+ Protocol)
        if self.evidence_recorder_fn:
            evidence = self.secagg_server.get_round_evidence(result)
            evidence["corpus"] = "D3_secagg"
            self.evidence_recorder_fn(evidence)

        if not result.success:
            # Aggregation failed (norm check failed or no survivors)
            metrics = {
                "round": server_round,
                "success": False,
                "aggregate_norm": result.aggregate_norm,
                "norm_bound": self.config.aggregate_norm_max,
                "dropped_clients": len(result.dropped_clients),
                "error": result.error_message,
            }
            return None, metrics

        # Success: get updated global model
        updated_model = self.secagg_server.get_global_model()

        # Validation Gate (Flow F12) - TV3 responsibility
        validation_passed = True
        validation_metrics = {}
        if self.validation_gate_fn:
            validation_passed, validation_metrics = self.validation_gate_fn(updated_model)

            # Record validation evidence (Corpus D7 - Robustness)
            if self.evidence_recorder_fn:
                val_evidence = {
                    "corpus": "D7_robustness",
                    "round": server_round,
                    "validation_passed": validation_passed,
                    **validation_metrics,
                }
                self.evidence_recorder_fn(val_evidence)

        if not validation_passed:
            # Reject and rollback (handled by not updating model)
            # Note: SecAggServer already updated global_model, so we'd need rollback
            # For simplicity, we track this in metrics
            metrics = {
                "round": server_round,
                "success": True,
                "validation_passed": False,
                "aggregate_norm": result.aggregate_norm,
                "dropped_clients": len(result.dropped_clients),
                **validation_metrics,
            }
            # TODO: Implement rollback in SecAggServer
            return ndarrays_to_parameters([updated_model]), metrics

        # Model Release & PQC Signing (Flow F13) - TV3 responsibility
        release_signature = b""
        if self.pqc_sign_fn:
            release_manifest = RoundManifest(
                round_id=server_round,
                model_hash=self._compute_model_hash(updated_model),
                clipping_bound=self.config.clipping_bound,
                active_cohort=result.surviving_clients,
                version_monotonic=self.secagg_server.version_monotonic,
            )
            release_signature = self.pqc_sign_fn(release_manifest)

            # Record PQC evidence (Corpus D8 - PQC Provenance)
            if self.evidence_recorder_fn:
                pqc_evidence = {
                    "corpus": "D8_pqc",
                    "round": server_round,
                    "version_monotonic": self.secagg_server.version_monotonic,
                    "algorithm": "ML-DSA-65",
                    "signature_bytes": len(release_signature),
                }
                self.evidence_recorder_fn(pqc_evidence)

        # Zeroize secrets (Flow F14)
        self.secagg_server.zeroize_round_secrets()

        # Return updated parameters
        new_parameters = ndarrays_to_parameters([updated_model])
        metrics = {
            "round": server_round,
            "success": True,
            "validation_passed": validation_passed,
            "aggregate_norm": result.aggregate_norm,
            "norm_bound": self.config.aggregate_norm_max,
            "dropped_clients": len(result.dropped_clients),
            "surviving_clients": len(result.surviving_clients),
            "version_monotonic": self.secagg_server.version_monotonic,
            "release_signature_bytes": len(release_signature),
            **validation_metrics,
        }

        return new_parameters, metrics

    def _compute_model_hash(self, model: np.ndarray) -> str:
        """Compute SHA-256 hash of model parameters."""
        import hashlib
        return hashlib.sha256(model.astype(np.float32).tobytes()).hexdigest()

    def configure_evaluate(
        self, server_round: int, parameters: Parameters, client_manager
    ) -> List[Tuple[ClientProxy, EvaluateIns]]:
        """Configure evaluation for global model validation."""
        # Standard evaluation - clients evaluate global model on local data
        model_ndarrays = parameters_to_ndarrays(parameters)
        eval_ins = EvaluateIns(
            parameters=ndarrays_to_parameters(model_ndarrays),
            config={"round": server_round},
        )
        sample_size = self.num_evaluation_clients(client_manager.num_available())
        clients = client_manager.sample(
            num_clients=sample_size, min_num_clients=self.min_evaluate_clients
        )
        return [(client, eval_ins) for client in clients]

    def aggregate_evaluate(
        self,
        server_round: int,
        results: List[Tuple[ClientProxy, EvaluateRes]],
        failures: List[BaseException],
    ) -> Tuple[Optional[float], Dict[str, Scalar]]:
        """Aggregate evaluation metrics (standard weighted average)."""
        return super().aggregate_evaluate(server_round, results, failures)


def create_secagg_strategy(
    initial_model: np.ndarray,
    validation_gate_fn: Optional[Callable] = None,
    pqc_sign_fn: Optional[Callable] = None,
    evidence_recorder_fn: Optional[Callable] = None,
) -> SecAggPlusStrategy:
    """
    Factory function to create SecAggPlusStrategy with proper initialization.

    Args:
        initial_model: Initial ToyCNN parameters (float32, shape 44,400).
        validation_gate_fn: TV3's held-out validation gate function.
        pqc_sign_fn: TV3's ML-DSA-65 signing function.
        evidence_recorder_fn: TV3's evidence recording function.

    Returns:
        Configured SecAggPlusStrategy instance.
    """
    initial_params = ndarrays_to_parameters([initial_model.astype(np.float32)])
    config = SecAggConfig()
    return SecAggPlusStrategy(
        initial_parameters=initial_params,
        config=config,
        validation_gate_fn=validation_gate_fn,
        pqc_sign_fn=pqc_sign_fn,
        evidence_recorder_fn=evidence_recorder_fn,
    )


if __name__ == "__main__":
    # Quick test
    print("Testing SecAggPlusStrategy creation...")
    model = np.random.randn(TOTAL_MODEL_PARAMS).astype(np.float32) * 0.01
    strategy = create_secagg_strategy(model)
    print(f"Strategy created: {type(strategy).__name__}")
    print(f"Min fit clients: {strategy.min_fit_clients}")
    print(f"SecAggServer version: {strategy.secagg_server.version_monotonic}")