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
from typing import Dict, List, Optional, Tuple, Any, Callable, Set
import warnings
import json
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
    HOSPITAL_CLIENTS,
)
from src.federation.server import (
    SecAggServer,
    SecAggRoundResult,
    RoundManifest,
    ClientStatus,
    _repository_commit_hash,
)
from src.federation._compat.evidence_compat import EVIDENCE_SOURCE, ZEROIZE_SOURCE
from src.federation._compat.gate_compat import VALIDATION_GATE_SOURCE
from src.federation._compat.pqc_compat import PQC_SOURCE


@dataclass
class SecAggConfig:
    """Configuration for SecAgg+ strategy."""
    fraction_fit: float = 1.0
    fraction_evaluate: float = 1.0
    # The staged protocol needs every enrolled public key before ShareKeys;
    # sampling only two clients would make the three-hospital cohort unable to
    # construct pairwise masks and would silently turn a real dropout into a
    # missing key exchange.
    min_fit_clients: int = 3
    min_evaluate_clients: int = 2
    min_available_clients: int = 3
    clipping_bound: float = L2_NORM_CLIPPING_BOUND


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
        validation_gate_fn: Optional[Callable[[np.ndarray], Tuple[bool, Dict[str, Any]]]] = None,
        manifest_sign_fn: Optional[Callable[[RoundManifest], bytes]] = None,
        release_sign_fn: Optional[Callable[[bytes, int, int, List[int]], Dict[str, Any]]] = None,
        release_accept_fn: Optional[Callable[[Dict[str, Any], bytes, bytes], int]] = None,
        evidence_recorder_fn: Optional[Callable[[Dict[str, Any]], None]] = None,
        zeroize_fn: Optional[Callable[[], None]] = None,
        data_source: str = "synthetic",
        # Backward-compatible F2 alias.  It is never used for F13.
        pqc_sign_fn: Optional[Callable[[RoundManifest], bytes]] = None,
    ):
        """
        Initialize SecAgg+ Strategy.

        Args:
            initial_parameters: Initial global model parameters from Flower.
            config: SecAgg+ configuration.
            validation_gate_fn: TV3's validation gate function (Flow F12).
                Takes candidate model (float32 array), returns (pass, metrics_dict).
            manifest_sign_fn: TV3's `sign_manifest` adapter for Flow F2.
            release_sign_fn: TV3's `sign_release` adapter for Flow F13.
            release_accept_fn: TV3's `accept_release` adapter for Flow F13.
            evidence_recorder_fn: TV3's evidence recording function.
                Takes evidence dict, writes to appropriate corpus.
            zeroize_fn: TV3's end-of-round zeroization callback.
            data_source: Evidence label, either ``synthetic`` or ``real``.
        """
        super().__init__(
            fraction_fit=config.fraction_fit if config else 1.0,
            fraction_evaluate=config.fraction_evaluate if config else 1.0,
            min_fit_clients=config.min_fit_clients if config else 3,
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

        if data_source not in {"synthetic", "real"}:
            raise ValueError("data_source must be 'synthetic' or 'real'")

        # TV3 integration hooks (callbacks)
        self.validation_gate_fn = validation_gate_fn
        if manifest_sign_fn is None and pqc_sign_fn is not None:
            warnings.warn(
                "pqc_sign_fn is deprecated; it is used only for F2 manifest signing",
                DeprecationWarning,
                stacklevel=2,
            )
        self.manifest_sign_fn = manifest_sign_fn or pqc_sign_fn
        self.release_sign_fn = release_sign_fn
        self.release_accept_fn = release_accept_fn
        self.evidence_recorder_fn = evidence_recorder_fn
        self.zeroize_fn = zeroize_fn
        self.data_source = data_source

        # Round tracking
        self.current_round = 0
        self.client_to_idx: Dict[str, int] = {}  # Flower CID -> our 1-indexed idx
        self._setup_client_mapping()

        # A Flower ``server_round`` carries one FitIns/FitRes exchange.  SecAgg+
        # needs several authenticated exchanges, so one logical training round
        # is represented by these physical Flower stages.  All structured data
        # below is serialized before it crosses the Flower boundary.
        self._protocol_stage = "advertise_keys"
        self._logical_round = 0
        self._phase_proxies: Dict[int, ClientProxy] = {}
        self._phase_expected: Set[int] = set()
        self._peer_public_keys: Dict[int, bytes] = {}
        self._envelopes_by_receiver: Dict[int, Dict[int, str]] = {}
        self._contributors: List[int] = []
        self._dropped_before_upload: List[int] = []
        self._unmask_expected: Set[int] = set()
        self._manifest: Optional[RoundManifest] = None
        self._manifest_signature = ""
        self._release_envelope: Optional[Dict[str, Any]] = None
        self._release_model: Optional[np.ndarray] = None

    @property
    def flower_rounds_per_logical_round(self) -> int:
        """Number of physical Flower rounds needed for one logical FL round."""

        # The release acknowledgement is a control-plane stage.  It is present
        # whenever F13 callbacks are configured, and is otherwise omitted.
        return 5 if self.release_sign_fn is not None else 4

    def _setup_client_mapping(self) -> None:
        """Map Flower client IDs to our fixed 1,2,3 indices."""
        # Expected client IDs from config
        expected_ids = [info["id"] for info in HOSPITAL_CLIENTS.values()]
        for idx, cid in enumerate(expected_ids, start=1):
            self.client_to_idx[cid] = idx

    def _zeroize_end_of_round(self) -> None:
        """Run TV1 cleanup and the optional TV3 zeroization hook."""

        self.secagg_server.zeroize_round_secrets()
        if self.zeroize_fn is not None:
            self.zeroize_fn()

    def configure_fit(
        self, server_round: int, parameters: Parameters, client_manager
    ) -> List[Tuple[ClientProxy, FitIns]]:
        """
        Configure one serialized SecAgg+ phase.

        Flower invokes this method once per physical server round.  The
        logical SecAgg+ round is therefore driven as:

        ``advertise_keys -> share_keys -> masked_input -> unmask -> release``.

        The last stage is omitted when no F13 release callbacks are supplied.
        """
        self.current_round = server_round

        if self._protocol_stage == "advertise_keys":
            self._logical_round += 1
            self._manifest = self.secagg_server.start_round(self._logical_round)
            signature = self.manifest_sign_fn(self._manifest) if self.manifest_sign_fn else b""
            self._manifest_signature = signature.hex()
            self._phase_proxies = {}
            self._phase_expected = set(range(1, self.secagg_server.n + 1))
            sample_size, min_num_clients = self.num_fit_clients(client_manager.num_available())
            clients = client_manager.sample(
                num_clients=sample_size,
                min_num_clients=min_num_clients,
            )
            fit_ins = FitIns(
                parameters=ndarrays_to_parameters([]),
                config={
                    "stage": "advertise_keys",
                    "round_id": self._manifest.round_id,
                    # Kept in the advertise message for backwards-compatible
                    # inspection tools; the client verifies the complete
                    # manifest during masked_input.
                    "model_hash": self._manifest.model_hash,
                    "clipping_bound": self._manifest.clipping_bound,
                    "version_monotonic": self._manifest.version_monotonic,
                    "manifest_signature": self._manifest_signature,
                },
            )
            return [(client, fit_ins) for client in clients]

        if self._protocol_stage == "share_keys":
            fit_ins = FitIns(
                parameters=ndarrays_to_parameters([]),
                config={
                    "stage": "share_keys",
                    "round_id": self._logical_round,
                    "peer_public_keys_json": json.dumps(
                        {str(idx): key.hex() for idx, key in sorted(self._peer_public_keys.items())},
                        sort_keys=True,
                    ),
                },
            )
            return self._fit_for_indices(fit_ins, self._phase_expected)

        if self._protocol_stage == "masked_input":
            if self._manifest is None:
                raise RuntimeError("MaskedInput configured without a round manifest")
            fit_ins = FitIns(
                parameters=ndarrays_to_parameters([self.secagg_server.get_global_model()]),
                config={
                    "stage": "masked_input",
                    "round_id": self._manifest.round_id,
                    "model_hash": self._manifest.model_hash,
                    "clipping_bound": self._manifest.clipping_bound,
                    "version_monotonic": self._manifest.version_monotonic,
                    "active_cohort_json": json.dumps(self._manifest.active_cohort),
                    "manifest_signature": self._manifest_signature,
                    "envelopes_json": "{}",  # replaced per client below
                },
            )
            configured: List[Tuple[ClientProxy, FitIns]] = []
            for idx in sorted(self._phase_expected):
                proxy = self._phase_proxies[idx]
                client_config = dict(fit_ins.config)
                client_config["envelopes_json"] = json.dumps(
                    {
                        str(sender): blob
                        for sender, blob in sorted(
                            self._envelopes_by_receiver.get(idx, {}).items()
                        )
                    },
                    sort_keys=True,
                )
                configured.append(
                    (
                        proxy,
                        FitIns(parameters=fit_ins.parameters, config=client_config),
                    )
                )
            return configured

        if self._protocol_stage == "unmask":
            fit_ins = FitIns(
                parameters=ndarrays_to_parameters([]),
                config={
                    "stage": "unmask",
                    "round_id": self._logical_round,
                    "contributors_json": json.dumps(self._contributors),
                    "dropped_before_json": json.dumps(self._dropped_before_upload),
                },
            )
            return self._fit_for_indices(fit_ins, self._unmask_expected)

        if self._protocol_stage == "release":
            if self._release_envelope is None or self._release_model is None:
                raise RuntimeError("Release configured without an accepted F13 envelope")
            fit_ins = FitIns(
                parameters=ndarrays_to_parameters([self._release_model]),
                config={
                    "stage": "release",
                    "round_id": self._logical_round,
                    "release_envelope_json": json.dumps(self._release_envelope, sort_keys=True),
                },
            )
            return self._fit_for_indices(fit_ins, self._unmask_expected)

        raise RuntimeError(f"Unknown SecAgg+ protocol stage: {self._protocol_stage}")

    def _fit_for_indices(
        self, fit_ins: FitIns, indices: Set[int]
    ) -> List[Tuple[ClientProxy, FitIns]]:
        """Return instructions only for proxies that completed the prior phase."""

        return [(self._phase_proxies[idx], fit_ins) for idx in sorted(indices)]

    def aggregate_fit(
        self,
        server_round: int,
        results: List[Tuple[ClientProxy, FitRes]],
        failures: List[BaseException],
    ) -> Tuple[Optional[Parameters], Dict[str, Scalar]]:
        """Consume one physical Flower phase or a legacy in-process upload."""

        # Existing unit/in-process callers submit masked vectors directly after
        # calling ``SecAggServer.start_round``.  Keep that API working while all
        # real Flower traffic uses the serialized stage machine below.
        if (
            self._protocol_stage == "advertise_keys"
            and self.secagg_server.round_phase.value == "masked_collection"
            and any("masked_vector_hex" in fit_res.metrics for _, fit_res in results)
        ):
            return self._aggregate_fit_legacy(server_round, results, failures)

        if self._protocol_stage == "advertise_keys":
            return self._aggregate_advertise_keys(results)
        if self._protocol_stage == "share_keys":
            return self._aggregate_share_keys(results)
        if self._protocol_stage == "masked_input":
            return self._aggregate_masked_input(results)
        if self._protocol_stage == "unmask":
            return self._aggregate_unmask(server_round, results, failures)
        if self._protocol_stage == "release":
            return self._aggregate_release(results, failures)
        raise RuntimeError(f"Unknown SecAgg+ protocol stage: {self._protocol_stage}")

    def _aggregate_advertise_keys(
        self, results: List[Tuple[ClientProxy, FitRes]]
    ) -> Tuple[Optional[Parameters], Dict[str, Scalar]]:
        """Collect public X25519 keys; no secret or share crosses this phase."""

        for proxy, fit_res in results:
            try:
                client_idx = int(fit_res.metrics["client_idx"])
                client_id = str(fit_res.metrics["client_id"])
                pk = bytes.fromhex(str(fit_res.metrics["pk_hex"]))
            except (KeyError, TypeError, ValueError) as exc:
                return self._abort_protocol(f"invalid advertise_keys response: {exc}")
            if client_idx not in self._phase_expected or len(pk) != 32:
                return self._abort_protocol("invalid client index or X25519 public key")
            if self.client_to_idx.get(client_id, client_idx) != client_idx:
                return self._abort_protocol("client_id/client_idx mapping mismatch")
            self._phase_proxies[client_idx] = proxy
            self._peer_public_keys[client_idx] = pk
            self.secagg_server.register_client_public_key(client_idx, pk)

        if set(self._peer_public_keys) != self._phase_expected:
            return self._abort_protocol(
                f"advertise_keys incomplete: got {sorted(self._peer_public_keys)}, "
                f"expected {sorted(self._phase_expected)}"
            )
        self._protocol_stage = "share_keys"
        return ndarrays_to_parameters([self.secagg_server.get_global_model()]), {
            "stage": "share_keys"
        }

    def _aggregate_share_keys(
        self, results: List[Tuple[ClientProxy, FitRes]]
    ) -> Tuple[Optional[Parameters], Dict[str, Scalar]]:
        """Relay authenticated opaque share envelopes without decrypting them."""

        self._envelopes_by_receiver = {idx: {} for idx in self._phase_expected}
        seen: Set[int] = set()
        for proxy, fit_res in results:
            try:
                sender = int(fit_res.metrics["client_id"] and fit_res.metrics.get("client_idx", 0))
                if not sender:
                    # TV2's handoff intentionally identifies this phase by the
                    # Flower client id only; use the proxy recorded in advertise.
                    sender = next(
                        idx for idx, known_proxy in self._phase_proxies.items()
                        if known_proxy is proxy
                    )
                raw = fit_res.metrics["envelopes_json"]
                envelopes = json.loads(raw) if isinstance(raw, str) else raw
            except (KeyError, TypeError, ValueError, StopIteration, json.JSONDecodeError) as exc:
                return self._abort_protocol(f"invalid share_keys response: {exc}")
            if sender not in self._phase_expected or not isinstance(envelopes, dict):
                return self._abort_protocol("invalid share_keys sender or envelope map")
            seen.add(sender)
            for receiver_raw, blob in envelopes.items():
                receiver = int(receiver_raw)
                if receiver not in self._phase_expected or not isinstance(blob, str):
                    return self._abort_protocol("invalid share envelope routing")
                # Validate hex here, but keep ciphertext opaque.
                try:
                    bytes.fromhex(blob)
                except ValueError as exc:
                    return self._abort_protocol(f"invalid share envelope encoding: {exc}")
                self._envelopes_by_receiver[receiver][sender] = blob

        if seen != self._phase_expected:
            return self._abort_protocol(
                f"share_keys incomplete: got {sorted(seen)}, expected {sorted(self._phase_expected)}"
            )
        self._protocol_stage = "masked_input"
        return ndarrays_to_parameters([self.secagg_server.get_global_model()]), {
            "stage": "masked_input"
        }

    def _aggregate_masked_input(
        self, results: List[Tuple[ClientProxy, FitRes]]
    ) -> Tuple[Optional[Parameters], Dict[str, Scalar]]:
        """Collect only public masked vectors (F7), then open F9 explicitly."""

        received: Set[int] = set()
        for proxy, fit_res in results:
            try:
                client_idx = int(fit_res.metrics["client_id"] and fit_res.metrics.get("client_idx", 0))
            except (KeyError, TypeError, ValueError):
                client_idx = 0
            if not client_idx:
                client_id = str(fit_res.metrics.get("client_id", ""))
                client_idx = self.client_to_idx.get(client_id, 0)
            if client_idx not in self._phase_expected:
                return self._abort_protocol("masked_input contains an unknown client")
            try:
                masked = np.frombuffer(
                    bytes.fromhex(str(fit_res.metrics["masked_vector_hex"])),
                    dtype="<u8",
                ).astype(np.uint64)
                cohort_raw = fit_res.metrics.get("masking_cohort_json", "[]")
                cohort = json.loads(cohort_raw) if isinstance(cohort_raw, str) else cohort_raw
                delta_norm = float(fit_res.metrics.get("delta_norm", 0.0))
            except (KeyError, TypeError, ValueError, json.JSONDecodeError) as exc:
                return self._abort_protocol(f"invalid masked_input response: {exc}")
            if masked.shape != (TOTAL_MODEL_PARAMS,) or not isinstance(cohort, list):
                return self._abort_protocol("masked vector or masking cohort has invalid shape")
            self._phase_proxies[client_idx] = proxy
            self.secagg_server.receive_masked_update(
                client_idx=client_idx,
                masked_vector=masked,
                delta_norm=delta_norm,
                masking_cohort=cohort,
            )
            received.add(client_idx)

        missing = sorted(self._phase_expected - received)
        for client_idx in missing:
            self.secagg_server.report_client_dropout(client_idx)
        self._contributors = sorted(received)
        self._dropped_before_upload = missing
        try:
            self._unmask_expected = set(self.secagg_server.begin_unmasking())
        except RuntimeError as exc:
            return self._abort_protocol(f"unmasking cannot begin: {exc}")
        self._protocol_stage = "unmask"
        return ndarrays_to_parameters([self.secagg_server.get_global_model()]), {
            "stage": "unmask",
            "contributors": len(self._contributors),
        }

    def _aggregate_unmask(
        self,
        server_round: int,
        results: List[Tuple[ClientProxy, FitRes]],
        failures: List[BaseException],
    ) -> Tuple[Optional[Parameters], Dict[str, Scalar]]:
        """Open F9, collect per-submitter shares, and finish F8--F13."""

        seen: Set[int] = set()
        from src.crypto.shamir_math import ShamirShare

        for proxy, fit_res in results:
            client_id = str(fit_res.metrics.get("client_id", ""))
            client_idx = self.client_to_idx.get(client_id)
            if client_idx is None:
                continue
            if client_idx not in self._unmask_expected:
                continue
            try:
                raw_self = fit_res.metrics.get("unmasking_self_seed_shares_json", "{}")
                raw_pair = fit_res.metrics.get("unmasking_pairwise_seed_shares_json", "{}")
                self_map = json.loads(raw_self) if isinstance(raw_self, str) else raw_self
                pair_map = json.loads(raw_pair) if isinstance(raw_pair, str) else raw_pair
                self_shares = {
                    int(owner): ShamirShare(x=int(data["x"]), y=int(data["y"]))
                    for owner, data in self_map.items()
                }
                pairwise_shares = {
                    tuple(int(part) for part in key.split(":", 1)): ShamirShare(
                        x=int(data["x"]), y=int(data["y"])
                    )
                    for key, data in pair_map.items()
                }
            except (KeyError, TypeError, ValueError, json.JSONDecodeError) as exc:
                return self._abort_protocol(f"invalid unmask response: {exc}")
            self.secagg_server.submit_unmasking_shares(
                submitter_idx=client_idx,
                self_seed_shares=self_shares,
                pairwise_seed_shares=pairwise_shares,
            )
            seen.add(client_idx)
            self._phase_proxies[client_idx] = proxy

        for client_idx in sorted(self._unmask_expected - seen):
            self.secagg_server.report_client_dropout(client_idx)

        result = self.secagg_server.perform_secure_aggregation()
        return self._finish_aggregation(server_round, result)

    def _aggregate_release(
        self,
        results: List[Tuple[ClientProxy, FitRes]],
        failures: List[BaseException],
    ) -> Tuple[Optional[Parameters], Dict[str, Scalar]]:
        """Collect hospital release acknowledgements and start the next round."""

        accepted = 0
        expected_version = int(self.secagg_server.version_monotonic)
        for _, fit_res in results:
            if int(fit_res.metrics.get("accepted_version", -1)) == expected_version:
                accepted += 1
        missing = len(self._unmask_expected) - accepted
        model = self.secagg_server.get_global_model()
        self._protocol_stage = "advertise_keys"
        self._phase_expected = set()
        self._unmask_expected = set()
        self._release_envelope = None
        self._release_model = None
        return ndarrays_to_parameters([model]), {
            "stage": "release",
            "accepted_clients": accepted,
            "missing_clients": max(0, missing),
            "version_monotonic": expected_version,
        }

    def _finish_aggregation(
        self, server_round: int, result: SecAggRoundResult
    ) -> Tuple[Optional[Parameters], Dict[str, Scalar]]:
        """Apply the existing F10--F14 admission/release logic to a staged result."""

        if self.evidence_recorder_fn:
            evidence = self.secagg_server.get_round_evidence(result)
            evidence["corpus"] = "D3_secagg"
            evidence["data_source"] = self.data_source
            evidence.setdefault("dependency_source", {}).update(
                {"ValidationGate": VALIDATION_GATE_SOURCE, "CorpusRecorder": EVIDENCE_SOURCE,
                 "zeroize": ZEROIZE_SOURCE}
            )
            self.evidence_recorder_fn(evidence)

        if not result.success:
            current = self.secagg_server.get_global_model()
            self._zeroize_end_of_round()
            self._protocol_stage = "advertise_keys"
            return ndarrays_to_parameters([current]), {
                "round": self._logical_round,
                "success": False,
                "aggregate_norm": result.aggregate_norm,
                "norm_bound": result.norm_bound,
                "dropped_clients": len(result.dropped_clients),
                "error": result.error_message or "aggregation failed",
            }

        candidate = result.candidate_model
        if candidate is None:
            return self._abort_protocol("successful aggregation returned no candidate model")
        previous = self.secagg_server.get_global_model().copy()
        previous_hash = self._compute_model_hash(previous)
        candidate_hash = self._compute_model_hash(candidate)
        validation_passed = False
        validation_metrics: Dict[str, Any] = {
            "decision": "REJECT",
            "previous_model_hash": previous_hash,
            "candidate_model_hash": candidate_hash,
            "version_before": self.secagg_server.version_monotonic,
        }
        if self.validation_gate_fn is not None:
            validation_passed, validation_metrics = self.secagg_server.validate_and_maybe_commit(
                candidate, self.validation_gate_fn
            )
        validation_metrics = dict(validation_metrics)
        if self.evidence_recorder_fn:
            self.evidence_recorder_fn({
                "corpus": "D7_robustness", "round": server_round,
                "commit_hash": _repository_commit_hash(), **validation_metrics,
                "validation_passed": bool(validation_passed), "data_source": self.data_source,
                "dependency_source": {"ValidationGate": VALIDATION_GATE_SOURCE,
                                       "CorpusRecorder": EVIDENCE_SOURCE},
            })
        if not validation_passed:
            self._zeroize_end_of_round()
            self._protocol_stage = "advertise_keys"
            return ndarrays_to_parameters([previous]), {
                "round": server_round, "success": False, "validation_passed": False,
                "decision": "REJECT", "aggregate_norm": result.aggregate_norm,
                "norm_bound": result.norm_bound, "dropped_clients": len(result.dropped_clients),
                "surviving_clients": len(result.surviving_clients),
                "version_monotonic": self.secagg_server.version_monotonic,
                "previous_model_hash": previous_hash, "candidate_model_hash": candidate_hash,
                **validation_metrics,
            }

        updated = self.secagg_server.get_global_model()
        release_envelope: Optional[Dict[str, Any]] = None
        if self.release_sign_fn is not None:
            if self.release_accept_fn is None:
                self.secagg_server.restore_committed_state(
                    previous, int(validation_metrics["version_before"])
                )
                return self._abort_protocol("release_accept_fn is required with release_sign_fn")
            model_bytes = updated.astype(np.float32).tobytes()
            previous_bytes = previous.astype(np.float32).tobytes()
            try:
                # A client that uploaded before dropping is still a contributor
                # and must be included in the signed ModelRelease cohort.
                release_envelope = self.release_sign_fn(
                    model_bytes, server_round, self.secagg_server.version_monotonic,
                    result.contributing_clients,
                )
                self.release_accept_fn(release_envelope, model_bytes, previous_bytes)
            except Exception as exc:
                self.secagg_server.restore_committed_state(
                    previous, int(validation_metrics["version_before"])
                )
                return self._abort_protocol(f"F13 release acceptance failed: {exc}")
            if self.evidence_recorder_fn:
                self.evidence_recorder_fn({
                    "corpus": "D8_pqc", "round": server_round,
                    "commit_hash": _repository_commit_hash(),
                    "version_monotonic": self.secagg_server.version_monotonic,
                    "algorithm": "ML-DSA-65",
                    "signature_bytes": len(release_envelope.get("signature", "")) // 2,
                    "model_hash": self._compute_model_hash(updated),
                    "contributing_clients": result.contributing_clients,
                    "data_source": self.data_source,
                    "dependency_source": {"PQCProvenance": PQC_SOURCE,
                                           "CorpusRecorder": EVIDENCE_SOURCE},
                })
            self._release_envelope = release_envelope
            self._release_model = updated.copy()
            self._unmask_expected = set(result.surviving_clients)
            self._zeroize_end_of_round()
            self._protocol_stage = "release"
        else:
            self._zeroize_end_of_round()
            self._protocol_stage = "advertise_keys"

        return ndarrays_to_parameters([updated]), {
            "round": server_round, "success": True, "validation_passed": True,
            "aggregate_norm": result.aggregate_norm, "norm_bound": result.norm_bound,
            "dropped_clients": len(result.dropped_clients),
            "surviving_clients": len(result.surviving_clients),
            "contributing_clients": len(result.contributing_clients),
            "version_monotonic": self.secagg_server.version_monotonic,
            "release_signature_bytes": (
                len(release_envelope.get("signature", "")) // 2
                if release_envelope is not None else 0
            ),
            **validation_metrics,
        }

    def _abort_protocol(
        self, reason: str
    ) -> Tuple[Optional[Parameters], Dict[str, Scalar]]:
        """Fail closed and leave the committed model/version untouched."""

        current = self.secagg_server.get_global_model()
        self._zeroize_end_of_round()
        self._protocol_stage = "advertise_keys"
        self._phase_expected = set()
        self._unmask_expected = set()
        self._release_envelope = None
        self._release_model = None
        return ndarrays_to_parameters([current]), {"success": False, "error": reason}

    def _aggregate_fit_legacy(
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

            # Extract only public F7 collection data.  Legacy full share
            # fields are intentionally ignored: shares belong to F9.
            masked_vector_hex = fit_res.metrics.get("masked_vector_hex")
            delta_norm = fit_res.metrics.get("delta_norm", 0.0)
            masking_cohort = fit_res.metrics.get("masking_cohort", self.secagg_server.active_cohort)
            if isinstance(masking_cohort, str):
                masking_cohort = json.loads(masking_cohort)

            if masked_vector_hex is None:
                # Client failed to provide masked vector - treat as dropout
                self.secagg_server.report_client_dropout(client_idx)
                continue

            # Reconstruct masked vector from hex
            masked_vector = np.frombuffer(bytes.fromhex(masked_vector_hex), dtype="<u8").astype(np.uint64)

            # Register only y_i during MaskedCollection (F7).
            self.secagg_server.receive_masked_update(
                client_idx=client_idx,
                masked_vector=masked_vector,
                delta_norm=delta_norm,
                masking_cohort=masking_cohort,
            )

        # Handle failures as dropouts
        for failure in failures:
            # In practice, we'd need to map failure to client index
            # For now, we rely on missing results to detect dropouts
            pass

        # Open the explicit F9 phase before accepting any recovery material.
        # New clients may provide one share per live submitter under these
        # separate metrics fields; the old full-share fields are rejected by
        # design and are never forwarded to the server.
        try:
            live_clients = self.secagg_server.begin_unmasking()
            from src.crypto.shamir_math import ShamirShare

            for client_proxy, fit_res in results:
                client_id = fit_res.metrics.get("client_id", "")
                client_idx = self.client_to_idx.get(client_id)
                if client_idx not in live_clients:
                    continue

                raw_self = fit_res.metrics.get(
                    "unmasking_self_seed_shares_json",
                    fit_res.metrics.get("unmasking_self_seed_shares", {}),
                )
                raw_pairwise = fit_res.metrics.get(
                    "unmasking_pairwise_seed_shares_json",
                    fit_res.metrics.get("unmasking_pairwise_seed_shares", {}),
                )
                if isinstance(raw_self, str):
                    raw_self = json.loads(raw_self)
                if isinstance(raw_pairwise, str):
                    raw_pairwise = json.loads(raw_pairwise)
                self_shares = {
                    int(owner): ShamirShare(x=data["x"], y=data["y"])
                    for owner, data in raw_self.items()
                }
                pairwise_shares = {}
                for pair_key, data in raw_pairwise.items():
                    if isinstance(pair_key, str):
                        owner, dropped = (int(part) for part in pair_key.split(":", 1))
                    else:
                        owner, dropped = pair_key
                    pairwise_shares[(owner, dropped)] = ShamirShare(
                        x=data["x"], y=data["y"]
                    )
                if self_shares or pairwise_shares:
                    self.secagg_server.submit_unmasking_shares(
                        submitter_idx=client_idx,
                        self_seed_shares=self_shares,
                        pairwise_seed_shares=pairwise_shares,
                    )
        except (RuntimeError, ValueError) as exc:
            return None, {"error": f"F9 unmasking setup failed: {exc}"}

        # Perform SecAgg+ aggregation after the two phases are explicit.
        result: SecAggRoundResult = self.secagg_server.perform_secure_aggregation()

        # Record evidence (Corpus D3 - SecAgg+ Protocol)
        if self.evidence_recorder_fn:
            evidence = self.secagg_server.get_round_evidence(result)
            evidence["corpus"] = "D3_secagg"
            evidence["data_source"] = self.data_source
            evidence.setdefault("dependency_source", {}).update(
                {
                    "ValidationGate": VALIDATION_GATE_SOURCE,
                    "CorpusRecorder": EVIDENCE_SOURCE,
                    "zeroize": ZEROIZE_SOURCE,
                }
            )
            self.evidence_recorder_fn(evidence)

        if not result.success:
            # Aggregation failed (norm check failed or no survivors)
            metrics = {
                "round": server_round,
                "success": False,
                "aggregate_norm": result.aggregate_norm,
                "norm_bound": result.norm_bound,
                "dropped_clients": len(result.dropped_clients),
                "error": result.error_message,
            }
            self._zeroize_end_of_round()
            return None, metrics

        # F11 produces a candidate only.  The committed model and version are
        # still the pre-round values until F12 admits this candidate.
        candidate_model = result.candidate_model
        if candidate_model is None:
            self._zeroize_end_of_round()
            return None, {"error": "Successful aggregation returned no candidate model"}
        previous_model = self.secagg_server.get_global_model().copy()
        previous_hash = self._compute_model_hash(previous_model)
        candidate_hash = self._compute_model_hash(candidate_model)

        # Validation Gate (Flow F12) - TV3 responsibility
        validation_passed = True
        validation_metrics = {
            "decision": "ADMIT",
            "previous_model_hash": previous_hash,
            "candidate_model_hash": candidate_hash,
            "version_before": self.secagg_server.version_monotonic,
        }
        if self.validation_gate_fn:
            validation_passed, validation_metrics = self.secagg_server.validate_and_maybe_commit(
                candidate_model,
                self.validation_gate_fn,
            )
        else:
            # A missing F12 callback is fail-closed: an unvalidated candidate
            # must never become the committed model or reach F13 release.
            validation_passed = False
            validation_metrics.update(
                {
                    "decision": "REJECT",
                    "reason": "F12 ValidationGate callback is required before commit",
                }
            )

        # Record validation evidence (Corpus D7 - Robustness).
        if self.evidence_recorder_fn:
            val_evidence = {
                "corpus": "D7_robustness",
                "round": server_round,
                "commit_hash": _repository_commit_hash(),
                **validation_metrics,
                "validation_passed": validation_passed,
                "data_source": self.data_source,
                "dependency_source": {
                    "ValidationGate": VALIDATION_GATE_SOURCE,
                    "CorpusRecorder": EVIDENCE_SOURCE,
                },
            }
            self.evidence_recorder_fn(val_evidence)

        if not validation_passed:
            # Reject: candidate was never committed, so returning the current
            # model is a real rollback-safe operation, not a restoration hack.
            self._zeroize_end_of_round()
            metrics = {
                "round": server_round,
                "success": False,
                "validation_passed": False,
                "decision": "REJECT",
                "aggregate_norm": result.aggregate_norm,
                "norm_bound": result.norm_bound,
                "dropped_clients": len(result.dropped_clients),
                "surviving_clients": len(result.surviving_clients),
                "version_monotonic": self.secagg_server.version_monotonic,
                "previous_model_hash": previous_hash,
                "candidate_model_hash": candidate_hash,
                **validation_metrics,
            }
            return ndarrays_to_parameters([previous_model]), metrics

        # F12 ADMIT has committed and advanced the version exactly once.
        # F13 signs only this committed model below.
        updated_model = self.secagg_server.get_global_model()

        # Model Release & PQC Signing (Flow F13) - TV3 responsibility
        release_envelope: Optional[Dict[str, Any]] = None
        if self.release_sign_fn:
            if self.release_accept_fn is None:
                self.secagg_server.restore_committed_state(
                    previous_model,
                    int(validation_metrics["version_before"]),
                )
                self._zeroize_end_of_round()
                return None, {"error": "release_accept_fn is required with release_sign_fn"}
            release_model_bytes = updated_model.astype(np.float32).tobytes()
            previous_model_bytes = previous_model.astype(np.float32).tobytes()
            try:
                release_envelope = self.release_sign_fn(
                    release_model_bytes,
                    server_round,
                    self.secagg_server.version_monotonic,
                    result.contributing_clients,
                )
                self.release_accept_fn(
                    release_envelope,
                    release_model_bytes,
                    previous_model_bytes,
                )
            except Exception as exc:
                self.secagg_server.restore_committed_state(
                    previous_model,
                    int(validation_metrics["version_before"]),
                )
                if self.evidence_recorder_fn:
                    self.evidence_recorder_fn(
                        {
                            "corpus": "D8_pqc",
                            "round": server_round,
                            "commit_hash": _repository_commit_hash(),
                            "decision": "REJECT",
                            "reason": f"release acceptance failed: {exc}",
                            "data_source": self.data_source,
                            "dependency_source": {"PQCProvenance": PQC_SOURCE},
                        }
                    )
                self._zeroize_end_of_round()
                return None, {
                    "error": f"F13 release acceptance failed: {exc}",
                    "validation_passed": True,
                    "decision": "REJECT",
                    "version_monotonic": self.secagg_server.version_monotonic,
                }

            # Record PQC evidence (Corpus D8 - PQC Provenance)
            if self.evidence_recorder_fn:
                pqc_evidence = {
                    "corpus": "D8_pqc",
                    "round": server_round,
                    "commit_hash": _repository_commit_hash(),
                    "version_monotonic": self.secagg_server.version_monotonic,
                    "algorithm": "ML-DSA-65",
                    "signature_bytes": len(release_envelope.get("signature", "")) // 2,
                    "model_hash": self._compute_model_hash(updated_model),
                    "data_source": self.data_source,
                    "dependency_source": {
                        "PQCProvenance": PQC_SOURCE,
                        "CorpusRecorder": EVIDENCE_SOURCE,
                    },
                }
                self.evidence_recorder_fn(pqc_evidence)

        # Zeroize secrets (Flow F14)
        self._zeroize_end_of_round()

        # Return updated parameters
        new_parameters = ndarrays_to_parameters([updated_model])
        metrics = {
            "round": server_round,
            "success": True,
            "validation_passed": validation_passed,
            "aggregate_norm": result.aggregate_norm,
            "norm_bound": result.norm_bound,
            "dropped_clients": len(result.dropped_clients),
            "surviving_clients": len(result.surviving_clients),
            "version_monotonic": self.secagg_server.version_monotonic,
            "release_signature_bytes": (
                len(release_envelope.get("signature", "")) // 2
                if release_envelope is not None
                else 0
            ),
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
        """Evaluate only after a logical round's release acknowledgement."""

        # Intermediate protocol phases are not model-evaluation rounds.  An
        # empty list avoids sending local evaluation traffic between key/share
        # exchanges while remaining compatible with Flower's Strategy API.
        if self._logical_round == 0 or self._protocol_stage != "advertise_keys":
            return []
        # Standard evaluation - clients evaluate global model on local data
        model_ndarrays = parameters_to_ndarrays(parameters)
        eval_ins = EvaluateIns(
            parameters=ndarrays_to_parameters(model_ndarrays),
            config={"round": server_round},
        )
        sample_size, min_num_clients = self.num_evaluation_clients(client_manager.num_available())
        clients = client_manager.sample(
            num_clients=sample_size,
            min_num_clients=min_num_clients,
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
    manifest_sign_fn: Optional[Callable] = None,
    release_sign_fn: Optional[Callable] = None,
    release_accept_fn: Optional[Callable] = None,
    evidence_recorder_fn: Optional[Callable] = None,
    zeroize_fn: Optional[Callable] = None,
    data_source: str = "synthetic",
    pqc_sign_fn: Optional[Callable] = None,
) -> SecAggPlusStrategy:
    """
    Factory function to create SecAggPlusStrategy with proper initialization.

    Args:
        initial_model: Initial ToyCNN parameters (float32, shape 44,400).
        validation_gate_fn: TV3's held-out validation gate function.
        manifest_sign_fn: TV3's F2 `sign_manifest` adapter.
        release_sign_fn: TV3's F13 `sign_release` adapter.
        release_accept_fn: TV3's F13 `accept_release` adapter.
        evidence_recorder_fn: TV3's evidence recording function.
        zeroize_fn: TV3's end-of-round zeroization callback.
        data_source: Evidence data label.

    Returns:
        Configured SecAggPlusStrategy instance.
    """
    initial_params = ndarrays_to_parameters([initial_model.astype(np.float32)])
    config = SecAggConfig()
    return SecAggPlusStrategy(
        initial_parameters=initial_params,
        config=config,
        validation_gate_fn=validation_gate_fn,
        manifest_sign_fn=manifest_sign_fn,
        release_sign_fn=release_sign_fn,
        release_accept_fn=release_accept_fn,
        zeroize_fn=zeroize_fn,
        data_source=data_source,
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
