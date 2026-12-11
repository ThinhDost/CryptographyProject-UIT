"""Local gRPC integration test for the staged SecAgg+ Flower strategy.

The test uses deterministic in-memory hospital trainers so it exercises the
actual Flower transport and serialization without downloading MedMNIST.  Set
``RUN_FLOWER_GRPC=1`` to include it in the regular suite; it is opt-in because
starting a local gRPC server is intentionally slower than unit tests.
"""

from __future__ import annotations

import os
import socket
import threading

import numpy as np
import pytest
import torch

flwr = pytest.importorskip("flwr")

from src.common.config import TOTAL_MODEL_PARAMS
from src.federation.client import FlowerHospitalClient
from src.federation.strategy import SecAggPlusStrategy
from flwr.common import ndarrays_to_parameters


pytestmark = pytest.mark.integration


class _FakeHospital:
    """Minimal CPU trainer implementing the TV2 client surface."""

    def __init__(self, client_id: str, client_idx: int) -> None:
        self.client_id = client_id
        self.client_idx = client_idx
        self.num_samples = 1
        self.parameters = torch.zeros(TOTAL_MODEL_PARAMS, dtype=torch.float32)
        self.partition = self

    def get_parameters(self) -> torch.Tensor:
        return self.parameters.detach().clone()

    def set_parameters(self, parameters: torch.Tensor) -> None:
        self.parameters = parameters.detach().clone().float()

    def fit(self, global_parameters: torch.Tensor, **_: object):
        initial = global_parameters.detach().clone().float()
        delta = torch.zeros_like(initial)
        delta[self.client_idx - 1] = 0.01 * self.client_idx
        updated = initial + delta
        self.parameters = updated.clone()
        return updated, delta, {"train_loss": 0.0, "train_acc": 100.0}

    def evaluate(self, _loader):
        return 0.0, 100.0

    def get_dataloader(self, **_):
        return []


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


@pytest.mark.skipif(
    os.environ.get("RUN_FLOWER_GRPC") != "1",
    reason="set RUN_FLOWER_GRPC=1 to run the local gRPC integration test",
)
def test_one_secagg_round_over_real_flower_grpc() -> None:
    port = _free_port()
    address = f"127.0.0.1:{port}"
    initial = np.zeros(TOTAL_MODEL_PARAMS, dtype=np.float32)
    evidence: list[dict] = []
    strategy = SecAggPlusStrategy(
        initial_parameters=ndarrays_to_parameters([initial]),
        validation_gate_fn=lambda _candidate: (True, {"decision": "ADMIT"}),
        evidence_recorder_fn=lambda event: evidence.append(event),
        data_source="real",
    )
    client_errors: list[BaseException] = []
    client_threads = []
    for idx, client_id in enumerate(
        ("hospital_bach_mai", "hospital_cho_ray", "hospital_hue"), start=1
    ):
        client = FlowerHospitalClient(_FakeHospital(client_id, idx), idx, local_epochs=1)

        def run_client(c=client) -> None:
            try:
                flwr.client.start_client(
                    server_address=address,
                    client=c.to_client(),
                    insecure=True,
                )
            except BaseException as exc:  # pragma: no cover - reported by caller
                client_errors.append(exc)

        thread = threading.Thread(target=run_client, daemon=True)
        thread.start()
        client_threads.append(thread)

    # Flower's compatibility server installs signal handlers, so it must run
    # on the test's main thread.  Clients can wait for the gRPC endpoint while
    # the server starts below.
    flwr.server.start_server(
        server_address=address,
        config=flwr.server.ServerConfig(num_rounds=4),
        strategy=strategy,
    )
    for thread in client_threads:
        thread.join(timeout=30)
        assert not thread.is_alive(), "Flower client did not exit after the server"
    assert not client_errors, client_errors
    assert strategy._protocol_stage == "advertise_keys"
    assert strategy.secagg_server.version_monotonic == 2
    expected = np.array([0.01, 0.02, 0.03], dtype=np.float32) / 3.0
    np.testing.assert_allclose(strategy.secagg_server.get_global_model()[:3], expected, atol=1e-6)
    d3 = next(event for event in evidence if event.get("corpus") == "D3_secagg")
    assert d3["contributing_clients"] == [1, 2, 3]
    assert d3["dropped_clients"] == []
