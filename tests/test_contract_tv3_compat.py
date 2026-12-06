"""Contract tests for TV1's boundaries to TV3 modules.

These tests remain valid with the loud TV1 stubs, and become a direct check
that the real TV3 implementations keep the same callable signatures.
"""

from __future__ import annotations

import inspect

from src.federation._compat.evidence_compat import record_event, zeroize
from src.federation._compat.gate_compat import ValidationGate, check_aggregate
from src.federation._compat.pqc_compat import (
    accept_release,
    sign_manifest,
    sign_release,
    verify_manifest,
)


def _parameter_names(callable_object: object) -> list[str]:
    return list(inspect.signature(callable_object).parameters)


def test_contract_check_aggregate_preserves_tv3_tuple() -> None:
    assert _parameter_names(check_aggregate) == ["total", "contributors"]


def test_contract_validation_gate_uses_evaluation_harness_shape() -> None:
    assert _parameter_names(ValidationGate.__init__) == [
        "self",
        "reference",
        "clean",
        "trigger",
    ]
    assert _parameter_names(ValidationGate.__call__) == ["self", "candidate"]


def test_contract_pqc_domain_and_rollback_signatures() -> None:
    assert _parameter_names(sign_manifest) == ["manifest", "secret_key"]
    assert _parameter_names(verify_manifest) == [
        "manifest",
        "signature",
        "model",
        "public_key",
        "expected_round",
        "expected_version",
    ]
    assert _parameter_names(sign_release) == [
        "model",
        "round_id",
        "version",
        "cohort",
        "secret_key",
    ]
    assert _parameter_names(accept_release) == [
        "database",
        "envelope",
        "model",
        "public_key",
        "expected_base",
    ]


def test_contract_evidence_and_zeroize_signatures() -> None:
    assert _parameter_names(record_event) == ["event"]
    assert _parameter_names(zeroize) == ["buffer"]
