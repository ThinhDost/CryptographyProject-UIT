"""TV3 ML-DSA provenance compatibility boundary for TV1."""

from __future__ import annotations

import warnings
from pathlib import Path
from typing import Any, Optional


try:
    from src.pqc.provenance import (
        accept_release as accept_release,
        sign_manifest as sign_manifest,
        sign_release as sign_release,
        verify_manifest as verify_manifest,
    )

    PQC_SOURCE = "real"
    PQC_IMPORT_ERROR: Optional[str] = None
except ImportError as exc:
    PQC_SOURCE = "stub"
    PQC_IMPORT_ERROR = str(exc)
    warnings.warn(
        "[STUB] PQC provenance APIs thay cho src.pqc.provenance – chưa tích hợp; "
        f"import error: {exc}",
        RuntimeWarning,
        stacklevel=2,
    )

    def _unavailable(*args: Any, **kwargs: Any) -> Any:
        # TODO(TV3-03): thay bằng bản thật khi có
        raise RuntimeError("[STUB] ML-DSA provenance is unavailable")

    def sign_manifest(manifest: Any, secret_key: bytes) -> bytes:
        return _unavailable(manifest, secret_key)

    def verify_manifest(
        manifest: Any,
        signature: bytes,
        model: bytes,
        public_key: bytes,
        expected_round: int,
        expected_version: int,
    ) -> bool:
        return _unavailable(manifest, signature, model, public_key, expected_round, expected_version)

    def sign_release(
        model: bytes,
        round_id: int,
        version: int,
        cohort: list[int],
        secret_key: bytes,
    ) -> dict[str, Any]:
        return _unavailable(model, round_id, version, cohort, secret_key)

    def accept_release(
        database: Path,
        envelope: dict[str, Any],
        model: bytes,
        public_key: bytes,
        *,
        expected_base: Optional[bytes] = None,
    ) -> int:
        return _unavailable(database, envelope, model, public_key, expected_base=expected_base)
