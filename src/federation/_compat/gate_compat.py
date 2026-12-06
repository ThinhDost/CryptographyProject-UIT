"""TV3 robustness compatibility boundary used by the TV1 server.

The real module is imported first.  The fallback preserves the F10 bound
semantics and refuses to fake an F12 validation decision.
"""

from __future__ import annotations

import warnings
from typing import Any, Optional

import numpy as np

from src.common.config import (
    L2_NORM_CLIPPING_BOUND,
    NUM_CLIENTS_N,
    THRESHOLD_T,
    TOTAL_MODEL_PARAMS,
)


try:
    from src.robustness.validation_gate import check_aggregate as _real_check_aggregate

    CHECK_AGGREGATE_SOURCE = "real"
    CHECK_AGGREGATE_IMPORT_ERROR: Optional[str] = None
except ImportError as exc:
    _real_check_aggregate = None
    CHECK_AGGREGATE_SOURCE = "stub"
    CHECK_AGGREGATE_IMPORT_ERROR = str(exc)
    warnings.warn(
        "[STUB] check_aggregate thay cho src.robustness.validation_gate – chưa tích hợp; "
        f"import error: {exc}",
        RuntimeWarning,
        stacklevel=2,
    )


def check_aggregate(total: np.ndarray, contributors: int) -> tuple[bool, float, float]:
    """Return ``(passed, norm, bound)`` for the pre-average F10 total.

    The tuple is the frozen TV3 contract.  The adapter keeps the norm and
    dynamic bound available to the server so D3 evidence records the exact
    values checked by TV3, rather than recomputing or hard-coding them.
    """

    if _real_check_aggregate is not None:
        result: Any = _real_check_aggregate(total, contributors)
        if isinstance(result, (tuple, list)) and len(result) == 3:
            passed, norm, bound = result
            return bool(passed), float(norm), float(bound)
        # Keep compatibility with an older TV3 boolean-only implementation
        # while preserving the current tuple contract for TV1 callers.
        norm = float(np.linalg.norm(total.astype(np.float64)))
        bound = float(contributors * L2_NORM_CLIPPING_BOUND)
        return bool(result), norm, bound

    # TODO(TV3-01): thay bằng bản thật khi có
    if type(contributors) is not int or not THRESHOLD_T <= contributors <= NUM_CLIENTS_N:
        raise ValueError("contributors is outside the configured cohort bounds")
    if total.shape != (TOTAL_MODEL_PARAMS,) or total.dtype.kind != "f":
        raise ValueError("total must be a floating-point model vector")
    if not np.isfinite(total).all():
        raise ValueError("total contains NaN or infinity")
    norm = float(np.linalg.norm(total.astype(np.float64)))
    bound = float(contributors * L2_NORM_CLIPPING_BOUND)
    return norm <= bound + 1e-6, norm, bound


try:
    from src.robustness.evaluation_harness import ValidationGate as ValidationGate

    VALIDATION_GATE_SOURCE = "real"
    VALIDATION_GATE_IMPORT_ERROR: Optional[str] = None
except ImportError as exc:
    VALIDATION_GATE_SOURCE = "stub"
    VALIDATION_GATE_IMPORT_ERROR = str(exc)
    warnings.warn(
        "[STUB] ValidationGate thay cho src.robustness.evaluation_harness – chưa tích hợp; "
        f"import error: {exc}",
        RuntimeWarning,
        stacklevel=2,
    )

    class ValidationGate:
        """Contract-only F12 placeholder; it never silently admits a model."""

        # TODO(TV3-02): thay bằng bản thật khi có
        def __init__(self, reference: Any, clean: Any, trigger: Any) -> None:
            self.reference = reference
            self.clean = clean
            self.trigger = trigger

        def __call__(self, candidate: np.ndarray) -> tuple[bool, dict[str, Any]]:
            raise RuntimeError(
                "[STUB] F12 ValidationGate is unavailable; real TV3 validation is required"
            )
