"""TV3 robustness compatibility boundary used by the TV1 server.

The real module is imported first.  The fallback preserves the F10 bound
semantics and refuses to fake an F12 validation decision.
"""

from __future__ import annotations

import warnings
from typing import Any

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
except ImportError:
    _real_check_aggregate = None
    CHECK_AGGREGATE_SOURCE = "stub"
    warnings.warn(
        "[STUB] check_aggregate thay cho src.robustness.validation_gate – chưa tích hợp",
        RuntimeWarning,
        stacklevel=2,
    )


def check_aggregate(total: np.ndarray, contributors: int) -> bool:
    """Return whether the pre-average total satisfies ``||total|| <= contributors*C``."""

    if _real_check_aggregate is not None:
        result: Any = _real_check_aggregate(total, contributors)
        # TV3 currently returns (passed, norm, bound), while the TV1 strategy
        # contract consumes the decision.  Normalize only at this boundary.
        return bool(result[0] if isinstance(result, tuple) else result)

    # TODO(TV3-01): thay bằng bản thật khi có
    if type(contributors) is not int or not THRESHOLD_T <= contributors <= NUM_CLIENTS_N:
        raise ValueError("contributors is outside the configured cohort bounds")
    if total.shape != (TOTAL_MODEL_PARAMS,) or total.dtype.kind != "f":
        raise ValueError("total must be a floating-point model vector")
    if not np.isfinite(total).all():
        raise ValueError("total contains NaN or infinity")
    norm = float(np.linalg.norm(total.astype(np.float64)))
    return norm <= contributors * L2_NORM_CLIPPING_BOUND + 1e-6


try:
    from src.robustness.validation_gate import ValidationGate as ValidationGate

    VALIDATION_GATE_SOURCE = "real"
except ImportError:
    VALIDATION_GATE_SOURCE = "stub"
    warnings.warn(
        "[STUB] ValidationGate thay cho src.robustness.validation_gate – chưa tích hợp",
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
