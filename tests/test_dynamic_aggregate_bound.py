"""TV1-02 F10 bound tests."""

from __future__ import annotations

import numpy as np
import pytest

from src.common.config import TOTAL_MODEL_PARAMS
from src.federation._compat.gate_compat import check_aggregate


@pytest.mark.stub_dependency
def test_three_point_five_is_rejected_for_two_contributors() -> None:
    total = np.zeros(TOTAL_MODEL_PARAMS, dtype=np.float32)
    total[0] = np.float32(3.5)
    assert check_aggregate(total, 2) is False


@pytest.mark.stub_dependency
def test_three_point_five_is_accepted_for_three_contributors() -> None:
    total = np.zeros(TOTAL_MODEL_PARAMS, dtype=np.float32)
    total[0] = np.float32(3.5)
    assert check_aggregate(total, 3) is True
