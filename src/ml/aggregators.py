"""
Byzantine-robust aggregation baselines (plain FL only).

Coordinate-wise trimmed mean (Yin et al., ICML 2018): for every coordinate d, sort the n
client values, drop the k smallest and k largest, average the rest:
    TM_beta(Delta)[d] = 1/(n - 2k) * sum_{i=k+1}^{n-k} Delta_(i)[d],   k = max(1, floor(beta * n))
With n = 3 hospitals, k = 1 for any beta in (0, 1/3], i.e. the coordinate-wise median.

These rules need every individual Delta_i in the clear, which is exactly what SecAgg+
hides from the server - the reason the project uses F5 / F10 / F12 instead.
"""

from typing import Sequence

import numpy as np


def mean(updates: Sequence[np.ndarray]) -> np.ndarray:
    return np.mean(np.stack([u.astype(np.float64) for u in updates]), axis=0)


def trimmed_mean(updates: Sequence[np.ndarray], beta: float = 0.2) -> np.ndarray:
    n = len(updates)
    if not 0.0 < beta < 0.5:
        raise ValueError("beta must be in (0, 0.5)")
    k = max(1, int(np.floor(beta * n)))
    if n - 2 * k < 1:
        raise ValueError(f"cannot trim {k} from each side of {n} updates")
    stacked = np.sort(np.stack([u.astype(np.float64) for u in updates]), axis=0)
    return stacked[k:n - k].mean(axis=0)
