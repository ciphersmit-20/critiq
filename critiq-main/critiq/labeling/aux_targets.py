"""VAE auxiliary target (spec Section 10.4).

For each system-statistics row at cycle ``c`` the target is
``log1p(P99 total latency in milliseconds of requests arriving in cycle c+1)``
from the same ``noop`` replay. Cycles whose successor has no arrivals get NaN
(dropped at training time).
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def next_cycle_p99_log(
    arrival_ts_us: np.ndarray, latency_us: np.ndarray, cycle_us: int, cycles: np.ndarray
) -> np.ndarray:
    """``log1p(P99 latency [ms])`` of the cycle after each entry of ``cycles``."""
    arr_cycle = np.asarray(arrival_ts_us, dtype=np.int64) // int(cycle_us)
    lat_ms = pd.Series(np.asarray(latency_us, dtype=np.float64) / 1000.0)
    p99 = lat_ms.groupby(arr_cycle).quantile(0.99)
    nxt = pd.Series(np.asarray(cycles, dtype=np.int64) + 1)
    return np.log1p(nxt.map(p99).to_numpy(dtype=np.float64))
