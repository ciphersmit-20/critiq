"""The 60 system statistics (spec Section 7): 20 per window × {16, 64, 256} requests.

Per window of the last ``w`` arrived requests:

* ``size_hist_0..7`` — fraction of requests with size ≤ 2^b for the ascending
  bin edges ``b`` in ``size_hist_bins_log2`` (sizes above the last edge fall in
  the last bin);
* ``read_share`` — fraction of reads;
* ``seq_score_mean`` — fraction of requests continuing their actor's previous one;
* ``log1p_gap_mean_us``, ``gap_cv`` — inter-arrival mean (log1p) and CV between
  consecutive requests inside the window;
* ``iops``, ``log1p_mbps`` — rates over ``t_end - first arrival in window``;
* ``queue_depth_mean`` — mean system queue depth seen by those requests at arrival;
* ``class_mix_0..4`` — fraction of requests whose actor held that *stabilized*
  Tier-2 class when the request arrived (unknown class counts toward none, so
  the mix is all zeros before the first classification).

After a change-detector alarm the Observer may *flush* the windows: requests
before the flush point are ignored until enough new ones arrive.
"""

from __future__ import annotations

import numpy as np

from critiq.tier1_observer.windows import RequestIndex

PER_WINDOW = 20
N_CLASSES = 5


def compute_system_stats(
    idx: RequestIndex,
    hi: int,
    t_end_us: float,
    qd_at_arrival: np.ndarray,
    cls_at_arrival: np.ndarray,
    windows: tuple[int, ...] | list[int],
    size_bins_log2: tuple[int, ...] | list[int],
    floor: int = 0,
) -> np.ndarray:
    """Return the 60-long statistics vector (zeros for empty windows)."""
    req = idx.req
    edges = np.power(2.0, np.asarray(size_bins_log2, dtype=np.float64))
    n_bins = len(edges)
    out = np.zeros(PER_WINDOW * len(windows))
    for wi, w in enumerate(windows):
        lo = max(hi - int(w), floor, 0)
        n = hi - lo
        if n <= 0:
            continue
        base = wi * PER_WINDOW
        size = req.size[lo:hi].astype(np.float64)
        b = np.minimum(np.searchsorted(edges, size, side="left"), n_bins - 1)
        out[base:base + n_bins] = np.bincount(b, minlength=n_bins) / n
        j = base + n_bins
        out[j] = float((req.op[lo:hi] == 0).mean())
        out[j + 1] = float(idx.seq_flag[lo:hi].mean())
        gaps = idx.sys_gap[lo + 1:hi]
        if len(gaps):
            gm = float(gaps.mean())
            out[j + 2] = np.log1p(gm)
            out[j + 3] = float(gaps.std() / gm) if gm > 0 else 0.0
        dt = max(float(t_end_us) - float(req.ts[lo]), 1.0)
        out[j + 4] = n / dt * 1e6
        out[j + 5] = np.log1p(float(size.sum()) / dt)  # bytes per µs == MB/s
        out[j + 6] = float(qd_at_arrival[lo:hi].mean())
        c = cls_at_arrival[lo:hi]
        for k in range(N_CLASSES):
            out[j + 7 + k] = float((c == k).mean())
    return out


def window_full(hi: int, floor: int, largest_window: int) -> bool:
    """True once the largest window holds ``largest_window`` requests after the flush point."""
    return hi - floor >= largest_window
