"""Window-level behavioural descriptors used by AFB-Net v2.

Each recording is a multichannel time series X (T x C) at a common sampling rate.
It is cut into overlapping windows; for every window and channel we compute three
families of descriptors, which are kept in separate column blocks so that the
ablation study can switch them on and off:

    raw   : level / spread of the signal      (mean, std, q25, q75)
    delta : first-difference dynamics          (mean |d|, std d, q90 |d|)
    mse   : multiscale sample entropy          (SampEn at scales 1..S, m=2, r=0.2*sd)

NaN samples (untracked frames) are linearly interpolated if the gap is short;
windows with too many missing samples are discarded.
"""
from __future__ import annotations

import numpy as np
from numba import njit

RAW_NAMES = ("mean", "std", "q25", "q75")
DELTA_NAMES = ("absdiff_mean", "diff_std", "absdiff_q90")


@njit(cache=True)
def _sampen(x, m, r):
    """Sample entropy (Richman & Moorman 2000) with Chebyshev distance."""
    n = x.shape[0]
    if n <= m + 1:
        return np.nan
    b = 0
    a = 0
    for i in range(n - m):
        for j in range(i + 1, n - m):
            ok = True
            for k in range(m):
                if abs(x[i + k] - x[j + k]) > r:
                    ok = False
                    break
            if ok:
                b += 1
                if abs(x[i + m] - x[j + m]) <= r:
                    a += 1
    if a == 0 or b == 0:
        # undefined; use the conventional upper bound log(N-m)+log(N-m-1)
        return np.log((n - m) * (n - m - 1) / 2.0)
    return -np.log(a / b)


@njit(cache=True)
def _mse_window(x, scales, m, rfac):
    out = np.empty(scales.shape[0])
    sd = np.std(x)
    r = rfac * sd if sd > 0 else 1e-6
    for si in range(scales.shape[0]):
        s = scales[si]
        n = x.shape[0] // s
        y = np.empty(n)
        for i in range(n):
            acc = 0.0
            for k in range(s):
                acc += x[i * s + k]
            y[i] = acc / s
        out[si] = _sampen(y, m, r)
    return out


def interpolate_gaps(X: np.ndarray, max_gap: int) -> np.ndarray:
    """Linear interpolation of NaN runs no longer than max_gap samples (per channel)."""
    X = X.astype(np.float64, copy=True)
    T = X.shape[0]
    idx = np.arange(T)
    for c in range(X.shape[1]):
        x = X[:, c]
        bad = np.isnan(x)
        if not bad.any() or bad.all():
            continue
        filled = np.interp(idx, idx[~bad], x[~bad])
        # only fill short runs
        run_start = None
        for t in range(T + 1):
            b = t < T and bad[t]
            if b and run_start is None:
                run_start = t
            elif not b and run_start is not None:
                if t - run_start <= max_gap and run_start > 0 and t < T:
                    x[run_start:t] = filled[run_start:t]
                run_start = None
        X[:, c] = x
    return X


def window_descriptors(X: np.ndarray, win: int, step: int, scales=(1, 2, 3), m: int = 2,
                       rfac: float = 0.2, max_missing: float = 0.2):
    """Return (W, names) where W has shape (n_windows, C * n_feat) and column order
    [raw block | delta block | mse block], each block ordered channel-major."""
    T, C = X.shape
    scales = np.asarray(scales, dtype=np.int64)
    rows_raw, rows_delta, rows_mse = [], [], []
    for start in range(0, T - win + 1, step):
        w = X[start:start + win]
        miss = np.isnan(w).mean(axis=0)
        if (miss > max_missing).any():
            continue
        raw = np.empty((C, len(RAW_NAMES)))
        dl = np.empty((C, len(DELTA_NAMES)))
        ms = np.empty((C, len(scales)))
        for c in range(C):
            x = w[:, c]
            x = x[~np.isnan(x)]
            d = np.diff(x)
            raw[c] = (x.mean(), x.std(), np.quantile(x, 0.25), np.quantile(x, 0.75))
            ad = np.abs(d)
            dl[c] = (ad.mean(), d.std(), np.quantile(ad, 0.9))
            ms[c] = _mse_window(np.ascontiguousarray(x), scales, m, rfac)
        rows_raw.append(raw.ravel())
        rows_delta.append(dl.ravel())
        rows_mse.append(ms.ravel())
    if not rows_raw:
        return None
    return np.hstack([np.asarray(rows_raw), np.asarray(rows_delta), np.asarray(rows_mse)])


def descriptor_columns(channels, modalities, scales=(1, 2, 3)):
    """Metadata for each descriptor column: (family, modality, channel, stat)."""
    cols = []
    for fam, names in (("raw", RAW_NAMES), ("delta", DELTA_NAMES),
                       ("mse", tuple(f"sampen_s{s}" for s in scales))):
        for ch in channels:
            for nm in names:
                cols.append((fam, modalities[ch], ch, nm))
    return cols
