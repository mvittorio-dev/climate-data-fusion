"""Quality control and consistency checks for climate series."""
import numpy as np


def range_check(x, lo, hi):
    """Boolean mask of physically implausible values."""
    x = np.asarray(x, float)
    return (x < lo) | (x > hi)


def spike_check(x, window=15, z=6.0):
    """Robust spikes: |x − rolling median| > z × rolling MAD."""
    import pandas as pd
    s = pd.Series(np.asarray(x, float))
    med = s.rolling(window, center=True, min_periods=3).median()
    mad = (s - med).abs().rolling(window, center=True, min_periods=3).median() * 1.4826
    return ((s - med).abs() > z * mad.clip(lower=1e-9)).to_numpy()


def snht(x):
    """Standard Normal Homogeneity Test (Alexandersson, 1986) for a single mean shift.
    Apply to a *difference* series (candidate − reference) to remove climate signal.
    Returns (T_max, break_index, approx_95pct_critical_value)."""
    x = np.asarray(x, float); x = x[np.isfinite(x)]
    n = x.size
    z = (x - x.mean()) / x.std(ddof=1)
    k = np.arange(1, n)
    c = np.cumsum(z)[:-1]
    z1 = c / k; z2 = (c[-1] + z[-1] - c) / (n - k)
    T = k * z1 ** 2 + (n - k) * z2 ** 2
    i = int(np.argmax(T))
    crit = 6.0 + 1.6 * np.log(n)  # empirical fit to published 95% tables (approx.)
    return float(T[i]), i + 1, float(crit)
