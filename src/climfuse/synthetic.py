"""Synthetic 'truth' temperature field and three imperfect products + stations."""
import numpy as np
import pandas as pd
from scipy import ndimage


def make_products(days=730, ny=40, nx=40, n_stations=60, seed=0):
    rng = np.random.default_rng(seed)
    lat = np.linspace(40, 44, ny); lon = np.linspace(-75, -70, nx)
    elev = ndimage.gaussian_filter(rng.normal(size=(ny, nx)), 4); elev = 300 + 600 * (elev - elev.min()) / np.ptp(elev)
    t = np.arange(days)
    clim = 10 - 12 * np.cos(2 * np.pi * (t - 15) / 365.25)
    anom = np.stack([ndimage.gaussian_filter(rng.normal(size=(ny, nx)), 6) for _ in range(days)]) * 25
    anom = ndimage.uniform_filter1d(anom, 3, axis=0)
    truth = clim[:, None, None] - 0.0065 * elev[None] + anom
    # Product A: reanalysis-like — coarse (×4), smooth, warm bias, small noise
    A = ndimage.zoom(ndimage.uniform_filter(truth, (1, 4, 4))[:, ::4, ::4], (1, 4, 4), order=1)[:, :ny, :nx]
    A = A + 1.2 + rng.normal(0, 0.8, truth.shape)
    # Product B: satellite-like — fine, cold bias, noisier, compressed variance, a sensor change mid-record
    B = 0.9 * truth - 0.5 + rng.normal(0, 1.5, truth.shape)
    B[days // 2:] += 0.8
    # Product C: interpolated-station-like — unbiased but very noisy
    C = truth + rng.normal(0, 2.0, truth.shape)
    si = rng.integers(0, ny, n_stations); sj = rng.integers(0, nx, n_stations)
    rows = []
    for k, (i, j) in enumerate(zip(si, sj)):
        obs = truth[:, i, j] + rng.normal(0, 0.3, days)
        rows.append(pd.DataFrame({"station": k, "day": t, "obs": obs, "A": A[:, i, j], "B": B[:, i, j],
                                  "C": C[:, i, j], "elev": elev[i, j], "lat": lat[i], "lon": lon[j]}))
    return {"truth": truth, "A": A, "B": B, "C": C, "lat": lat, "lon": lon, "elev": elev,
            "stations": pd.concat(rows, ignore_index=True)}
