"""Put datasets on a common grid. Arrays are (time, lat, lon) with ascending coordinates."""
import numpy as np
from scipy.interpolate import RegularGridInterpolator


def regrid_bilinear(data, lat, lon, new_lat, new_lon):
    """Bilinear interpolation (for smooth fields like temperature) — any resolution."""
    data = np.asarray(data, float)
    LA, LO = np.meshgrid(new_lat, new_lon, indexing="ij")
    pts = np.column_stack([LA.ravel(), LO.ravel()])
    out = np.empty((data.shape[0], len(new_lat), len(new_lon)))
    for t in range(data.shape[0]):
        f = RegularGridInterpolator((lat, lon), data[t], bounds_error=False, fill_value=None)
        out[t] = f(pts).reshape(LA.shape)
    return out


def block_average(data, factor, lat=None):
    """Area-weighted aggregation by an integer ``factor`` (fine → coarse). Conserves
    the regional mean, so use it for precipitation/fluxes. cos(lat) weights if ``lat`` given."""
    data = np.asarray(data, float)
    t, ny, nx = data.shape
    ny2, nx2 = ny // factor, nx // factor
    d = data[:, :ny2 * factor, :nx2 * factor].reshape(t, ny2, factor, nx2, factor)
    if lat is None:
        return np.nanmean(d, axis=(2, 4))
    w = np.cos(np.radians(np.asarray(lat)[:ny2 * factor])).reshape(ny2, factor)[None, :, :, None, None]
    w = np.broadcast_to(w, d.shape) * ~np.isnan(d)
    return np.nansum(d * w, axis=(2, 4)) / np.sum(w, axis=(2, 4))
