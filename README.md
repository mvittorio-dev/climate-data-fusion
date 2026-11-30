# climate-data-fusion

**Download, quality-control, regrid, bias-correct and merge multiple climate datasets (reanalysis, satellite, gridded-station) into one product that is more accurate and more consistent than any single input, with validation methods that work even without ground truth.**

![CI](https://github.com/micvittorio-unh/climate-data-fusion/actions/workflows/ci.yml/badge.svg)
![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)

![demo](docs/figures/climate_fusion.png)

## Why this matters

Every climate dataset is wrong in its own way. Reanalyses (ERA5) are smooth and biased in complex terrain. Satellite products drift when sensors change. Station interpolations are noisy where stations are sparse. Agencies, insurers, public-health teams and environmental-policy analysts often pick one product and inherit its errors. Combining datasets carefully gives you better accuracy, documented uncertainty and a homogeneous record.

Demo result (temperature, RMSE vs truth in °C):

| Input / step | RMSE |
|---|---|
| A: reanalysis-like (coarse, warm bias) | 1.52 |
| B: satellite-like (cold bias, sensor change) | 1.91 |
| C: noisy station interpolation | 2.00 |
| A after quantile mapping | 0.94 |
| **Inverse-variance merge (weights from triple collocation)** | **0.76** |
| **ML merge, validated on held-out stations** | **0.80** |

## Workflow and modules

| Step | Module | Methods |
|---|---|---|
| Download | `download` | ERA5 via CDS API, CHIRPS daily URLs, NOAA GHCN-Daily stations, xarray loader with standardised coordinates |
| Quality control | `qc` | Range checks, robust spike detection, **SNHT homogeneity test** for sensor or station changes |
| Common grid | `regrid` | Bilinear (smooth fields) and **area-weighted block averaging** (conserves totals, for precipitation) |
| Bias correction | `bias` | Empirical **quantile mapping**; **quantile delta mapping** (Cannon 2015), which preserves projected change for scenarios |
| Error without truth | `merge.triple_collocation` | Error SD of three independent products, with no reference needed |
| Merging | `merge` | **Inverse-variance weighting**; **gradient-boosting merge** with station-held-out cross-validation |

## Quick start

```bash
pip install -e ".[dev]"
python examples/demo.py
pip install -e ".[geo]"     # xarray, netCDF4, cdsapi for real downloads
```

```python
from climfuse import quantile_mapping, triple_collocation, inverse_variance_merge
tc = triple_collocation(era5_anom, chirps_anom, station_grid_anom)
merged, weights = inverse_variance_merge([era5_bc, chirps_bc, station_bc], tc["error_sd"])
```

## Good practice built in

- Calibrate bias correction on one period and evaluate it on another.
- Validate on **held-out stations**, not held-out days at the same stations.
- Test for inhomogeneities *before* computing trends. A sensor change can look like climate change.
- Use quantile mapping for ratio variables such as precipitation (`kind="*"`) to avoid negative values.

## Free datasets

ERA5 / ERA5-Land (Copernicus CDS) · CHIRPS (UCSB) · PRISM (US) · Daymet (NASA ORNL) · GPM IMERG · E-OBS (Europe) · GHCN-Daily stations (NOAA)

## References

- Cannon, A. J., Sobie, S. R., & Murdock, T. Q. (2015). Bias correction of GCM precipitation by quantile mapping. *Journal of Climate*, 28(17).
- Stoffelen, A. (1998). Toward the true near-surface wind speed: error modeling and calibration using triple collocation. *JGR*, 103(C4).
- McColl, K. A. et al. (2014). Extended triple collocation. *Geophysical Research Letters*, 41(17).
- Alexandersson, H. (1986). A homogeneity test applied to precipitation data. *Journal of Climatology*, 6(6).
- Funk, C. et al. (2015). The climate hazards infrared precipitation with stations (CHIRPS). *Scientific Data*, 2.

## Citation and license

See [`CITATION.cff`](CITATION.cff). MIT-licensed.

---
Developed by **Michele Vittorio**, Center for Analytics, University of New Haven.
