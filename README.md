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

- Cannon, A. J., Sobie, S. R., & Murdock, T. Q. (2015). Bias correction of GCM precipitation by quantile mapping: How well do methods preserve changes in quantiles and extremes? *Journal of Climate*, 28(17), 6938–6959. https://doi.org/10.1175/JCLI-D-14-00754.1 — *Why here:* The quantile mapping and quantile delta mapping methods implemented in `bias.py`.
- Stoffelen, A. (1998). Toward the true near-surface wind speed: Error modeling and calibration using triple collocation. *Journal of Geophysical Research: Oceans*, 103(C4), 7755–7766. https://doi.org/10.1029/97JC03180 — *Why here:* Original triple-collocation error model, used in `merge.py` to estimate each product's error without ground truth.
- McColl, K. A., Vogelzang, J., Konings, A. G., Entekhabi, D., Piles, M., & Stoffelen, A. (2014). Extended triple collocation: Estimating errors and correlation coefficients with respect to an unknown target. *Geophysical Research Letters*, 41(17), 6229–6236. https://doi.org/10.1002/2014GL061322 — *Why here:* Extended triple collocation; gives the correlation-with-truth estimates used to weight products.
- Alexandersson, H. (1986). A homogeneity test applied to precipitation data. *Journal of Climatology*, 6(6), 661–675. https://doi.org/10.1002/joc.3370060607 — *Why here:* The Standard Normal Homogeneity Test (SNHT) in `qc.py` for detecting station breakpoints.
- Funk, C., et al. (2015). The climate hazards infrared precipitation with stations—a new environmental record for monitoring extremes. *Scientific Data*, 2, 150066. https://doi.org/10.1038/sdata.2015.66 — *Why here:* Describes CHIRPS, one of the precipitation products `download.py` can fetch and merge.

## Citation and license

See [`CITATION.cff`](CITATION.cff). MIT-licensed.

---
Developed by **Michele Vittorio**, Center for Analytics, University of New Haven.
