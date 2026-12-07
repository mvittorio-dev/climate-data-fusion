# climate-data-fusion

Tools to download, check, regrid, bias-correct and merge climate datasets (reanalysis, satellite and station-based) into a single product, including a way to estimate each dataset's error when there is no ground truth.

![CI](https://github.com/mvittorio-dev/climate-data-fusion/actions/workflows/ci.yml/badge.svg)
![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)

![demo](docs/figures/climate_fusion.png)

## Background

Every climate dataset is wrong in its own way. Reanalyses (ERA5) are smooth and biased in complex terrain. Satellite products drift when sensors change. Station interpolations are noisy where stations are sparse. Agencies, insurers, public-health teams and environmental-policy analysts often pick one product and inherit its errors. Merging them carefully gives a more accurate and consistent record, with an error estimate attached.

Demo result (temperature, RMSE vs truth in °C):

| Input / step | RMSE |
|---|---|
| A: reanalysis-like (coarse, warm bias) | 1.52 |
| B: satellite-like (cold bias, sensor change) | 1.91 |
| C: noisy station interpolation | 2.00 |
| A after quantile mapping | 0.94 |
| Inverse-variance merge (weights from triple collocation) | 0.76 |
| ML merge, validated on held-out stations | 0.80 |

## Workflow and modules

| Step | Module | Methods |
|---|---|---|
| Download | `download` | ERA5 via CDS API, CHIRPS daily URLs, NOAA GHCN-Daily stations, xarray loader with standardised coordinates |
| Quality control | `qc` | Range checks, robust spike detection, SNHT homogeneity test for sensor or station changes |
| Common grid | `regrid` | Bilinear (smooth fields) and area-weighted block averaging (conserves totals, for precipitation) |
| Bias correction | `bias` | Empirical quantile mapping; quantile delta mapping (Cannon 2015), which preserves projected change for scenarios |
| Error without truth | `merge.triple_collocation` | Error SD of three independent products, with no reference needed |
| Merging | `merge` | Inverse-variance weighting; gradient-boosting merge with station-held-out cross-validation |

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

## Things to watch

- Calibrate bias correction on one period and evaluate it on another.
- Validate on held-out stations, not held-out days at the same stations.
- Test for inhomogeneities *before* computing trends. A sensor change can look like climate change.
- Use quantile mapping for ratio variables such as precipitation (`kind="*"`) to avoid negative values.

## Free datasets

ERA5 / ERA5-Land (Copernicus CDS), CHIRPS (UCSB), PRISM (US), Daymet (NASA ORNL), GPM IMERG, E-OBS (Europe), GHCN-Daily stations (NOAA)

## Maps and GIS files

`python examples/gis_outputs.py` writes the results as standard GIS files and draws the map below. Copies are in [`docs/sample_outputs/`](docs/sample_outputs/) (synthetic temperature fields on the demo's latitude/longitude grid, EPSG:4326).

![map](docs/figures/fusion_map.png)

| File | Contents |
|---|---|
| [`merged_daily.tif`](docs/sample_outputs/merged_daily.tif) | one band per day of the merged product (°C); band names are day numbers |
| [`merged_mean.tif`](docs/sample_outputs/merged_mean.tif) | bands: merged_mean, truth_mean, rmse_merged, rmse_product_a |
| [`stations.gpkg`](docs/sample_outputs/stations.gpkg) | station points with elevation and the RMSE of each product at the station |

The GeoTIFFs are tiled and compressed, with overviews and named bands. GeoPackages can hold several layers. Both open directly in ArcGIS Pro (Add Data, or drag into the map), QGIS (Layer > Add Layer, or drag and drop) and GeoLibre, and in Python:

```python
import rasterio
with rasterio.open("docs/sample_outputs/merged_mean.tif") as src:
    print(src.crs, src.descriptions)
    band1 = src.read(1)

import geopandas as gpd
print(gpd.list_layers("docs/sample_outputs/stations.gpkg"))
gdf = gpd.read_file("docs/sample_outputs/stations.gpkg")
```

The writers are in `climfuse.geoout` (`write_geotiff`, `write_vector`, `polygons_from_labels`), so you can produce the same outputs from your own data. They need `pip install ".[gis]"` (rasterio, geopandas, pyarrow).

## Learning with this repo

If you are studying climate data, this repo doubles as a course module: quantile mapping and why the mean is not enough, fusing products with different resolutions, and triple collocation when there is no ground truth. The questions and exercises are in [LEARNING.md](LEARNING.md), with answer sketches you can open after trying them. Corrections and better answers are welcome.

## References

- Cannon, A. J., Sobie, S. R., & Murdock, T. Q. (2015). Bias correction of GCM precipitation by quantile mapping: How well do methods preserve changes in quantiles and extremes? *Journal of Climate*, 28(17), 6938–6959. https://doi.org/10.1175/JCLI-D-14-00754.1
  The quantile mapping and quantile delta mapping methods implemented in `bias.py`.
- Stoffelen, A. (1998). Toward the true near-surface wind speed: Error modeling and calibration using triple collocation. *Journal of Geophysical Research: Oceans*, 103(C4), 7755–7766. https://doi.org/10.1029/97JC03180
  Original triple-collocation error model, used in `merge.py` to estimate each product's error without ground truth.
- McColl, K. A., Vogelzang, J., Konings, A. G., Entekhabi, D., Piles, M., & Stoffelen, A. (2014). Extended triple collocation: Estimating errors and correlation coefficients with respect to an unknown target. *Geophysical Research Letters*, 41(17), 6229–6236. https://doi.org/10.1002/2014GL061322
  Extended triple collocation; gives the correlation-with-truth estimates used to weight products.
- Alexandersson, H. (1986). A homogeneity test applied to precipitation data. *Journal of Climatology*, 6(6), 661–675. https://doi.org/10.1002/joc.3370060607
  The Standard Normal Homogeneity Test (SNHT) in `qc.py` for detecting station breakpoints.
- Funk, C., et al. (2015). The climate hazards infrared precipitation with stations—a new environmental record for monitoring extremes. *Scientific Data*, 2(1), 150066. https://doi.org/10.1038/sdata.2015.66
  Describes CHIRPS, one of the precipitation products `download.py` can fetch and merge.

## Citation and license

See [`CITATION.cff`](CITATION.cff). MIT-licensed.

---
Maintained by Michele Vittorio.
