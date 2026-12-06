"""Write the merged climate product and station statistics as GIS files and draw a map.

    python examples/gis_outputs.py            # files in docs/sample_outputs, map in docs/figures
    python examples/gis_outputs.py --quick    # small run into a temp folder

Outputs (synthetic temperature fields on the demo's latitude/longitude grid, EPSG:4326):
  merged_daily.tif   one band per day of the merged product (°C); band names are day numbers
  merged_mean.tif    bands: merged_mean, truth_mean, rmse_merged, rmse_product_a
  stations.gpkg      station points with elevation and the RMSE of each product at the station
"""
import argparse
import pathlib
import tempfile

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--quick", action="store_true", help="small run into a temp folder (CI)")
args = ap.parse_args()
ROOT = pathlib.Path(__file__).resolve().parents[1]
OUT = pathlib.Path(tempfile.mkdtemp()) if args.quick else ROOT / "docs" / "sample_outputs"
FIG = OUT if args.quick else ROOT / "docs" / "figures"
OUT.mkdir(parents=True, exist_ok=True)
TAGS = {"synthetic": "true", "source": ROOT.name, "note": "synthetic demo data with a made-up location"}

import pandas as pd

from climfuse import inverse_variance_merge, make_products, quantile_mapping, triple_collocation
from climfuse.geoout import points, write_geotiff, write_vector
from rasterio.transform import from_bounds

P = make_products(days=120 if args.quick else 365, ny=24 if args.quick else 40, nx=24 if args.quick else 40, seed=1)
truth, st = P["truth"], P["stations"]
cal = st.day < st.day.max() // 2
A = quantile_mapping(st.A[cal], st.obs[cal], P["A"])
B = quantile_mapping(st.B[cal], st.obs[cal], P["B"])
C = P["C"]
anom = lambda x: (x - x.mean((1, 2), keepdims=True)).ravel()
tc = triple_collocation(anom(A), anom(B), anom(C))
merged, w = inverse_variance_merge([A, B, C], tc["error_sd"])

lat, lon = np.asarray(P["lat"]), np.asarray(P["lon"])
dlat, dlon = abs(lat[1] - lat[0]), abs(lon[1] - lon[0])
north_up = lat[0] > lat[-1]
flip = (lambda a: a) if north_up else (lambda a: a[..., ::-1, :])
T = from_bounds(lon.min() - dlon / 2, lat.min() - dlat / 2, lon.max() + dlon / 2, lat.max() + dlat / 2, len(lon), len(lat))
step = 30 if not args.quick else 30
days = list(range(0, merged.shape[0], step))
write_geotiff(OUT / "merged_daily.tif", flip(merged[days]).astype("float32"), T, "EPSG:4326",
              band_names=[f"day_{d}" for d in days], tags=TAGS | {"units": "degC", "note2": "every 30th day"})
rmse = lambda x: np.sqrt(((x - truth) ** 2).mean(0))
write_geotiff(OUT / "merged_mean.tif", flip(np.stack([merged.mean(0), truth.mean(0), rmse(merged), rmse(P["A"])])).astype("float32"),
              T, "EPSG:4326", band_names=["merged_mean", "truth_mean", "rmse_merged", "rmse_product_a"], tags=TAGS)
s = st.groupby("station").agg(lat=("lat", "first"), lon=("lon", "first"), elev=("elev", "first"))
for k in ("A", "B", "C"):
    s[f"rmse_{k}"] = st.assign(e=(st[k] - st.obs) ** 2).groupby("station").e.mean() ** 0.5
write_vector(points(s.reset_index()), OUT / "stations.gpkg", "stations")

fig, ax = plt.subplots(1, 2, figsize=(13, 5.4))
ext = (lon.min() - dlon / 2, lon.max() + dlon / 2, lat.min() - dlat / 2, lat.max() + dlat / 2)
for a, (im, t, cm) in zip(ax, [(merged.mean(0), "Merged product, mean temperature (°C)", "coolwarm"),
                               (rmse(P["A"]) - rmse(merged), "RMSE gain over product A (°C)", "PuOr")]):
    h = a.imshow(flip(im[None])[0], extent=ext, cmap=cm, origin="upper"); plt.colorbar(h, ax=a, shrink=0.75)
    a.set_title(t, fontsize=10); a.set_xlabel("longitude"); a.set_ylabel("latitude")
sc = ax[1].scatter(s.lon, s.lat, c="black", s=12, label="stations")
ax[1].legend(loc="lower left", fontsize=8)
fig.suptitle(f"Synthetic fields; merge weights A/B/C = {np.round(w, 2)}", fontsize=10)
fig.tight_layout(); fig.savefig(FIG / "fusion_map.png", dpi=120)
print("wrote", sorted(p.name for p in OUT.iterdir()))
