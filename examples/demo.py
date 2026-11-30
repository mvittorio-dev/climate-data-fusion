"""Demo: QC a sensor change (SNHT), bias-correct with quantile mapping, estimate each
product's error without ground truth (triple collocation), then merge two ways.

    python examples/demo.py [--quick]
"""
import argparse
import pathlib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from climfuse import (inverse_variance_merge, make_products, ml_merge, quantile_mapping, snht,
                      triple_collocation)

ap = argparse.ArgumentParser(); ap.add_argument("--quick", action="store_true")
args = ap.parse_args()
out = pathlib.Path("outputs"); out.mkdir(exist_ok=True)

P = make_products(days=400 if args.quick else 730, ny=24 if args.quick else 40, nx=24 if args.quick else 40, seed=1)
truth, st = P["truth"], P["stations"]
rmse = lambda x: float(np.sqrt(np.nanmean((x - truth) ** 2)))

# 1. Homogeneity: SNHT on the domain-mean difference B − A finds the sensor change
a_mean = P["A"].mean((1, 2))
diff = P["B"].mean((1, 2)) - a_mean
# remove the part of the difference explained by the climate signal (B has a compressed
# seasonal cycle), so the test sees only the artificial shift
resid = diff - np.polyval(np.polyfit(a_mean, diff, 1), a_mean)
T, k, crit = snht(resid)
print(f"SNHT: T={T:.0f} (crit≈{crit:.0f}) → break at day {k}")
B = P["B"].copy(); B[k:] -= diff[k:].mean() - diff[:k].mean()

# 2. Bias correction against stations (pooled quantile mapping, calibration = first half)
cal = st.day < st.day.max() // 2
st_B = st.assign(B=st.B - np.where(st.day >= k, diff[k:].mean() - diff[:k].mean(), 0))
A_bc = quantile_mapping(st.A[cal], st.obs[cal], P["A"])
B_bc = quantile_mapping(st_B.B[cal], st.obs[cal], B)
C_bc = P["C"]
print(f"RMSE vs truth  raw A {rmse(P['A']):.2f}  raw B {rmse(P['B']):.2f}  C {rmse(P['C']):.2f}"
      f"  |  corrected A {rmse(A_bc):.2f}  B {rmse(B_bc):.2f}")

# 3. Triple collocation on anomalies (seasonal cycle removed) → error SDs without truth
anom = lambda x: (x - x.mean((1, 2), keepdims=True)).ravel()
tc = triple_collocation(anom(A_bc), anom(B_bc), anom(C_bc))
print("Triple-collocation error SD (A, B, C):", np.round(tc["error_sd"], 2))
merged, w = inverse_variance_merge([A_bc, B_bc, C_bc], tc["error_sd"])
print(f"Inverse-variance merge weights {np.round(w, 2)} → RMSE {rmse(merged):.2f}")

# 4. ML merge at stations, validated on held-out stations
model, cv_rmse, per = ml_merge(st_B, ["A", "B", "C"], ["elev", "lat", "lon"])
print(f"ML merge (station-held-out CV) RMSE {cv_rmse:.2f} vs products {({k: round(v, 2) for k, v in per.items()})}")

day = truth.shape[0] // 3
fig, ax = plt.subplots(1, 5, figsize=(20, 4))
for a, (im, t) in zip(ax, [(truth[day], "Truth"), (P["A"][day], f"A reanalysis-like ({rmse(P['A']):.2f})"),
                           (P["B"][day], f"B satellite-like ({rmse(P['B']):.2f})"),
                           (P["C"][day], f"C noisy ({rmse(P['C']):.2f})"), (merged[day], f"Merged ({rmse(merged):.2f})")]):
    a.imshow(im, cmap="coolwarm", vmin=np.percentile(truth[day], 2), vmax=np.percentile(truth[day], 98))
    a.set_title(t, fontsize=10); a.axis("off")
fig.suptitle("Daily temperature — RMSE vs truth in brackets"); fig.tight_layout()
fig.savefig(out / "climate_fusion.png", dpi=120)
print("saved", out / "climate_fusion.png")
