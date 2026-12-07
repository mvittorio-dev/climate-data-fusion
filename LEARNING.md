# Learning with climate-data-fusion

These are the questions and exercises I use when teaching with this repo. They are meant for students, but anyone working with climate datasets is welcome to use them. Each question points to the code where the idea lives. The answer sketches are short and deliberately incomplete: try first, then open them. If you find a better answer or a mistake, please open an issue or a pull request.

**Before you start:** `pip install -e ".[dev]"`, then run `python examples/demo.py`. The exercises use `climfuse.synthetic.make_products()`, which builds a known "truth" temperature field and three imperfect products, plus stations:

- **A** is reanalysis-like: coarse, smooth and warm-biased.
- **B** is satellite-like: noisier, with compressed variance and a sensor change halfway through the record.
- **C** is interpolated-station-like: unbiased but very noisy.

Because the truth is known, you can check every method against it.

**Levels:** ● foundations · ●● working with the code · ●●● open-ended

---

## 1. Statistical methods

### 1.1 ● What are quantile mapping and bias correction, and why is correcting the mean sometimes not enough?

*Look at:* `quantile_mapping()` and `quantile_delta_mapping()` in [`src/climfuse/bias.py`](src/climfuse/bias.py).

<details><summary>Answer sketch</summary>

- **Mean correction.** Subtract the average difference between model and observations over a calibration period. It fixes the centre of the distribution only.
- **Why that is not enough:**
  - Products often have the wrong *spread*. B's variance is compressed, so its extremes are too mild.
  - Products can have the wrong *shape*: too many drizzle days and too few heavy-rain days in precipitation.
  - Impacts depend on the tails (heat waves, extreme rain, frost days), so a correct mean with wrong extremes still gives wrong exceedance counts and return levels.
- **Quantile mapping.** Map each model value to the observed value at the same quantile over the calibration period: `x' = F_obs⁻¹(F_model(x))`. It corrects mean, variance and shape together.
- **Its limits:**
  - It can only correct what the calibration period saw. Values outside that range are clamped in `quantile_mapping()`.
  - It assumes the bias is *stationary* (the same in the future as in the past).
  - It is univariate: it can break relationships between variables and across space.
  - Applied to a climate projection, plain quantile mapping can change the model's projected *trend*.
- **Quantile delta mapping** (Cannon et al., 2015) preserves the model's change in each quantile, so a warming signal is not distorted.
- **Additive or multiplicative.** Use `kind="+"` for temperature and `kind="*"` for precipitation and wind speed, so corrected values cannot go negative.
</details>

### 1.2 ●● Calibrate on one year, test on the next, and meet a sensor change

```python
import numpy as np
from climfuse.synthetic import make_products
from climfuse.bias import quantile_mapping

d = make_products(days=730, seed=0)["stations"]
cal = d.day < 365                      # calibrate on year 1, evaluate on year 2
qm = quantile_mapping(d.B[cal], d.obs[cal], d.B[~cal])
mean_only = d.B[~cal] - (d.B[cal].mean() - d.obs[cal].mean())
for name, x in (("raw", d.B[~cal]), ("mean shift", mean_only), ("quantile mapping", qm)):
    e = x - d.obs[~cal]
    print(f"{name:17s} bias {e.mean():+.2f}  RMSE {np.sqrt((e**2).mean()):.2f}  "
          f"95th pct error {np.percentile(x, 95) - np.percentile(d.obs[~cal], 95):+.2f}")
```

Both corrections fix the 95th percentile (the hot tail) much better than the raw product. Yet in year 2 both are left with a bias of about +0.8 °C, and their RMSE is no better than the raw product. Why?

<details><summary>Hint</summary>

Product B has a +0.8 step change halfway through the record. That is the "sensor change" in `synthetic.py`. Bias correction learned year 1's bias, which no longer applies. This is why the README says to test for inhomogeneities first.

Run `qc.snht()` on the difference series `B − obs` at one station. It finds a significant break, but around day 305 rather than 365. The reason is that B is 0.9 × truth, so the raw difference still carries part of the seasonal cycle, and that confuses the test. Remove it first, by regressing B on obs and testing the residuals. The break then moves to around day 346. Discuss why breaks found by homogeneity tests are uncertain by weeks to months, and why station metadata (instrument changes, relocations) is so valuable.
</details>

---

## 2. Data fusion

### 2.1 ● How would you combine ERA5, CHIRPS and station observations, given their different resolutions in space and time?

*Look at:* [`regrid.py`](src/climfuse/regrid.py), [`merge.py`](src/climfuse/merge.py) and the "Free datasets" section of the README.

<details><summary>Answer sketch</summary>

1. **Common grid and time step.** ERA5 is about 31 km and hourly, CHIRPS is 0.05° and daily, and stations are points that report daily, often on local days.
   - Aggregate in time first, to daily totals or means on a consistent day definition. Mind time zones and "day ending at 09:00" station conventions.
   - Regrid in space: averaging (`block_average`) when coarsening, bilinear (`regrid_bilinear`) for smooth fields such as temperature. For precipitation use conservative remapping, which preserves totals.
   - Never interpolate precipitation bilinearly onto a finer grid and then treat the result as real detail.
2. **QC the stations** (`range_check`, `spike_check`, `snht`). A bad station will contaminate everything downstream.
3. **Bias-correct each product** against the stations, on a calibration period.
4. **Merge.** Use either inverse-variance weights, with error variances from triple collocation or from station validation (`inverse_variance_merge`), or a learned model (`ml_merge`) that uses the products plus covariates such as elevation and distance to coast.
5. **The point-versus-area problem.** A station measures a point and a grid cell is an area average. Part of the "error" is *representativeness*, not product error, and it is largest in mountains and for convective rain.
6. **Validate on stations the model never saw.** `ml_merge` uses `GroupKFold` on station IDs for exactly this reason.
</details>

### 2.2 ●● Why does `ml_merge` group by station?

Run `ml_merge` as written. Then replace `GroupKFold` with a plain `KFold` that shuffles rows, and compare the cross-validated RMSE. Which number would you report to someone who wants a map for places *without* stations?

<details><summary>Hint</summary>

With plain K-fold, other days from the same station sit in the training set. The model learns each station's local quirks, such as its elevation offset, so the score is optimistic. Grouping by station measures skill at unobserved locations, which is the whole point of a gridded product.
</details>

---

## 3. Validation without ground truth

### 3.1 ● Explain triple collocation. What does it assume, and how does it estimate the uncertainty of three datasets?

*Look at:* `triple_collocation()` in [`merge.py`](src/climfuse/merge.py).

<details><summary>Answer sketch</summary>

- **The model.** Each dataset is a linear function of the same unknown truth plus its own error: `x = a_x + b_x·T + e_x`, and the same for y and z.
- **The trick.** If the three errors are uncorrelated with each other and with the truth, then the covariances between pairs of datasets contain only the truth's signal. From the three pairwise covariances you can solve for each dataset's error variance. For example, `σ²_x = C_xx − C_xy·C_xz / C_yz`. *Extended* TC also gives each dataset's correlation with the truth (McColl et al., 2014).
- **The assumptions, and where they break:**
  - Linearity, and stationarity over the sample: a sensor change violates it, as in product B.
  - Errors independent across datasets. Two products built from the same satellite or the same model, or a product that assimilates the stations you are using, violate it. Then TC *underestimates* their errors.
  - A large enough sample, with all three products on the same scale and support.
- **Why it is useful.** It gives an error estimate for each product *everywhere* the three overlap, including places with no stations. That is what you need for inverse-variance weights.
</details>

### 3.2 ●● Compare triple collocation with the real errors

```python
import numpy as np
from climfuse.synthetic import make_products
from climfuse.merge import triple_collocation

d = make_products(seed=0)["stations"]
tc = triple_collocation(d.A, d.B, d.C)
print("TC error SD      ", tc["error_sd"].round(2))
print("SD of (product - station)", np.round([np.std(d[c] - d.obs) for c in "ABC"], 2))
```

TC is close for A and C, but lower than the direct comparison for B. Explain why, using two facts about B: its variance is compressed (it is 0.9 × truth), and it has a step change. What does TC measure: the error *after* the linear rescaling, or before?

---

## 4. Going further

- ●●● **Precipitation is harder.** Precipitation has a mixed distribution: many zeros and a heavy tail. Modify the synthetic data to produce precipitation, then compare `kind="+"` and `kind="*"` in quantile mapping. What happens to the number of wet days?
- ●●● **Real data.** Use `download.chirps_daily_url()` and `download.ghcnd_station_url()` for a region you know. Bias-correct CHIRPS against GHCN-D stations and write the merged field with `geoout.write_geotiff()`.
- ●●● **Trends.** Compute a temperature trend from product B before and after removing the break found by SNHT. How much of the "warming" was the sensor?

## Further reading

The references in the [README](README.md#references): Cannon et al. (2015) on quantile mapping and QDM, Stoffelen (1998) and McColl et al. (2014) on triple collocation, Alexandersson (1986) for SNHT, and Funk et al. (2015) for CHIRPS.
