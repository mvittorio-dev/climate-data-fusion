"""Merge several imperfect datasets into one better product."""
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import GroupKFold, cross_val_predict


def triple_collocation(x, y, z):
    """Error standard deviation of three collocated datasets with independent errors
    — no ground truth required (Stoffelen, 1998; McColl et al., 2014).
    Returns dict of error SDs and the data-truth correlation (extended TC)."""
    X = np.vstack([x, y, z]).astype(float)
    X = X[:, np.all(np.isfinite(X), 0)]
    C = np.cov(X)
    e2 = np.array([C[0, 0] - C[0, 1] * C[0, 2] / C[1, 2],
                   C[1, 1] - C[0, 1] * C[1, 2] / C[0, 2],
                   C[2, 2] - C[0, 2] * C[1, 2] / C[0, 1]])
    r2 = np.array([C[0, 1] * C[0, 2] / (C[0, 0] * C[1, 2]),
                   C[0, 1] * C[1, 2] / (C[1, 1] * C[0, 2]),
                   C[0, 2] * C[1, 2] / (C[2, 2] * C[0, 1])])
    return {"error_sd": np.sqrt(np.clip(e2, 0, None)), "r_truth": np.sqrt(np.clip(r2, 0, 1))}


def inverse_variance_merge(datasets, error_sd):
    """Optimal linear merge of *bias-corrected* datasets with independent errors:
    weights ∝ 1/σ². Returns (merged, weights)."""
    w = 1 / np.asarray(error_sd, float) ** 2
    w = w / w.sum()
    return sum(wi * np.asarray(d, float) for wi, d in zip(w, datasets)), w


def ml_merge(station_df, product_cols, covariate_cols=(), target="obs", group="station",
             random_state=0):
    """Learn station observations from collocated product values + covariates
    (elevation, distance to coast, …) with gradient boosting. Cross-validation
    holds out whole stations (GroupKFold) so skill reflects *unobserved* locations.
    Returns (fitted model, cv_rmse, per-product cv_rmse for comparison)."""
    cols = list(product_cols) + list(covariate_cols)
    d = station_df.dropna(subset=cols + [target])
    model = HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05, random_state=random_state)
    pred = cross_val_predict(model, d[cols], d[target], groups=d[group], cv=GroupKFold(5))
    rmse = lambda p: float(np.sqrt(np.mean((d[target] - p) ** 2)))
    return model.fit(d[cols], d[target]), rmse(pred), {c: rmse(d[c]) for c in product_cols}
