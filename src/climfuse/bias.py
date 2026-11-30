"""Distribution-based bias correction.

* ``quantile_mapping`` (empirical QM): maps model quantiles onto observed quantiles
  over a common calibration period. Good for historical harmonisation.
* ``quantile_delta_mapping`` (QDM, Cannon et al., 2015): preserves the model's
  projected change in each quantile — use it when correcting future scenarios.
``kind='+'`` for additive variables (temperature), ``'*'`` for ratio variables
(precipitation, wind speed).
"""
import numpy as np


def _q(x, qs):
    return np.nanquantile(x, qs)


def quantile_mapping(model_hist, obs_hist, model_target=None, n_quantiles=100):
    target = model_hist if model_target is None else model_target
    qs = np.linspace(0, 1, n_quantiles + 1)
    mq, oq = _q(model_hist, qs), _q(obs_hist, qs)
    # values outside the calibration range are clamped to the extreme quantiles
    return np.interp(target, mq, oq)


def quantile_delta_mapping(obs_hist, model_hist, model_future, kind="+", n_quantiles=100):
    qs = np.linspace(0, 1, n_quantiles + 1)
    mf = np.asarray(model_future, float)
    tau = np.interp(mf, _q(mf, qs), qs)                 # non-exceedance prob in the future run
    inv_obs = np.interp(tau, qs, _q(obs_hist, qs))
    inv_mh = np.interp(tau, qs, _q(model_hist, qs))
    if kind == "+":
        return inv_obs + (mf - inv_mh)
    return inv_obs * (mf / np.maximum(inv_mh, 1e-9))
