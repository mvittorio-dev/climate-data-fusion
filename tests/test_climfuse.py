import numpy as np
from climfuse import (block_average, inverse_variance_merge, quantile_delta_mapping, quantile_mapping,
                      range_check, regrid_bilinear, snht, spike_check, triple_collocation)


def test_regrid_linear_field_exact():
    lat = np.linspace(0, 10, 11); lon = np.linspace(0, 20, 21)
    f = (2 * lat[:, None] + lon[None])[None]
    g = regrid_bilinear(f, lat, lon, np.array([2.5, 7.25]), np.array([3.5]))
    assert np.allclose(g[0, :, 0], [8.5, 18.0])


def test_block_average_conserves_mean():
    x = np.random.default_rng(0).random((2, 8, 8))
    assert np.allclose(block_average(x, 4).mean((1, 2)), x.mean((1, 2)))


def test_quantile_mapping_removes_bias_and_scale():
    rng = np.random.default_rng(0); obs = rng.normal(10, 2, 5000); mod = rng.normal(13, 4, 5000)
    c = quantile_mapping(mod, obs)
    assert abs(c.mean() - 10) < 0.1 and abs(c.std() - 2) < 0.1


def test_qdm_preserves_change():
    rng = np.random.default_rng(1)
    obs = rng.gamma(2, 2, 5000); mh = rng.gamma(2, 3, 5000); mf = mh * 1.2
    c = quantile_delta_mapping(obs, mh, mf, kind="*")
    assert abs(c.mean() / obs.mean() - 1.2) < 0.05


def test_triple_collocation_recovers_errors():
    rng = np.random.default_rng(2); t = rng.normal(0, 3, 200000)
    tc = triple_collocation(t + rng.normal(0, .5, t.size), 2 * t + rng.normal(0, 1, t.size), t + rng.normal(0, 2, t.size))
    assert np.allclose(tc["error_sd"], [.5, 1, 2], atol=.05)


def test_inverse_variance_beats_best_input():
    rng = np.random.default_rng(3); t = rng.normal(size=10000)
    ds = [t + rng.normal(0, s, t.size) for s in (1, 1, 2)]
    m, w = inverse_variance_merge(ds, [1, 1, 2])
    assert np.std(m - t) < 0.75 and abs(w.sum() - 1) < 1e-12


def test_qc():
    x = np.sin(np.arange(200) / 10) + np.random.default_rng(6).normal(0, .2, 200); x[50] = 40
    assert spike_check(x)[50] and spike_check(x).sum() == 1
    assert range_check([-100, 20, 70], -90, 60).tolist() == [True, False, True]
    y = np.r_[np.random.default_rng(4).normal(0, 1, 100), np.random.default_rng(5).normal(1.5, 1, 100)]
    T, k, crit = snht(y)
    assert T > crit and 90 <= k <= 110
