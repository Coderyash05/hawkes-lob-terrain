import numpy as np

from model.hawkes_fit import loglik
from sim.hawkes import (
    compensator_at,
    decayed_sum,
    default_lob_params,
    intensity_at,
    loglik_recursive,
    simulate_hawkes,
)


def test_decayed_sum_matches_brute_force():
    rng = np.random.default_rng(0)
    src = np.sort(rng.uniform(0, 50, 300))
    ev = np.sort(rng.uniform(0, 60, 100))
    beta = 2.7
    brute = np.array([np.exp(-beta * (t - src[src < t])).sum() for t in ev])
    np.testing.assert_allclose(decayed_sum(ev, src, beta), brute, rtol=1e-10, atol=1e-300)


def test_decayed_sum_no_overflow_on_long_horizons():
    src = np.linspace(0, 1e6, 1000)
    out = decayed_sum(np.array([1e6 + 1e-3]), src, beta=50.0)
    assert np.isfinite(out).all()
    assert np.isclose(out[0], np.exp(-50.0 * 1e-3), rtol=1e-6)   # older sources ~ e^{-1000}


def test_vectorised_loglik_matches_recursive_reference():
    p = default_lob_params()
    times, types = simulate_hawkes(p, 400.0, rng=1)
    assert times.size > 500
    assert np.isclose(loglik(times, types, 400.0, p), loglik_recursive(times, types, 400.0, p), rtol=1e-10)


def test_empirical_rates_match_stationary_rates():
    p = default_lob_params()
    T = 10_000.0
    times, types = simulate_hawkes(p, T, rng=3)
    emp = np.bincount(types, minlength=p.D) / T
    np.testing.assert_allclose(emp, p.stationary_rates, rtol=0.10)


def test_simulated_times_sorted_and_in_range():
    times, types = simulate_hawkes(default_lob_params(), 200.0, rng=5)
    assert np.all(np.diff(times) > 0) and times[0] > 0 and times[-1] <= 200.0
    assert types.min() >= 0 and types.max() < 6


def test_compensator_is_integral_of_intensity():
    p = default_lob_params()
    times, types = simulate_hawkes(p, 30.0, rng=9)
    grid = np.linspace(0, 30.0, 300_001)
    lam = intensity_at(grid, times, types, p)
    integral = np.trapezoid(lam, grid, axis=0)
    np.testing.assert_allclose(compensator_at(np.array([30.0]), times, types, p)[0], integral, rtol=1e-3)
