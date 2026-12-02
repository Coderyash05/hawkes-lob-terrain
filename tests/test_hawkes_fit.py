"""The estimator must recover known parameters from a simulated path."""
import numpy as np
import pytest

from model.hawkes_fit import fit_hawkes, ks_exp1, loglik, time_rescaled_residuals
from sim.hawkes import HawkesParams, default_lob_params, simulate_hawkes

T_FIT = 8000.0   # ~28k events with the default parameters
SEED = 2024


@pytest.fixture(scope="module")
def recovered():
    true = default_lob_params()
    times, types = simulate_hawkes(true, T_FIT, rng=SEED)
    fit = fit_hawkes(times, types, T_FIT, D=true.D, beta_mode="row", names=true.names)
    return true, fit, times, types


def test_baseline_rates_recovered(recovered):
    true, fit, *_ = recovered
    rel = np.abs(fit.params.mu - true.mu) / true.mu
    assert rel.max() < 0.15, rel


def test_decays_recovered(recovered):
    true, fit, *_ = recovered
    rel = np.abs(fit.params.beta - true.beta) / true.beta
    assert rel.max() < 0.20, rel


def test_branching_matrix_recovered(recovered):
    """alpha is compared through n = alpha / beta, which is scale-free and well identified."""
    true, fit, *_ = recovered
    err = np.abs(fit.params.branching - true.branching)
    assert err.max() < 0.06, np.round(err, 3)
    assert abs(fit.params.spectral_radius - true.spectral_radius) < 0.05


def test_true_params_within_confidence_bands(recovered):
    """Interior estimates should sit within 4 asymptotic standard errors of the truth."""
    true, fit, *_ = recovered
    se = fit.stderr
    z = np.concatenate([
        ((fit.params.mu - true.mu) / se["mu"]),
        ((fit.params.beta - true.beta) / se["beta"]),
        ((fit.params.alpha - true.alpha) / se["alpha"])[true.alpha > 0],
    ])
    z = z[np.isfinite(z)]
    assert z.size >= 20
    assert np.abs(z).max() < 4.0, np.round(z, 2)


def test_mle_beats_true_params(recovered):
    true, fit, times, types = recovered
    assert fit.loglik >= loglik(times, types, T_FIT, true) - 1e-6


def test_time_rescaled_residuals_are_exp1(recovered):
    true, fit, times, types = recovered
    res = time_rescaled_residuals(times, types, fit.params)
    for r in res:
        assert abs(r.mean() - 1.0) < 0.05
    for ks, p in ks_exp1(res):
        assert p > 0.01, (ks, p)


def test_shared_beta_mode():
    mu = np.array([0.5, 0.3])
    alpha = np.array([[1.2, 0.6], [0.4, 1.5]])
    true = HawkesParams(mu, alpha, beta=4.0, names=("a", "b"))
    times, types = simulate_hawkes(true, 6000.0, rng=11)
    fit = fit_hawkes(times, types, 6000.0, D=2, beta_mode="shared", compute_stderr=False)
    assert np.allclose(fit.params.beta, fit.params.beta[0])
    assert abs(fit.params.beta[0] - 4.0) / 4.0 < 0.15
    assert np.abs(fit.params.branching - true.branching).max() < 0.06


def test_piecewise_baseline_recovered():
    """A baseline that steps up 3x halfway through is recovered by the binned fit,
    and the binned fit beats the constant-baseline fit on the time-rescaling test."""
    from sim.hawkes import PiecewiseBaseline, simulate_hawkes as sim_h
    rng = np.random.default_rng(5)
    alpha = np.array([[1.0, 0.3], [0.2, 0.8]])
    lo = HawkesParams(np.array([0.3, 0.2]), alpha, beta=3.0, names=("a", "b"))
    hi = HawkesParams(np.array([0.9, 0.6]), alpha, beta=3.0, names=("a", "b"))
    # concatenate two regimes (excitation reset at the boundary is a negligible effect)
    t1, k1 = sim_h(lo, 3000.0, rng)
    t2, k2 = sim_h(hi, 3000.0, rng)
    times, types = np.concatenate([t1, t2 + 3000.0]), np.concatenate([k1, k2])
    edges = np.array([0.0, 3000.0, 6000.0])
    pw = fit_hawkes(times, types, 6000.0, D=2, baseline_edges=edges)
    const = fit_hawkes(times, types, 6000.0, D=2, compute_stderr=False)
    truth = np.array([[0.3, 0.9], [0.2, 0.6]])
    assert np.abs(pw.baseline.values / truth - 1).max() < 0.15
    assert np.abs(pw.params.branching - lo.branching).max() < 0.08
    assert pw.loglik > const.loglik + 50
    p_pw = min(p for _, p in ks_exp1(time_rescaled_residuals(times, types, pw.params, pw.baseline)))
    assert p_pw > 0.01
    # sanity: the compensator of the baseline integrates the bins
    np.testing.assert_allclose(PiecewiseBaseline(edges, truth).integral(np.array([6000.0]))[0],
                               truth.sum(1) * 3000.0)
