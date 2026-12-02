"""Maximum-likelihood estimation of a multivariate exponential Hawkes process.

Log-likelihood on [0, T] (one term per target type i, which separate):

    log L_i = sum_{t_k in type i} log lambda_i(t_k)  -  Lambda_i(T)

    lambda_i(t)  = mu_i + sum_j alpha_ij A_ij(t),   A_ij(t) = sum_{t^j_m < t} e^{-beta_i (t - t^j_m)}
    Lambda_i(T)  = mu_i T + sum_j alpha_ij / beta_i * (N_j(T) - A_ij(T))

A_ij is computed with the recursive (Ozaki) formula, vectorised in log space
(see ``sim.hawkes.decayed_sum``).

Optimisation strategy: for fixed beta_i, log L_i is *concave* in (mu_i, alpha_i.)
-- a sum of logs of linear functions minus a linear function -- so the inner
problem is solved reliably by L-BFGS-B with an analytic gradient. beta_i is
then chosen by maximising the profile likelihood (coarse log grid + bounded
Brent). ``beta_mode="shared"`` profiles a single beta over all rows instead.

Run ``python -m model.hawkes_fit`` for a recovered-vs-true table and a
time-rescaling QQ plot.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from scipy import optimize, stats

from sim.hawkes import (
    HawkesParams,
    PiecewiseBaseline,
    compensator_at,
    decayed_sum,
    default_lob_params,
    simulate_hawkes,
    split_by_type,
)


# --------------------------------------------------------------------------- #
# Per-row design (sufficient statistics for a fixed beta)
# --------------------------------------------------------------------------- #
@dataclass
class _RowDesign:
    Z: np.ndarray        # (n_i, B + D): [bin indicators | A_i1(t_k), ..., A_iD(t_k)] at type-i events
    c: np.ndarray        # (B + D,):    [bin widths     | (N_j(T) - A_ij(T)) / beta]
    nb: int              # number of baseline bins B (1 = constant mu)


def _row_design(by_type: list[np.ndarray], i: int, beta: float, T: float,
                edges: np.ndarray | None = None) -> _RowDesign:
    """theta = [mu_i per baseline bin, alpha_i1..alpha_iD]; loglik = sum log(Z theta) - c . theta."""
    t_i = by_type[i]
    D = len(by_type)
    edges = np.array([0.0, T]) if edges is None else edges
    nb = edges.size - 1
    Z = np.zeros((t_i.size, nb + D))
    b = np.clip(np.searchsorted(edges, t_i, side="right") - 1, 0, nb - 1)
    Z[np.arange(t_i.size), b] = 1.0
    c = np.empty(nb + D)
    c[:nb] = np.diff(edges)
    for j, t_j in enumerate(by_type):
        Z[:, nb + j] = decayed_sum(t_i, t_j, beta)
        a_T = decayed_sum(np.array([T]), t_j, beta)[0]
        c[nb + j] = (t_j.size - a_T) / beta
    return _RowDesign(Z, c, nb)


def _row_loglik(theta: np.ndarray, des: _RowDesign) -> float:
    lam = des.Z @ theta
    if np.any(lam <= 0):
        return -np.inf
    return float(np.log(lam).sum() - des.c @ theta)


def _fit_row_given_beta(des: _RowDesign, x0: np.ndarray | None = None) -> tuple[np.ndarray, float]:
    n, p = des.Z.shape
    if n == 0:
        return np.full(p, 1e-12), 0.0
    if x0 is None:
        x0 = np.full(p, 0.1)
        x0[: des.nb] = 0.5 * n / des.c[: des.nb].sum()
    scale = 1.0 / n

    def f(theta):
        lam = des.Z @ theta
        val = -(np.log(lam).sum() - des.c @ theta) * scale
        grad = -(des.Z.T @ (1.0 / lam) - des.c) * scale
        return val, grad

    res = optimize.minimize(f, np.maximum(x0, 1e-6), jac=True, method="L-BFGS-B",
                            bounds=[(1e-10, None)] * p,
                            options={"maxiter": 2000, "ftol": 1e-14, "gtol": 1e-9})
    return res.x, -res.fun / scale


def _profile_max(profile, lo: float, hi: float, n_grid: int) -> float:
    """Maximise a 1-D profile likelihood over log(beta): coarse grid, then Brent."""
    grid = np.linspace(np.log(lo), np.log(hi), n_grid)
    vals = np.array([profile(np.exp(g)) for g in grid])
    k = int(np.argmax(vals))
    a, b = grid[max(k - 1, 0)], grid[min(k + 1, n_grid - 1)]
    res = optimize.minimize_scalar(lambda g: -profile(np.exp(g)), bounds=(a, b),
                                   method="bounded", options={"xatol": 1e-6})
    return float(np.exp(res.x)) if -res.fun >= vals[k] else float(np.exp(grid[k]))


# --------------------------------------------------------------------------- #
# Public API
# --------------------------------------------------------------------------- #
@dataclass
class HawkesFit:
    params: HawkesParams
    loglik: float
    T: float
    n_events: int
    stderr: dict = field(default_factory=dict)   # {"mu": (D,), "alpha": (D,D), "beta": (D,)}
    baseline: PiecewiseBaseline | None = None     # set when fitted with baseline_edges

    @property
    def n_params(self) -> int:
        nb = 1 if self.baseline is None else self.baseline.values.shape[1]
        return self.params.D * (nb + self.params.D) + np.unique(self.params.beta).size

    @property
    def aic(self) -> float:
        return 2 * self.n_params - 2 * self.loglik


def loglik(times: np.ndarray, types: np.ndarray, T: float, params: HawkesParams) -> float:
    """Vectorised exact log-likelihood (matches ``sim.hawkes.loglik_recursive``)."""
    by_type = split_by_type(times, types, params.D)
    total = 0.0
    for i in range(params.D):
        des = _row_design(by_type, i, params.beta[i], T)
        total += _row_loglik(np.concatenate([[params.mu[i]], params.alpha[i]]), des)
    return total


def fit_hawkes(times: np.ndarray, types: np.ndarray, T: float, D: int | None = None,
               beta_mode: str = "row", beta_bounds: tuple[float, float] = (1e-2, 1e3),
               n_grid: int = 25, compute_stderr: bool = True,
               names: tuple[str, ...] | None = None,
               baseline_edges: np.ndarray | None = None) -> HawkesFit:
    """MLE of (mu, alpha, beta).

    beta_mode: "row" -> one beta per target type (D decays); "shared" -> one beta.
    baseline_edges: bin edges (covering [0, T]) for a piecewise-constant baseline
        mu_i(t); the fit stays concave in (mu, alpha) for fixed beta. ``params.mu``
        is then the time-averaged baseline and ``fit.baseline`` holds the bins.
    """
    edges = None if baseline_edges is None else np.asarray(baseline_edges, float)
    times = np.asarray(times, dtype=float)
    types = np.asarray(types, dtype=np.int64)
    D = int(D if D is not None else types.max() + 1)
    by_type = split_by_type(times, types, D)
    lo, hi = beta_bounds

    warm: dict[int, np.ndarray] = {}

    def row_profile(i: int, beta: float) -> float:
        theta, ll = _fit_row_given_beta(_row_design(by_type, i, beta, T, edges), warm.get(i))
        warm[i] = theta
        return ll

    if beta_mode == "row":
        betas = np.array([_profile_max(lambda b, i=i: row_profile(i, b), lo, hi, n_grid)
                          for i in range(D)])
    elif beta_mode == "shared":
        b = _profile_max(lambda b: sum(row_profile(i, b) for i in range(D)), lo, hi, n_grid)
        betas = np.full(D, b)
    else:
        raise ValueError(f"unknown beta_mode {beta_mode!r}")

    nb = 1 if edges is None else edges.size - 1
    mu_bins = np.empty((D, nb))
    alpha = np.empty((D, D))
    total = 0.0
    for i in range(D):
        theta, ll = _fit_row_given_beta(_row_design(by_type, i, betas[i], T, edges), warm.get(i))
        mu_bins[i], alpha[i] = theta[:nb], theta[nb:]
        total += ll
    baseline = None if edges is None else PiecewiseBaseline(edges, mu_bins)
    mu = mu_bins[:, 0] if baseline is None else baseline.mean()
    params = HawkesParams(mu, alpha, betas, names or tuple(f"type{k}" for k in range(D)))
    fit = HawkesFit(params=params, loglik=total, T=T, n_events=times.size, baseline=baseline)
    if compute_stderr and beta_mode == "row" and baseline is None:
        fit.stderr = _stderr_row_mode(by_type, params, T)
    return fit


def _stderr_row_mode(by_type: list[np.ndarray], params: HawkesParams, T: float) -> dict:
    """Asymptotic SEs from the observed information (numerical Hessian per row).

    Parameters estimated on the boundary (alpha ~ 0) are excluded from the
    Hessian and get NaN: the usual asymptotics do not apply there.
    """
    D = params.D
    se_mu, se_alpha, se_beta = np.full(D, np.nan), np.full((D, D), np.nan), np.full(D, np.nan)
    for i in range(D):
        theta0 = np.concatenate([[params.mu[i]], params.alpha[i], [params.beta[i]]])

        def ll(th):
            if np.any(th <= 0):
                return -np.inf
            des = _row_design(by_type, i, th[-1], T)
            return _row_loglik(th[:-1], des)

        free = np.flatnonzero(theta0 > 1e-4 * max(theta0[-1], 1.0))
        H = _num_hessian(ll, theta0, free)
        try:
            cov = np.linalg.inv(-H)
            se = np.sqrt(np.clip(np.diag(cov), 0, None))
        except np.linalg.LinAlgError:
            continue
        full = np.full(theta0.size, np.nan)
        full[free] = se
        se_mu[i], se_alpha[i], se_beta[i] = full[0], full[1:-1], full[-1]
    return {"mu": se_mu, "alpha": se_alpha, "beta": se_beta}


def _num_hessian(f, x0: np.ndarray, idx: np.ndarray) -> np.ndarray:
    k = idx.size
    h = 1e-4 * np.maximum(np.abs(x0[idx]), 1e-3)
    H = np.empty((k, k))
    f0 = f(x0)
    for a in range(k):
        for b in range(a, k):
            def at(sa, sb):
                x = x0.copy()
                x[idx[a]] += sa * h[a]
                x[idx[b]] += sb * h[b]
                return f(x)
            if a == b:
                H[a, a] = (at(1, 0) - 2 * f0 + at(-1, 0)) / h[a] ** 2
            else:
                H[a, b] = H[b, a] = (at(1, 1) - at(1, -1) - at(-1, 1) + at(-1, -1)) / (4 * h[a] * h[b])
    return H


# --------------------------------------------------------------------------- #
# Goodness of fit: time-rescaling theorem
# --------------------------------------------------------------------------- #
def time_rescaled_residuals(times: np.ndarray, types: np.ndarray, params: HawkesParams,
                            baseline: PiecewiseBaseline | None = None) -> list[np.ndarray]:
    """Compensator increments between consecutive events of each type.

    Under the true model these are i.i.d. Exp(1) (time-rescaling theorem).
    """
    out = []
    for i in range(params.D):
        t_i = times[types == i]
        comp = compensator_at(t_i, times, types, params, baseline)[:, i]
        out.append(np.diff(np.concatenate([[0.0], comp])))
    return out


def ks_exp1(residuals: list[np.ndarray]) -> list[tuple[float, float]]:
    """(KS statistic, p-value) of each residual series against Exp(1)."""
    return [tuple(stats.kstest(r, "expon")) for r in residuals]


# --------------------------------------------------------------------------- #
# Demo / report
# --------------------------------------------------------------------------- #
def param_table(true: HawkesParams, fit: HawkesFit) -> str:
    est = fit.params
    se = fit.stderr or {}
    rows = [f"{'param':<24}{'true':>10}{'estimate':>11}{'s.e.':>9}"]

    def line(label, t, e, s):
        s_txt = f"{s:9.3f}" if s is not None and np.isfinite(s) else f"{'-':>9}"
        rows.append(f"{label:<24}{t:10.3f}{e:11.3f}{s_txt}")

    for i, name in enumerate(true.names):
        line(f"mu[{name}]", true.mu[i], est.mu[i], se.get("mu", [None] * true.D)[i])
    for i, name in enumerate(true.names):
        line(f"beta[{name}]", true.beta[i], est.beta[i], se.get("beta", [None] * true.D)[i])
    for i, ni in enumerate(true.names):
        for j, nj in enumerate(true.names):
            if true.alpha[i, j] > 0:
                s = se["alpha"][i, j] if "alpha" in se else None
                line(f"alpha[{ni}<-{nj}]", true.alpha[i, j], est.alpha[i, j], s)
    zero = true.alpha == 0
    rows.append(f"alpha entries with true value 0: max estimate {est.alpha[zero].max():.3f}, "
                f"mean {est.alpha[zero].mean():.3f}")
    rows.append(f"spectral radius: true {true.spectral_radius:.3f}, est {est.spectral_radius:.3f}")
    return "\n".join(rows)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--T", type=float, default=3000.0, help="simulated horizon (seconds)")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--fig-dir", type=Path, default=Path("docs/figures"))
    ap.add_argument("--no-plot", action="store_true")
    args = ap.parse_args()

    true = default_lob_params()
    times, types = simulate_hawkes(true, args.T, rng=args.seed)
    print(f"simulated {times.size} events on [0, {args.T:g}] (seed {args.seed})")
    fit = fit_hawkes(times, types, args.T, D=true.D, names=true.names)
    print(param_table(true, fit))

    res = time_rescaled_residuals(times, types, fit.params)
    for name, (ks, p) in zip(true.names, ks_exp1(res)):
        print(f"KS vs Exp(1) {name:<8} D={ks:.4f}  p={p:.3f}")

    if not args.no_plot:
        from model.plots import plot_param_recovery, plot_qq
        args.fig_dir.mkdir(parents=True, exist_ok=True)
        plot_qq(res, true.names, args.fig_dir / "hawkes_qq.png")
        plot_param_recovery(true, fit, args.fig_dir / "hawkes_recovery.png")
        print(f"figures written to {args.fig_dir}/")


if __name__ == "__main__":
    main()
