"""Multivariate Hawkes process with exponential kernels.

Conventions
-----------
D event types. The conditional intensity of type ``i`` is

    lambda_i(t) = mu_i + sum_j sum_{t^j_m < t} alpha_ij * exp(-beta_i * (t - t^j_m))

* ``mu``    (D,)   baseline rates
* ``alpha`` (D, D) ``alpha[i, j]`` = jump in lambda_i caused by one event of type j
* ``beta``  (D,)   decay rate of the excitation *received* by type i

The decay is indexed by the target type (one beta per row), which keeps the
per-type excitation a single scalar state that decays as a whole. The branching
matrix is ``alpha / beta[:, None]`` (expected number of type-i children of one
type-j event); the process is stationary iff its spectral radius is < 1.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

EVENT_TYPES: tuple[str, ...] = (
    "LO_bid",   # limit order on the bid side
    "LO_ask",   # limit order on the ask side
    "MO_buy",   # market buy  (consumes the ask)
    "MO_sell",  # market sell (consumes the bid)
    "CX_bid",   # cancellation on the bid side
    "CX_ask",   # cancellation on the ask side
)


@dataclass(frozen=True)
class HawkesParams:
    mu: np.ndarray
    alpha: np.ndarray
    beta: np.ndarray
    names: tuple[str, ...] = field(default=EVENT_TYPES)

    def __post_init__(self) -> None:
        mu = np.asarray(self.mu, dtype=float)
        alpha = np.asarray(self.alpha, dtype=float)
        beta = np.broadcast_to(np.asarray(self.beta, dtype=float), mu.shape).copy()
        d = mu.shape[0]
        if mu.ndim != 1 or alpha.shape != (d, d):
            raise ValueError(f"shape mismatch: mu {mu.shape}, alpha {alpha.shape}")
        if np.any(mu <= 0) or np.any(alpha < 0) or np.any(beta <= 0):
            raise ValueError("need mu > 0, alpha >= 0, beta > 0")
        if len(self.names) != d:
            object.__setattr__(self, "names", tuple(f"type{k}" for k in range(d)))
        object.__setattr__(self, "mu", mu)
        object.__setattr__(self, "alpha", alpha)
        object.__setattr__(self, "beta", beta)

    @property
    def D(self) -> int:
        return self.mu.shape[0]

    @property
    def branching(self) -> np.ndarray:
        """Branching matrix n_ij = alpha_ij / beta_i (integral of the kernel)."""
        return self.alpha / self.beta[:, None]

    @property
    def spectral_radius(self) -> float:
        return float(np.max(np.abs(np.linalg.eigvals(self.branching))))

    @property
    def stationary_rates(self) -> np.ndarray:
        """Long-run mean intensity  (I - N)^{-1} mu."""
        return np.linalg.solve(np.eye(self.D) - self.branching, self.mu)

    def to_dict(self) -> dict:
        return {
            "names": list(self.names),
            "mu": self.mu.tolist(),
            "alpha": self.alpha.tolist(),
            "beta": self.beta.tolist(),
        }

    @classmethod
    def from_dict(cls, d: dict) -> "HawkesParams":
        return cls(np.array(d["mu"]), np.array(d["alpha"]), np.array(d["beta"]),
                   tuple(d.get("names", EVENT_TYPES)))


def default_lob_params() -> HawkesParams:
    """Hand-picked, LOB-flavoured parameters for the 6 event types (rates per second).

    The branching matrix (target row, source column) encodes stylised facts:
    market orders cluster (self-excitation), a market sell is followed by bid
    refills (MO_sell -> LO_bid) and vice versa, limit orders cluster, and
    cancellations follow limit orders on the same side.
    """
    mu = np.array([0.60, 0.60, 0.12, 0.12, 0.30, 0.30])
    beta = np.array([6.0, 6.0, 3.0, 3.0, 5.0, 5.0])
    #               LOb   LOa   MOb   MOs   CXb   CXa      <- source j
    n = np.array([[0.25, 0.00, 0.00, 0.30, 0.10, 0.00],   # LO_bid
                  [0.00, 0.25, 0.30, 0.00, 0.00, 0.10],   # LO_ask
                  [0.00, 0.00, 0.40, 0.05, 0.00, 0.05],   # MO_buy
                  [0.00, 0.00, 0.05, 0.40, 0.05, 0.00],   # MO_sell
                  [0.10, 0.00, 0.00, 0.00, 0.20, 0.00],   # CX_bid
                  [0.00, 0.10, 0.00, 0.00, 0.00, 0.20]])  # CX_ask
    return HawkesParams(mu=mu, alpha=n * beta[:, None], beta=beta)


# --------------------------------------------------------------------------- #
# Simulation: Ogata thinning
# --------------------------------------------------------------------------- #
def simulate_hawkes(params: HawkesParams, T: float,
                    rng: np.random.Generator | int | None = None,
                    max_events: int = 10_000_000) -> tuple[np.ndarray, np.ndarray]:
    """Simulate on [0, T] by Ogata's thinning. Returns (times, types).

    With exponential kernels and alpha >= 0 every intensity is non-increasing
    between events, so the total intensity right after the last accepted (or
    rejected) point is a valid upper bound until the next point.
    """
    rng = np.random.default_rng(rng)
    mu, alpha, beta = params.mu, params.alpha, params.beta
    alpha_cols = [alpha[:, j].copy() for j in range(params.D)]
    mu_sum = mu.sum()

    excite = np.zeros(params.D)     # lambda_i(t) - mu_i
    t = 0.0
    times: list[float] = []
    types: list[int] = []

    batch = 1 << 14
    expo = rng.standard_exponential(batch)
    unif = rng.random(batch)
    k = 0
    while True:
        if k == batch:
            expo = rng.standard_exponential(batch)
            unif = rng.random(batch)
            k = 0
        lam_bar = mu_sum + excite.sum()
        w = expo[k] / lam_bar
        t += w
        if t > T:
            break
        excite *= np.exp(-beta * w)
        cum = np.cumsum(mu + excite)
        v = unif[k] * lam_bar           # one uniform does accept/reject *and* type choice
        k += 1
        if v < cum[-1]:
            j = int(np.searchsorted(cum, v, side="right"))
            times.append(t)
            types.append(j)
            excite += alpha_cols[j]
            if len(times) >= max_events:
                break
    return np.asarray(times), np.asarray(types, dtype=np.int64)


# --------------------------------------------------------------------------- #
# Vectorised kernel sums (shared by estimator, residuals and features)
# --------------------------------------------------------------------------- #
def decayed_sum(t_eval: np.ndarray, t_src: np.ndarray, beta: float) -> np.ndarray:
    """A(t) = sum_{t_m < t} exp(-beta (t - t_m)) for each t in ``t_eval``.

    ``t_src`` must be sorted. Uses the recursion
        V_m = 1 + exp(-beta (t_m - t_{m-1})) V_{m-1}
    evaluated in log space (logaddexp.accumulate) so it is O(N), vectorised and
    overflow-free; then A(t) = V_{p-1} exp(-beta (t - t_{p-1})), p = #{t_m < t}.
    """
    t_eval = np.asarray(t_eval, dtype=float)
    out = np.zeros(t_eval.shape)
    if t_src.size == 0:
        return out
    bt = beta * t_src
    log_v = np.logaddexp.accumulate(bt) - bt
    p = np.searchsorted(t_src, t_eval, side="left")
    m = p > 0
    idx = p[m] - 1
    out[m] = np.exp(log_v[idx] - beta * (t_eval[m] - t_src[idx]))
    return out


@dataclass(frozen=True)
class PiecewiseBaseline:
    """Piecewise-constant baseline mu_i(t) = values[i, b] for edges[b] <= t < edges[b + 1]."""
    edges: np.ndarray     # (B + 1,)
    values: np.ndarray    # (D, B)

    def bin_of(self, t: np.ndarray) -> np.ndarray:
        return np.clip(np.searchsorted(self.edges, t, side="right") - 1, 0, self.values.shape[1] - 1)

    def at(self, t: np.ndarray) -> np.ndarray:
        """mu(t), shape (len(t), D)."""
        return self.values[:, self.bin_of(np.asarray(t, float))].T

    def integral(self, t: np.ndarray) -> np.ndarray:
        """int_{edges[0]}^t mu(s) ds, shape (len(t), D)."""
        t = np.asarray(t, float)
        widths = np.diff(self.edges)
        cum = np.concatenate([np.zeros((self.values.shape[0], 1)),
                              np.cumsum(self.values * widths, axis=1)], axis=1)   # (D, B + 1)
        b = self.bin_of(t)
        return (cum[:, b] + self.values[:, b] * (t - self.edges[b])).T

    def mean(self) -> np.ndarray:
        w = np.diff(self.edges)
        return self.values @ w / w.sum()


def split_by_type(times: np.ndarray, types: np.ndarray, D: int) -> list[np.ndarray]:
    return [times[types == j] for j in range(D)]


def intensity_at(t_eval: np.ndarray, times: np.ndarray, types: np.ndarray,
                 params: HawkesParams, baseline: PiecewiseBaseline | None = None) -> np.ndarray:
    """Left-continuous intensities lambda(t-) at the given times, shape (len(t_eval), D).

    ``baseline`` (optional) replaces the constant ``params.mu``.
    """
    by_type = split_by_type(times, types, params.D)
    lam = baseline.at(t_eval) if baseline is not None else np.tile(params.mu, (len(t_eval), 1))
    for i in range(params.D):
        for j in range(params.D):
            if params.alpha[i, j] > 0:
                lam[:, i] += params.alpha[i, j] * decayed_sum(t_eval, by_type[j], params.beta[i])
    return lam


def compensator_at(t_eval: np.ndarray, times: np.ndarray, types: np.ndarray,
                   params: HawkesParams, baseline: PiecewiseBaseline | None = None) -> np.ndarray:
    """Lambda_i(t) = int_0^t lambda_i(s) ds, shape (len(t_eval), D).

    Lambda_i(t) = M_i(t) + sum_j alpha_ij / beta_i * (N_j(t-) - A_ij(t)),
    with M_i(t) = mu_i t, or the integral of the piecewise baseline.
    """
    t_eval = np.asarray(t_eval, dtype=float)
    by_type = split_by_type(times, types, params.D)
    out = baseline.integral(t_eval) if baseline is not None else np.outer(t_eval, params.mu)
    for i in range(params.D):
        for j in range(params.D):
            if params.alpha[i, j] > 0:
                n_before = np.searchsorted(by_type[j], t_eval, side="left")
                a = decayed_sum(t_eval, by_type[j], params.beta[i])
                out[:, i] += params.alpha[i, j] / params.beta[i] * (n_before - a)
    return out


def loglik_recursive(times: np.ndarray, types: np.ndarray, T: float,
                     params: HawkesParams) -> float:
    """Reference O(N D) log-likelihood with the Ozaki recursion (plain loop).

    Slow; used to validate the vectorised estimator.
    """
    mu, alpha, beta = params.mu, params.alpha, params.beta
    excite = np.zeros(params.D)
    t_prev = 0.0
    ll = 0.0
    for t, j in zip(times, types):
        excite *= np.exp(-beta * (t - t_prev))
        ll += np.log(mu[j] + excite[j])
        excite += alpha[:, j]
        t_prev = t
    # compensator at T
    comp = mu.sum() * T
    for j in range(params.D):
        tail = np.sum(1.0 - np.exp(-np.outer(beta, T - times[types == j])), axis=1)  # (D,)
        comp += np.sum(alpha[:, j] / beta * tail)
    return float(ll - comp)
