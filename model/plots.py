"""Static figures for the README (matplotlib, light surface)."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from scipy import stats  # noqa: E402

SERIES = "#257de0"        # categorical slot 1
SERIES2 = "#f47230"       # categorical slot 2
REF = "#9c9c9c"           # reference lines / bands
TEXT = "#191919"
TEXT2 = "#666666"

plt.rcParams.update({
    "figure.facecolor": "white", "axes.facecolor": "white",
    "axes.edgecolor": "#d0d0d0", "axes.labelcolor": TEXT2, "axes.titlecolor": TEXT,
    "xtick.color": TEXT2, "ytick.color": TEXT2, "axes.grid": True,
    "grid.color": "#ececec", "grid.linewidth": 0.8, "axes.spines.top": False,
    "axes.spines.right": False, "font.size": 9, "axes.titlesize": 10,
})


def plot_qq(residuals, names, path: Path, log: bool = False, title: str | None = None) -> None:
    """Exp(1) QQ plot of time-rescaled inter-event times, one panel per event type.

    ``residuals``: list (one per type) for a single fit, or {label: list} to overlay
    several fits (categorical slots 1, 2, ... in fixed order). ``log`` uses log-log
    axes, which shows the short-lag region where kernel misspecification lives.
    """
    series = residuals if isinstance(residuals, dict) else {"": residuals}
    colors = [SERIES, SERIES2]
    fig, axes = plt.subplots(2, 3, figsize=(10, 6.4), layout="constrained")
    for i, (ax, name) in enumerate(zip(axes.flat, names)):
        n_max = 0
        for c, (label, res) in zip(colors, series.items()):
            r = np.sort(res[i])
            n = r.size
            n_max = max(n_max, n)
            # plot actual order statistics, thinned in the body but every point in both tails:
            # interpolated quantiles past the last few observations invent a smooth tail curve
            k = np.unique(np.concatenate([np.round(np.linspace(0, n - 1, 400)).astype(int),
                                          np.arange(min(n, 60)), np.arange(max(0, n - 60), n)]))
            q = stats.expon.ppf((k + 0.5) / n)
            emp = r[k]
            ks = stats.kstest(r, "expon").statistic
            ax.plot(q, emp, "o", ms=3, color=c, label=f"{label}  KS D={ks:.3f}" if label else None)
            if not label:
                ax.set_title(f"{name}   (n={n}, KS p={stats.kstest(r, 'expon').pvalue:.2f})")
        if len(series) > 1:
            ax.set_title(f"{name}   (n={n_max:,})")
            ax.legend(frameon=False, fontsize=8, loc="upper left")
        # pointwise 95% band for the reference Exp(1) (order statistics), largest-n series
        pp = np.linspace(0.5 / n_max, 1 - 0.5 / n_max, 400)
        k = np.maximum(1, np.round(pp * n_max))
        lo = stats.expon.ppf(stats.beta.ppf(0.025, k, n_max - k + 1))
        hi = stats.expon.ppf(stats.beta.ppf(0.975, k, n_max - k + 1))
        q = stats.expon.ppf(pp)
        ax.fill_between(q, lo, hi, color=REF, alpha=0.18, linewidth=0, zorder=0)
        ax.plot(q, q, color=REF, lw=1.2, zorder=0)
        if log:
            ax.set_xscale("log")
            ax.set_yscale("log")
        ax.set_xlabel("Exp(1) quantile")
        ax.set_ylabel("rescaled inter-event time")
    fig.suptitle(title or "Time-rescaling goodness of fit: compensator increments vs Exp(1)", color=TEXT)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_param_recovery(true, fit, path: Path) -> None:
    """Estimated vs true parameters with ±2 s.e. bars, one panel per parameter family."""
    est, se = fit.params, fit.stderr or {}
    panels = [
        ("baseline μ", true.mu, est.mu, se.get("mu")),
        ("decay β", true.beta, est.beta, se.get("beta")),
        ("branching n = α/β", true.branching.ravel(), est.branching.ravel(),
         None if "alpha" not in se else (se["alpha"] / est.beta[:, None]).ravel()),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.6), constrained_layout=True)
    for ax, (title, t, e, s) in zip(axes, panels):
        lim = max(t.max(), e.max()) * 1.15
        ax.plot([0, lim], [0, lim], color=REF, lw=1.2)
        yerr = None if s is None else np.where(np.isfinite(s), 2 * s, 0)
        ax.errorbar(t, e, yerr=yerr, fmt="o", ms=5, color=SERIES, ecolor=SERIES,
                    elinewidth=1, capsize=0, alpha=0.9)
        ax.set_xlim(-0.02 * lim, lim)
        ax.set_ylim(-0.02 * lim, lim)
        ax.set_aspect("equal")
        ax.set_title(title)
        ax.set_xlabel("true")
        ax.set_ylabel("estimated (±2 s.e.)")
    fig.suptitle(f"Hawkes MLE parameter recovery  ({fit.n_events:,} synthetic events, T={fit.T:g}s)",
                 color=TEXT)
    fig.savefig(path, dpi=150)
    plt.close(fig)


CLASS_LABELS = ("down", "flat", "up")


def plot_confusions(report: dict, k: int, path: Path) -> None:
    """Row-normalised pooled confusion matrices: majority baseline vs QI-only vs full GBM."""
    res = {(r["features"], r["model"]): r for r in report["results"][str(k)]}
    panels = [("majority class", res[("-", "majority")]),
              ("GBM, queue imbalance only", res[("QI only", "gbm")]),
              ("GBM, book + Hawkes features", res[("Book + Hawkes", "gbm")])]
    fig, axes = plt.subplots(1, 3, figsize=(11, 4.2), constrained_layout=True)
    for ax, (title, r) in zip(axes, panels):
        cm = np.array(r["confusion"], dtype=float)
        cmn = cm / cm.sum(1, keepdims=True)
        ax.imshow(cmn, cmap="Blues", vmin=0, vmax=1)
        for i in range(3):
            for j in range(3):
                ax.text(j, i, f"{cmn[i, j]:.2f}", ha="center", va="center", fontsize=10,
                        color="white" if cmn[i, j] > 0.55 else TEXT)
        ax.set_xticks(range(3), CLASS_LABELS)
        ax.set_yticks(range(3), CLASS_LABELS)
        ax.set_xlabel("predicted")
        ax.set_ylabel("actual")
        ax.grid(False)
        ax.set_title(f"{title}\nacc {r['accuracy']['mean']:.3f} · macro-F1 {r['macro_f1']['mean']:.3f} "
                     f"± {r['macro_f1']['std']:.3f}")
    fig.suptitle(f"{report.get('dataset', '')}: mid-price direction, k = {k} events ahead "
                 "(pooled walk-forward test folds, row-normalised)", color=TEXT)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_importance(imp: dict, path: Path, title_prefix: str = "") -> None:
    """Grouped permutation importance, split into move skill vs direction skill."""
    from matplotlib.patches import Patch
    groups = [n for n in imp if n.startswith("[group]")]
    labels = [g.replace("[group] ", "") for g in groups]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.3), sharey=True, layout="constrained")
    for ax, metric, title in zip(axes, ("move_auc", "direction_auc"),
                                 ("Will the mid move?  (move AUC)", "Which way?  (direction AUC, moved samples)")):
        m = np.array([imp[g][metric]["mean"] for g in groups])
        s = np.array([imp[g][metric]["std"] for g in groups])
        colors = [SERIES2 if "Hawkes" in g else SERIES for g in groups]
        ax.barh(range(len(groups)), m, xerr=s, color=colors, height=0.6,
                error_kw={"ecolor": TEXT2, "elinewidth": 1})
        ax.axvline(0, color=REF, lw=1)
        ax.set_yticks(range(len(groups)), labels)
        ax.invert_yaxis()
        ax.grid(axis="y", visible=False)
        ax.set_title(title)
        ax.set_xlabel("drop in AUC when group is shuffled")
    fig.legend(handles=[Patch(color=SERIES, label="book features"),
                        Patch(color=SERIES2, label="fitted Hawkes intensities")],
               loc="outside lower center", ncols=2, frameon=False)
    fig.suptitle(f"{title_prefix + ': ' if title_prefix else ''}grouped permutation importance — "
                 "GBM, book + Hawkes features (mean ± sd over folds)", color=TEXT)
    fig.savefig(path, dpi=150)
    plt.close(fig)
