"""Walk-forward mid-price direction prediction on the simulated book.

    python -m model.predict --T 40000 --seed 1 --horizon 10          # synthetic
    python -I model/predict.py --lobster path/to/AAPL_..._message_10.csv --start 10:00 --end 12:00
                                                  # -> private/ (git-ignored; LOBSTER licence terms)

Protocol (leakage controls)
---------------------------
* Label: sign of the mid move over the next ``k`` *events* (down / flat / up).
* Samples are split into contiguous time blocks; fold f trains on blocks < f
  (expanding window) and tests on block f.
* Purge gap: train samples whose index is within ``gap >= k`` events of the
  test start are dropped, so no train label overlaps the test period.
* Hawkes parameters used for features are re-fitted in every fold on events
  strictly before the purge cut; intensity features at t use events strictly
  before t.
* Scalers / models are fit on train rows only (sklearn pipelines).

Reported (mean ± sd across test folds): class balance, accuracy, macro-F1, move
AUC and direction AUC per model and feature set vs a majority-class baseline;
pooled confusion matrices; grouped permutation importance.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import dataclass
from pathlib import Path

if __package__ in (None, ""):                       # allow `python -I model/predict.py`
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from model.features import (
    BOOK_FEATURES,
    CLASS_NAMES,
    HAWKES_FEATURES,
    book_features,
    hawkes_features,
    label_direction,
)
from model.hawkes_fit import fit_hawkes
from model.paths import PRIVATE_FIGURES, PRIVATE_RESULTS, PUBLIC_FIGURES, PUBLIC_RESULTS
from sim.orderbook import LOBSimulation, simulate_lob

FEATURE_SETS = {
    "QI only": ["qi"],
    "QI + Hawkes": ["qi"] + HAWKES_FEATURES,
    "Book": BOOK_FEATURES,
    "Book + Hawkes": BOOK_FEATURES + HAWKES_FEATURES,
}


def make_models(seed: int = 0) -> dict:
    return {
        "logreg": lambda: make_pipeline(
            StandardScaler(), LogisticRegression(class_weight="balanced", max_iter=3000, C=1.0)),
        "gbm": lambda: HistGradientBoostingClassifier(
            class_weight="balanced", max_iter=250, learning_rate=0.05, max_leaf_nodes=31,
            min_samples_leaf=100, l2_regularization=1.0, early_stopping=False, random_state=seed),
    }


@dataclass
class Fold:
    k: int
    train_pos: np.ndarray     # sample positions (indices into the recorded-event arrays)
    test_pos: np.ndarray
    t_cut: float              # Hawkes fit uses events with t < t_cut


def walk_forward_folds(sample_pos: np.ndarray, n_events: int, ev_t: np.ndarray,
                       n_blocks: int, gap: int) -> list[Fold]:
    edges = np.linspace(sample_pos[0], n_events, n_blocks + 1).astype(int)
    folds = []
    for f in range(1, n_blocks):
        test_start, test_end = edges[f], edges[f + 1]
        cut = test_start - gap                          # last train *label* ends before test_start
        train = sample_pos[sample_pos < cut]
        test = sample_pos[(sample_pos >= test_start) & (sample_pos < test_end)]
        folds.append(Fold(f, train, test, float(ev_t[cut])))
    return folds


def macro_f1(y, p):
    return f1_score(y, p, average="macro", labels=[0, 1, 2], zero_division=0)


def move_and_direction_auc(y: np.ndarray, proba: np.ndarray) -> tuple[float, float]:
    """Split skill into two parts.

    move AUC:      does 1 - P(flat) rank moves above non-moves?
    direction AUC: among samples that did move, does P(up) - P(down) rank ups above downs?
    Queue imbalance is a *direction* signal; spread / activity are mostly *move* signals.
    """
    moved = y != 1
    move = roc_auc_score(moved, 1 - proba[:, 1])
    direction = roc_auc_score(y[moved] == 2, proba[moved, 2] - proba[moved, 0])
    return float(move), float(direction)


FEATURE_GROUPS = {
    "queue imbalance": ["qi"],
    "spread": ["spread"],
    "other book (depth, OFI, returns, clock)": [c for c in BOOK_FEATURES if c not in ("qi", "spread")],
    "fitted Hawkes intensities": HAWKES_FEATURES,
}


def permutation_importance(model, X: pd.DataFrame, y: np.ndarray, rng: np.random.Generator,
                           groups: dict[str, list[str]], n_repeats: int = 5) -> dict[str, dict]:
    """Drop in test macro-F1 / move AUC / direction AUC when a column group is shuffled.

    Rows are permuted jointly within a group, so correlated features in the group
    cannot stand in for each other.
    """
    def scores(Xm):
        pr = model.predict_proba(Xm)
        return np.array([macro_f1(y, pr.argmax(1)), *move_and_direction_auc(y, pr)])

    base = scores(X)
    out = {}
    for g, cols in groups.items():
        drops = []
        for _ in range(n_repeats):
            Xp = X.copy()
            perm = rng.permutation(len(Xp))
            Xp[cols] = Xp[cols].to_numpy()[perm]
            drops.append(base - scores(Xp))
        d = np.mean(drops, axis=0)
        out[g] = {"macro_f1": float(d[0]), "move_auc": float(d[1]), "direction_auc": float(d[2])}
    return out


METRICS = ("accuracy", "macro_f1", "move_auc", "direction_auc")


def fold_metrics(y: np.ndarray, pred: np.ndarray, proba: np.ndarray) -> dict[str, float]:
    move, direction = move_and_direction_auc(y, proba)
    return {"accuracy": float(accuracy_score(y, pred)), "macro_f1": float(macro_f1(y, pred)),
            "move_auc": move, "direction_auc": direction}


def run(data, horizons=(5, 10, 20), main_k: int = 10, n_blocks: int = 6, stride: int = 3,
        tag: str = "synthetic", out_root: Path = Path("results"), fig_dir: Path = Path("docs/figures"),
        beta_bounds: tuple[float, float] = (1e-2, 1e3), seed: int = 0) -> dict:
    """``data``: anything with ``times, types, ev, names`` (LOBSimulation or lobster.EventDataset)."""
    ev, names = data.ev, tuple(data.names)
    n = ev["t"].size
    gap = max(horizons)                                   # >= every horizon used
    X_book = book_features(ev)
    labels = {k: label_direction(ev, k) for k in horizons}

    pos = np.arange(60, n - max(horizons), stride)
    pos = pos[X_book.iloc[pos].notna().all(axis=1).to_numpy()]
    folds = walk_forward_folds(pos, n, ev["t"], n_blocks, gap)
    rng = np.random.default_rng(seed)
    models = make_models(seed)

    report: dict = {"dataset": tag, "n_events": int(n), "n_samples": int(pos.size), "stride": stride,
                    "gap_events": gap, "n_folds": len(folds), "horizons": list(horizons),
                    "main_horizon": main_k, "class_balance": {}, "folds": [], "results": {}}

    per_fold: dict = {}       # (k, set, model) -> list of fold metric dicts
    pooled: dict = {}         # (k, set, model) -> list of (y, pred) for confusion matrices
    balance: dict = {k: [] for k in horizons}
    importances: list[dict] = []
    main_probs = []

    for fold in folds:
        t0 = time.perf_counter()
        hmask = data.times < fold.t_cut
        hfit = fit_hawkes(data.times[hmask], data.types[hmask], fold.t_cut, D=len(names), names=names,
                          compute_stderr=False, n_grid=15, beta_bounds=beta_bounds)
        rows = np.concatenate([fold.train_pos, fold.test_pos])
        Xh = hawkes_features(ev["t"][rows], data.times, data.types, hfit.params)
        X = pd.concat([X_book.iloc[rows].reset_index(drop=True), Xh], axis=1)
        ntr = fold.train_pos.size
        Xtr, Xte = X.iloc[:ntr], X.iloc[ntr:]
        report["folds"].append({
            "fold": fold.k, "n_train": int(ntr), "n_test": int(fold.test_pos.size),
            "t_cut": fold.t_cut, "hawkes_spectral_radius": hfit.params.spectral_radius,
            "hawkes_events": int(hmask.sum())})

        for k in horizons:
            ytr, yte = labels[k][fold.train_pos], labels[k][fold.test_pos]
            balance[k].append(np.bincount(yte, minlength=3) / yte.size)
            prior = np.bincount(ytr, minlength=3) / ytr.size
            runs = [("-", "majority", np.full_like(yte, prior.argmax()), np.tile(prior, (yte.size, 1)))]
            for set_name, cols in FEATURE_SETS.items():
                if k != main_k and set_name not in ("QI only", "Book + Hawkes"):
                    continue
                for m_name, make in models.items():
                    mdl = make().fit(Xtr[cols], ytr)
                    pr = mdl.predict_proba(Xte[cols])
                    runs.append((set_name, m_name, mdl.classes_[pr.argmax(1)], pr))
                    if k == main_k and set_name == "Book + Hawkes" and m_name == "gbm":
                        importances.append(
                            {**permutation_importance(mdl, Xte[cols], yte, rng, {c: [c] for c in cols}),
                             **{f"[group] {g}": v for g, v in permutation_importance(
                                 mdl, Xte[cols], yte, rng, FEATURE_GROUPS).items()}})
                        main_probs.append(np.column_stack([fold.test_pos, ev["t"][fold.test_pos], yte, pr]))
            for set_name, m_name, p, pr in runs:
                per_fold.setdefault((k, set_name, m_name), []).append(fold_metrics(yte, p, pr))
                pooled.setdefault((k, set_name, m_name), []).append((yte, p))
        print(f"[{tag}] fold {fold.k}: train {ntr}, test {fold.test_pos.size}, "
              f"hawkes on {hmask.sum()} events, {time.perf_counter() - t0:.1f}s", flush=True)

    # ---- aggregate: mean ± sd across folds --------------------------------- #
    for k in horizons:
        b = np.array(balance[k])
        report["class_balance"][k] = {c: {"mean": float(b[:, i].mean()), "std": float(b[:, i].std())}
                                      for i, c in enumerate(CLASS_NAMES)}
    for (k, set_name, m_name), fm in per_fold.items():
        yt = np.concatenate([a for a, _ in pooled[(k, set_name, m_name)]])
        yp = np.concatenate([b for _, b in pooled[(k, set_name, m_name)]])
        entry = {"features": set_name, "model": m_name,
                 "confusion": confusion_matrix(yt, yp, labels=[0, 1, 2]).tolist()}
        for m in METRICS:
            vals = [f[m] for f in fm]
            entry[m] = {"mean": float(np.mean(vals)), "std": float(np.std(vals)), "folds": vals}
        report["results"].setdefault(str(k), []).append(entry)
    report["permutation_importance"] = {
        name: {metric: {"mean": float(np.mean([f[name][metric] for f in importances])),
                        "std": float(np.std([f[name][metric] for f in importances]))}
               for metric in ("macro_f1", "move_auc", "direction_auc")}
        for name in importances[0]}

    out_dir = out_root / tag
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "predict_report.json").write_text(json.dumps(report, indent=2))
    probs = np.concatenate(main_probs)
    np.savez_compressed(out_dir / f"predictions_k{main_k}.npz", ev_pos=probs[:, 0].astype(np.int64),
                        t=probs[:, 1], y=probs[:, 2].astype(np.int64), proba=probs[:, 3:])
    (out_dir / "predict_table.md").write_text(results_markdown(report) + "\n"
                                               + importance_markdown(report["permutation_importance"]))
    from model.plots import plot_confusions, plot_importance
    fig_dir.mkdir(parents=True, exist_ok=True)
    plot_confusions(report, main_k, fig_dir / f"{tag}_confusion.png")
    plot_importance(report["permutation_importance"], fig_dir / f"{tag}_importance.png", title_prefix=tag)
    return report


def pm(d: dict, nd: int = 3) -> str:
    return f"{d['mean']:.{nd}f} ± {d['std']:.{nd}f}"


def results_markdown(rep: dict) -> str:
    k = rep["main_horizon"]
    lines = [f"**Class balance** — {rep['dataset']} (share of test samples, mean ± sd across folds)", "",
             "| horizon k | down | flat | up |", "|---|---|---|---|"]
    for h, d in rep["class_balance"].items():
        lines.append(f"| {h} | {pm(d['down'])} | {pm(d['flat'])} | {pm(d['up'])} |")
    lines += ["", f"**Horizon k = {k} events** — {rep['dataset']}, walk-forward, {rep['n_folds']} test folds, "
              f"purge gap {rep['gap_events']} events, {rep['n_samples']:,} samples (mean ± sd across folds)", "",
              "| features | model | accuracy | macro-F1 | move AUC | direction AUC |",
              "|---|---|---|---|---|---|"]
    for r in rep["results"][str(k)]:
        lines.append(f"| {r['features']} | {r['model']} | " + " | ".join(pm(r[m]) for m in METRICS) + " |")
    lines += ["", "**Horizon sweep** (macro-F1, mean ± sd across folds)", "",
              "| k | majority | QI only (gbm) | Book + Hawkes (gbm) | Book + Hawkes (logreg) |",
              "|---|---|---|---|---|"]
    for h in rep["horizons"]:
        res = {(r["features"], r["model"]): r["macro_f1"] for r in rep["results"][str(h)]}
        lines.append(f"| {h} | {pm(res[('-', 'majority')])} | {pm(res[('QI only', 'gbm')])} | "
                     f"{pm(res[('Book + Hawkes', 'gbm')])} | {pm(res[('Book + Hawkes', 'logreg')])} |")
    return "\n".join(lines) + "\n"


def importance_markdown(imp: dict) -> str:
    lines = ["**Permutation importance** (drop when shuffled; GBM, book + Hawkes, mean ± sd across folds)", "",
             "| feature / group | macro-F1 | move AUC | direction AUC |", "|---|---|---|---|"]
    order = sorted(imp, key=lambda n: (not n.startswith("[group]"), -imp[n]["macro_f1"]["mean"]))
    for n in order:
        v = imp[n]
        lines.append(f"| {n} | " + " | ".join(
            f"{v[m]['mean']:+.4f} ± {v[m]['std']:.4f}" for m in ("macro_f1", "move_auc", "direction_auc")) + " |")
    return "\n".join(lines) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser(description="Walk-forward mid-price direction prediction")
    src = ap.add_mutually_exclusive_group()
    src.add_argument("--sim", type=Path, help="load a saved simulation (.npz) instead of simulating")
    src.add_argument("--lobster", type=Path, help="LOBSTER message file (orderbook file alongside)")
    ap.add_argument("--start", default="10:00", help="LOBSTER window start")
    ap.add_argument("--end", default="12:00", help="LOBSTER window end")
    ap.add_argument("--T", type=float, default=40_000.0)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--horizon", type=int, default=10)
    ap.add_argument("--stride", type=int, default=3)
    ap.add_argument("--save-sim", type=Path, default=Path("data/sim_predict.npz"))
    args = ap.parse_args()

    beta_bounds = (1e-2, 1e3)
    out_root, fig_dir = PUBLIC_RESULTS, PUBLIC_FIGURES
    if args.lobster:
        out_root, fig_dir = PRIVATE_RESULTS, PRIVATE_FIGURES      # licensed data: never public
        from model.lobster import _clock, load_lobster_dataset
        data = load_lobster_dataset(args.lobster, _clock(args.start), _clock(args.end))
        tag = data.name
        beta_bounds = (1e-2, 1e5)               # real inter-event times reach microseconds
        print(f"{tag} {args.start}-{args.end}: {data.diag}")
    elif args.sim:
        data, tag = LOBSimulation.load(args.sim), "synthetic"
    else:
        data, tag = simulate_lob(T=args.T, seed=args.seed), "synthetic"
        data.save(args.save_sim)
    horizons = tuple(sorted({5, args.horizon, 20}))
    rep = run(data, horizons=horizons, main_k=args.horizon, stride=args.stride, tag=tag,
              beta_bounds=beta_bounds, out_root=out_root, fig_dir=fig_dir)
    print(results_markdown(rep))
    print(importance_markdown(rep["permutation_importance"]))


if __name__ == "__main__":
    main()
