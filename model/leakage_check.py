"""Leakage checks for the queue-imbalance (QI) result on LOBSTER data.

    python -I model/leakage_check.py --lobster path/to/MSFT_..._message_10.csv

Features are always the book state right after event t. Label variants:

* ``events from t``          sign(mid[t+k] - mid[t])                    (the main pipeline)
* ``events from t+1``        sign(mid[t+1+k] - mid[t+1])                (skip the next event)
* ``events after timestamp`` start at the last event sharing t's exchange timestamp,
                             so same-timestamp continuation events are never in the label
* ``Δ seconds``              sign(mid at ts+Δ - mid at ts), ts = t's exchange timestamp
                             (ref = last event at ts; end = last event with time <= ts + Δ)

Walk-forward purge is exact for every variant: a train sample is kept only if its
label *ends* strictly before the first test sample. Feature-staleness variants
replace QI at t by QI j events earlier, or by QI as of >= L ms before t.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402

from model.features import BOOK_FEATURES, book_features, mid2  # noqa: E402
from model.paths import PRIVATE_RESULTS  # noqa: E402
from model.predict import fold_metrics, make_models  # noqa: E402


def _ts_end(t_raw: np.ndarray) -> np.ndarray:
    """For each event, index of the last event with the same exchange timestamp."""
    return np.searchsorted(t_raw, t_raw, side="right") - 1


def label_variant(ev: dict, kind: str, h: float) -> tuple[np.ndarray, np.ndarray]:
    """Returns (y in {0,1,2} or -1, end index of the label window)."""
    m = mid2(ev)
    n = m.size
    idx = np.arange(n)
    if kind == "events_from_t":
        ref, end = idx, idx + int(h)
    elif kind == "events_from_t+1":
        ref, end = idx + 1, idx + 1 + int(h)
    elif kind == "events_after_timestamp":
        ref = _ts_end(ev["t_raw"])
        end = ref + int(h)
    elif kind == "seconds":
        ref = _ts_end(ev["t_raw"])
        end = np.searchsorted(ev["t_raw"], ev["t_raw"][ref] + h, side="right") - 1
        # a horizon that runs past the end of the data is undefined
        end = np.where(ev["t_raw"][ref] + h > ev["t_raw"][-1], n, end)
    else:
        raise ValueError(kind)
    ok = end < n
    y = np.full(n, -1, np.int64)
    y[ok] = np.sign(m[end[ok]] - m[ref[ok]]).astype(np.int64) + 1
    return y, np.where(ok, end, n)


def stale_qi(ev: dict, qi: np.ndarray, lag_events: int = 0, lag_ms: float = 0.0) -> np.ndarray:
    """QI as known lag_events events earlier, or as of >= lag_ms before t."""
    n = qi.size
    if lag_events:
        out = np.full(n, np.nan)
        out[lag_events:] = qi[:-lag_events]
        return out
    src = np.searchsorted(ev["t_raw"], ev["t_raw"] - lag_ms / 1000.0, side="right") - 1
    # strictly before t's timestamp also when lag_ms is tiny
    out = np.full(n, np.nan)
    ok = src >= 0
    out[ok] = qi[src[ok]]
    return out


def walk_forward(pos: np.ndarray, y: np.ndarray, end: np.ndarray, X: pd.DataFrame,
                 feats: list[str], model: str, n_blocks: int = 6, shuffle: bool = False,
                 seed: int = 0) -> dict:
    rng = np.random.default_rng(seed)
    pos = pos[(y[pos] >= 0) & X.iloc[pos][feats].notna().all(axis=1).to_numpy()]
    edges = np.linspace(pos[0], pos[-1] + 1, n_blocks + 1).astype(int)
    folds = []
    for f in range(1, n_blocks):
        test = pos[(pos >= edges[f]) & (pos < edges[f + 1])]
        train = pos[(pos < edges[f]) & (end[pos] < test[0])]       # label ends before test starts
        ytr = y[train].copy()
        if shuffle:
            ytr = rng.permutation(ytr)
        mdl = make_models(seed)[model]().fit(X.iloc[train][feats], ytr)
        pr = mdl.predict_proba(X.iloc[test][feats])
        folds.append(fold_metrics(y[test], mdl.classes_[pr.argmax(1)], pr))
    return {k: (float(np.mean([f[k] for f in folds])), float(np.std([f[k] for f in folds])))
            for k in ("macro_f1", "move_auc", "direction_auc")}


def raw_qi_direction_auc(y: np.ndarray, qi: np.ndarray, pos: np.ndarray) -> float:
    """No model at all: does the raw QI number rank up-moves above down-moves?"""
    p = pos[(y[pos] != 1) & (y[pos] >= 0) & np.isfinite(qi[pos])]
    return float(roc_auc_score(y[p] == 2, qi[p]))


def main() -> None:
    from model.lobster import _clock, load_lobster_dataset

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--lobster", type=Path, required=True)
    ap.add_argument("--start", default="10:00")
    ap.add_argument("--end", default="12:00")
    ap.add_argument("--stride", type=int, default=2)
    args = ap.parse_args()

    data = load_lobster_dataset(args.lobster, _clock(args.start), _clock(args.end))
    ev = data.ev
    X = book_features(ev)
    qi = X["qi"].to_numpy()
    for j in (1, 5):
        X[f"qi_lag{j}ev"] = stale_qi(ev, qi, lag_events=j)
    for L in (10, 100):
        X[f"qi_lag{L}ms"] = stale_qi(ev, qi, lag_ms=L)
    pos = np.arange(60, ev["t"].size, args.stride)
    ties = np.mean(np.diff(ev["t_raw"]) == 0)

    rows = []

    def add(label_name, y, end, feat_name, feats, model, shuffle=False):
        r = walk_forward(pos, y, end, X, feats, model, shuffle=shuffle)
        moved = y[pos][y[pos] >= 0] != 1
        rows.append({"label": label_name, "features": feat_name, "model": model + (" (shuffled y)" if shuffle else ""),
                     "P(move)": f"{moved.mean():.3f}",
                     "raw-QI dir AUC": f"{raw_qi_direction_auc(y, X[feats[0]].to_numpy(), pos):.3f}"
                     if feats[0].startswith("qi") and len(feats) == 1 else "",
                     **{k: f"{m:.3f} ± {s:.3f}" for k, (m, s) in r.items()}})
        print(rows[-1], flush=True)

    variants = [("k=10 events from t (main)", "events_from_t", 10),
                ("k=10 events from t+1", "events_from_t+1", 10),
                ("k=10 events after t's timestamp", "events_after_timestamp", 10),
                ("Δ = 1 s", "seconds", 1.0),
                ("Δ = 5 s", "seconds", 5.0)]
    labels = {name: label_variant(ev, kind, h) for name, kind, h in variants}
    for name, _, _ in variants:
        y, end = labels[name]
        add(name, y, end, "QI at t", ["qi"], "logreg")
        add(name, y, end, "Book at t", BOOK_FEATURES, "gbm")
    y, end = labels["k=10 events from t (main)"]
    add("k=10 events from t (main)", y, end, "QI at t", ["qi"], "logreg", shuffle=True)
    for j in (1, 5):
        add("k=10 events from t (main)", y, end, f"QI {j} event(s) stale", [f"qi_lag{j}ev"], "logreg")
    y, end = labels["Δ = 1 s"]
    for L in (10, 100):
        add("Δ = 1 s", y, end, f"QI ≥ {L} ms stale", [f"qi_lag{L}ms"], "logreg")

    df = pd.DataFrame(rows)
    md = (f"**Leakage check — {data.name} {args.start}–{args.end}** "
          f"({pos.size:,} candidate samples; {ties:.1%} of consecutive events share an exchange timestamp; "
          "mean ± sd across 5 walk-forward folds, purge = label end before test start)\n\n"
          + "| " + " | ".join(df.columns) + " |\n|" + "---|" * len(df.columns) + "\n"
          + "\n".join("| " + " | ".join(str(v) for v in r) + " |" for r in df.itertuples(index=False))
          + "\n")
    out = PRIVATE_RESULTS / data.name / "leakage_check.md"          # git-ignored (LOBSTER terms)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(md)
    print("\n" + md)


if __name__ == "__main__":
    main()
