"""Export book snapshots + out-of-sample predictions for the Three.js viz.

Synthetic (default; the committed demo data):

    python -m model.predict --T 40000 --seed 1          # if results/synthetic/predictions_k10.npz is missing
    python -m model.export_viz                          # -> viz/demo/synthetic.json

Real data, from *your own* LOBSTER files (output is git-ignored, see below):

    python -I model/predict.py --lobster <AAPL message csv> --start 10:00 --end 12:00 --stride 2
    python -I model/export_viz.py --lobster-dir data/lobster --tickers AAPL MSFT
                                                        # -> viz/data/<TICKER>.json + manifest.json

LOBSTER's terms forbid publicly disseminating the data or "results, tables,
figures, statistics, screenshots, or findings derived from the Data" without a
licence that covers it, so viz/data/ is git-ignored and the viewer only lists
real tickers when viz/data/manifest.json exists locally.

Each frame carries the book (up to 10 occupied levels per side, as tick
offsets behind the touch + sizes), best bid/ask, the walk-forward test-fold
prediction made at that event (GBM, book + Hawkes features, k = 10 events) with
its realised label, and fitted Hawkes intensities lambda(t-) using parameters
fitted on that fold's training window only (frames before the first test fold
use the fold-1 fit, flagged as in-sample).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402

from model.features import book_features  # noqa: E402
from model.hawkes_fit import fit_hawkes  # noqa: E402
from model.paths import PRIVATE_RESULTS, PUBLIC_RESULTS, VIZ_DEMO, VIZ_REAL  # noqa: E402
from model.predict import walk_forward_folds  # noqa: E402
from sim.hawkes import EVENT_TYPES, intensity_at  # noqa: E402

LEVELS = 10


def _sample_positions(ev: dict, rep: dict) -> tuple[np.ndarray, list]:
    """Identical sample positions and folds to model/predict.py."""
    n = ev["t"].size
    X_book = book_features(ev)
    pos = np.arange(60, n - max(rep["horizons"]), rep["stride"])
    pos = pos[X_book.iloc[pos].notna().all(axis=1).to_numpy()]
    folds = walk_forward_folds(pos, n, ev["t"], rep["n_folds"] + 1, rep["gap_events"])
    return pos, folds


def build_payload(*, times, types, ev_t, fpos, book, rep, pred, folds, beta_bounds, meta) -> dict:
    """book = (bb, ba, boff, bsz, aoff, asz) for the frames; offsets -1 = empty level."""
    t_f = ev_t[fpos]
    test_all = np.concatenate([f.test_pos for f in folds])
    assert np.array_equal(np.sort(pred["ev_pos"]), np.sort(test_all)), "predictions do not match folds"

    lam = np.empty((fpos.size, 6))
    in_sample = np.zeros(fpos.size, bool)
    done = np.zeros(fpos.size, bool)
    fit = None
    for f in folds:
        h = times < f.t_cut
        fit = fit_hawkes(times[h], types[h], f.t_cut, D=6, names=EVENT_TYPES, compute_stderr=False,
                         n_grid=15, beta_bounds=beta_bounds)
        sel = (fpos >= f.test_pos.min()) & (fpos <= f.test_pos.max())
        if f.k == 1:
            pre = fpos < f.test_pos.min()
            sel |= pre
            in_sample |= pre
        lam[sel] = intensity_at(t_f[sel], times, types, fit.params)
        done |= sel
        print(f"[{meta['ticker']}] fold {f.k}: Hawkes fitted on {h.sum()} events, {sel.sum()} frames", flush=True)
    if (~done).any():                                    # frames after the last test sample
        lam[~done] = intensity_at(t_f[~done], times, types, fit.params)

    lookup = {int(p): i for i, p in enumerate(pred["ev_pos"])}
    proba, y = [], []
    for p in fpos:
        j = lookup.get(int(p))
        proba.append(None if j is None else np.round(pred["proba"][j], 3).tolist())
        y.append(-1 if j is None else int(pred["y"][j]))

    bb, ba, boff, bsz, aoff, asz = book
    mid = (bb + ba) / 2
    bpx = np.where(boff >= 0, bb[:, None] - boff, np.nan)
    apx = np.where(aoff >= 0, ba[:, None] + aoff, np.nan)
    reach = np.concatenate([(mid[:, None] - bpx)[boff >= 0], (apx - mid[:, None])[aoff >= 0]])
    res = {(r["features"], r["model"]): r for r in rep["results"][str(rep["main_horizon"])]}
    best, maj = res[("Book + Hawkes", "gbm")], res[("-", "majority")]
    meta = {
        **meta,
        "levels": LEVELS, "frames": int(fpos.size),
        "frame_dt_seconds": float(np.median(np.diff(t_f))),
        "price_reach_ticks": int(np.ceil(np.quantile(reach, 0.98))),
        "size_p99": float(np.quantile(np.concatenate([bsz[bsz > 0], asz[asz > 0]]), 0.99)),
        "event_types": list(EVENT_TYPES),
        "model": "HistGradientBoosting, book + fitted-Hawkes features, walk-forward test folds "
                 "(trained on earlier data only, purge gap 20 events)",
        "label": f"sign of mid change over the next {rep['main_horizon']} events (down / flat / up)",
        "test_metrics": {k: best[k] for k in ("accuracy", "macro_f1", "move_auc", "direction_auc")},
        "majority_baseline": {k: maj[k] for k in ("accuracy", "macro_f1")},
        "first_prediction_frame": int(np.argmax(np.array(y) >= 0)),
    }
    return {
        "meta": meta, "t": np.round(t_f, 3).tolist(),
        "bid": bb.tolist(), "ask": ba.tolist(),
        "boff": boff.tolist(), "bsz": bsz.tolist(), "aoff": aoff.tolist(), "asz": asz.tolist(),
        "proba": proba, "y": y, "lam": np.round(lam, 2).tolist(), "lam_in_sample": in_sample.astype(int).tolist(),
    }


def _occupied(depth: np.ndarray, levels: int = LEVELS) -> tuple[np.ndarray, np.ndarray]:
    """Tick-grid depth (n, L) -> first `levels` occupied levels as (offset, size); -1 / 0 if absent."""
    off = np.full((depth.shape[0], levels), -1, np.int64)
    sz = np.zeros((depth.shape[0], levels), np.int64)
    for r in range(depth.shape[0]):
        k = np.flatnonzero(depth[r] > 0)[:levels]
        off[r, :k.size] = k
        sz[r, :k.size] = depth[r, k]
    return off, sz


def export_synthetic(sim_path: Path, n_frames: int, out: Path) -> Path:
    from sim.orderbook import LOBSimulation, simulate_lob

    rep = json.loads((PUBLIC_RESULTS / "synthetic" / "predict_report.json").read_text())
    pred_path = PUBLIC_RESULTS / "synthetic" / f"predictions_k{rep['main_horizon']}.npz"
    if not pred_path.exists():
        sys.exit(f"{pred_path} missing: run `python -m model.predict --T 40000 --seed 1` first")
    sim = LOBSimulation.load(sim_path) if sim_path.exists() else simulate_lob(T=40_000.0, seed=1)
    assert sim.ev["t"].size == rep["n_events"], "simulation does not match the predict report"
    pred = np.load(pred_path)
    ev, sn = sim.ev, sim.snap
    pos, folds = _sample_positions(ev, rep)

    # frames: sample positions that also have a full-depth snapshot, contiguous window
    # starting ~240 frames before the first test sample
    cand = np.intersect1d(pos, sn["ev_pos"])
    first_test = folds[0].test_pos.min()
    i0 = max(0, int(np.searchsorted(cand, first_test)) - 240)
    fpos = cand[i0: i0 + n_frames]
    s_idx = np.searchsorted(sn["ev_pos"], fpos)
    boff, bsz = _occupied(sn["bid_depth"][s_idx])
    aoff, asz = _occupied(sn["ask_depth"][s_idx])
    book = (sn["bid"][s_idx], sn["ask"][s_idx], boff, bsz, aoff, asz)
    meta = {"ticker": "SYNTH", "display_name": "Synthetic", "kind": "synthetic",
            "date": "simulated", "window": ["sim", "sim"], "t0_seconds": 0.0, "tick_usd": None,
            "source": "Synthetic data from the Hawkes-driven order-book simulator in sim/ (not market data)"}
    payload = build_payload(times=sim.times, types=sim.types, ev_t=ev["t"], fpos=fpos, book=book, rep=rep,
                            pred=pred, folds=folds, beta_bounds=(1e-2, 1e3), meta=meta)
    out.mkdir(parents=True, exist_ok=True)
    path = out / "synthetic.json"
    path.write_text(json.dumps(payload, separators=(",", ":")))
    print(f"[SYNTH] {fpos.size} frames, {path.stat().st_size / 1e6:.2f} MB -> {path}")
    return path


def export_lobster(msg: Path, start: str, end: str, n_frames: int, out: Path) -> dict:
    from model.lobster import _clock, load_lobster_dataset

    t0, t1 = _clock(start), _clock(end)
    data = load_lobster_dataset(msg, t0, t1, levels=LEVELS)
    ev, tk = data.ev, data.name
    rep = json.loads((PRIVATE_RESULTS / tk / "predict_report.json").read_text())
    pred = np.load(PRIVATE_RESULTS / tk / f"predictions_k{rep['main_horizon']}.npz")
    pos, folds = _sample_positions(ev, rep)
    grid = np.linspace(ev["t"][pos[0]], ev["t"][pos[-1]], n_frames)
    fpos = np.unique(pos[np.clip(np.searchsorted(ev["t"][pos], grid), 0, pos.size - 1)])
    bb, ba = ev["bid"][fpos], ev["ask"][fpos]
    bpx, apx = ev["book_bid_px"][fpos], ev["book_ask_px"][fpos]
    book = (bb, ba, np.where(bpx >= 0, bb[:, None] - bpx, -1), ev["book_bid_sz"][fpos],
            np.where(apx >= 0, apx - ba[:, None], -1), ev["book_ask_sz"][fpos])
    meta = {"ticker": tk, "display_name": tk, "kind": "real", "date": msg.name.split("_")[1],
            "window": [start, end], "t0_seconds": t0, "tick_usd": 0.01,
            "source": "LOBSTER file (NASDAQ order book), local copy; not redistributable"}
    payload = build_payload(times=data.times, types=data.types, ev_t=ev["t"], fpos=fpos, book=book, rep=rep,
                            pred=pred, folds=folds, beta_bounds=(1e-2, 1e5), meta=meta)
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"{tk}.json"
    path.write_text(json.dumps(payload, separators=(",", ":")))
    print(f"[{tk}] {fpos.size} frames, {path.stat().st_size / 1e6:.2f} MB -> {path}")
    return payload["meta"]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--lobster-dir", type=Path, help="export real tickers from your LOBSTER files instead")
    ap.add_argument("--tickers", nargs="+", default=["AAPL", "MSFT"])
    ap.add_argument("--start", default="10:00")
    ap.add_argument("--end", default="12:00")
    ap.add_argument("--frames", type=int, default=2400)
    ap.add_argument("--sim", type=Path, default=Path("data/sim_predict.npz"))
    args = ap.parse_args()
    if args.lobster_dir is None:
        export_synthetic(args.sim, args.frames, VIZ_DEMO)
        return
    for tk in args.tickers:
        msg = next(args.lobster_dir.glob(f"*{tk}*/{tk}_*_message_*.csv"))
        export_lobster(msg, args.start, args.end, args.frames, VIZ_REAL)
    tickers = sorted(p.stem for p in VIZ_REAL.glob("*.json") if p.stem != "manifest")
    (VIZ_REAL / "manifest.json").write_text(json.dumps({"tickers": tickers}))
    print(f"manifest: {tickers}  (viz/data/ is git-ignored -- do not publish)")


if __name__ == "__main__":
    main()
