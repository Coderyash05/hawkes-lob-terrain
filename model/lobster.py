"""Fit the 6-type Hawkes model to a LOBSTER message file and test goodness of fit.

LOBSTER message file columns (no header):
    time (s after midnight), type, order id, size, price (USD x 10000), direction

    type 1 submission | 2 partial cancel | 3 full deletion | 4 visible execution
         5 hidden execution | 6 cross trade | 7 trading halt
    direction  1 = buy limit order, -1 = sell limit order. For executions it is
               the side of the *resting* order, so direction -1 = buyer-initiated.

Mapping to model event types:
    1, +1 -> LO_bid     1, -1 -> LO_ask
    4, -1 -> MO_buy     4, +1 -> MO_sell
    2|3, +1 -> CX_bid   2|3, -1 -> CX_ask
    5, 7 -> dropped (hidden execution: does not change the visible book; halt)
    (type 6, "cross trade", exists only in newer LOBSTER versions; also dropped)

A market order that walks several levels (or hits several resting orders)
appears as several type-4 messages with the same timestamp and direction; these
are merged into one MO event. Remaining exact ties between distinct events get
tiny order-preserving offsets (Hawkes processes are simple point processes).

The data are NOT included in this repo, and neither is anything derived from
them: LOBSTER's terms forbid publicly disseminating the data or "results,
tables, figures, statistics, screenshots, or findings derived from the Data"
without a licence that covers it. All outputs go to the git-ignored private/. LOBSTER sample files are available
from https://lobsterdata.com (sample request / terms flow). Usage:

    python -I model/lobster.py path/to/AAPL_..._message_10.csv --start 10:00 --end 11:00

Fits both a constant baseline and a piecewise-constant baseline (5-min bins).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

if __package__ in (None, ""):                       # allow `python -I model/lobster.py`
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from dataclasses import dataclass  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from sim.hawkes import EVENT_TYPES  # noqa: E402

COLUMNS = ["time", "type", "order_id", "size", "price", "direction"]
_TYPE_MAP = {(1, 1): 0, (1, -1): 1, (4, -1): 2, (4, 1): 3,
             (2, 1): 4, (3, 1): 4, (2, -1): 5, (3, -1): 5}
_INV_MAP = {0: (1, 1), 1: (1, -1), 2: (4, -1), 3: (4, 1), 4: (3, 1), 5: (3, -1)}


def _clock(s: str) -> float:
    """'10:30' or '37800' -> seconds after midnight."""
    if ":" in s:
        parts = [float(x) for x in s.split(":")]
        return parts[0] * 3600 + parts[1] * 60 + (parts[2] if len(parts) > 2 else 0)
    return float(s)


def read_messages(path: str | Path) -> pd.DataFrame:
    df = pd.read_csv(path, header=None, usecols=range(6), names=COLUMNS)
    return df.astype({"time": float, "type": int, "order_id": np.int64, "size": np.int64,
                      "price": np.int64, "direction": int})


def spread_ties(times: np.ndarray) -> tuple[np.ndarray, int]:
    """Make times strictly increasing without reordering.

    The j-th of m events sharing a timestamp t is moved to t + j * g / m, where g
    is the gap to the next distinct timestamp, capped at 1e-9 s (LOBSTER's
    nanosecond resolution), so the order and all other times are unchanged.
    """
    times = times.astype(float).copy()
    if times.size < 2:
        return times, 0
    new_run = np.concatenate([[True], times[1:] != times[:-1]])
    starts = np.flatnonzero(new_run)
    lengths = np.diff(np.concatenate([starts, [times.size]]))
    n_tied = int((lengths - 1).sum())
    for s, m in zip(starts[lengths > 1], lengths[lengths > 1]):
        nxt = times[s + m] if s + m < times.size else times[s] + 1e-9
        g = min(nxt - times[s], 1e-9)
        times[s:s + m] = times[s] + np.arange(m) * g / m
    return times, n_tied


def messages_to_events(df: pd.DataFrame, start: float | None = None,
                       end: float | None = None) -> tuple[np.ndarray, np.ndarray, float, dict]:
    """Return (times relative to window start, types, window length T, diagnostics)."""
    times, etype, T, diag, _ = _events_and_rows(df, start, end)
    return times, etype, T, diag


def _events_and_rows(df: pd.DataFrame, start: float | None, end: float | None):
    """As ``messages_to_events``, plus for each event the df row index of the book
    state right after it (for a merged walking MO: its last execution message)."""
    t0 = df["time"].iloc[0] if start is None else start
    t1 = df["time"].iloc[-1] if end is None else end
    upper = (df["time"] <= t1) if end is None else (df["time"] < t1)   # default window keeps the last event
    w = df[(df["time"] >= t0) & upper]
    keys = list(zip(w["type"], w["direction"]))
    etype = np.array([_TYPE_MAP.get(k, -1) for k in keys], dtype=np.int64)
    keep = etype >= 0
    times = w["time"].to_numpy()[keep] - t0
    etype = etype[keep]
    rows = w.index.to_numpy()[keep]
    diag = {"messages_in_window": int(len(w)), "dropped_hidden_cross_halt": int((~keep).sum())}

    # merge executions sharing timestamp and aggressor side into one market order
    is_mo = (etype == 2) | (etype == 3)
    dup = np.zeros(times.size, bool)
    dup[1:] = is_mo[1:] & (times[1:] == times[:-1]) & (etype[1:] == etype[:-1])
    diag["executions_merged"] = int(dup.sum())
    last_of_group = np.flatnonzero(np.concatenate([~dup[1:], [True]]))
    rows = rows[last_of_group]
    times, etype = times[~dup], etype[~dup]

    # break remaining exact ties, preserving file order (LOBSTER's sequence within a timestamp)
    times, n_tied = spread_ties(times)
    diag["tied_events_spread"] = n_tied
    diag["events"] = int(times.size)
    diag["counts"] = dict(zip(EVENT_TYPES, np.bincount(etype, minlength=6).tolist()))
    return times, etype, float(t1 - t0), diag, rows


@dataclass
class EventDataset:
    """Event stream + per-event book state, in the layout ``model.predict`` expects
    (same keys as ``LOBSimulation.ev``; prices in integer ticks)."""
    name: str
    times: np.ndarray
    types: np.ndarray
    T: float
    ev: dict
    names: tuple[str, ...] = EVENT_TYPES
    diag: dict | None = None


def load_lobster_dataset(message_file: str | Path, start: float, end: float,
                         tick_usd: float = 0.01, name: str | None = None,
                         levels: int = 5) -> EventDataset:
    """Read message + orderbook files and build an :class:`EventDataset` for [start, end).

    ``levels`` > 5 additionally stores the full book (prices in ticks, -1 if the
    level is empty) as ``ev["book_{bid,ask}_{px,sz}"]``, shape (n, levels).
    """
    message_file = Path(message_file)
    df = read_messages(message_file)
    times, etype, T, diag, rows = _events_and_rows(df, start, end)
    ob_file = message_file.with_name(message_file.name.replace("_message_", "_orderbook_"))
    first, last = int(rows.min()), int(rows.max())
    # orderbook row k = book after message k; columns per level: ask px, ask sz, bid px, bid sz
    ob = pd.read_csv(ob_file, header=None, usecols=range(4 * max(levels, 5)), skiprows=first,
                     nrows=last - first + 1).to_numpy(np.int64)[rows - first]
    ask_px, ask_sz, bid_px, bid_sz = (ob[:, k::4] for k in range(4))
    valid = (ask_px[:, 0] < 9_999_999_999) & (bid_px[:, 0] > 0)
    if not valid.all():                           # one side empty: drop those few states
        times, etype, ob = times[valid], etype[valid], ob[valid]
        ask_px, ask_sz, bid_px, bid_sz = (a[valid] for a in (ask_px, ask_sz, bid_px, bid_sz))
    diag["empty_side_states_dropped"] = int((~valid).sum())
    unit = int(round(tick_usd * 10_000))
    ev = {
        "idx": np.arange(times.size), "t": times, "type": etype,
        "t_raw": df["time"].to_numpy()[rows][valid] - start,     # exchange timestamp (ties intact)
        "bid": bid_px[:, 0] // unit, "ask": ask_px[:, 0] // unit,
        "bid_sz": bid_sz[:, 0], "ask_sz": ask_sz[:, 0],
        # LOBSTER levels are *occupied* levels (not consecutive ticks)
        "bid_d5": np.where(bid_px > 0, bid_sz, 0)[:, :5],
        "ask_d5": np.where(ask_px < 9_999_999_999, ask_sz, 0)[:, :5],
    }
    if levels > 5:
        ev["book_bid_px"] = np.where(bid_px > 0, bid_px // unit, -1)
        ev["book_ask_px"] = np.where(ask_px < 9_999_999_999, ask_px // unit, -1)
        ev["book_bid_sz"] = np.where(bid_px > 0, bid_sz, 0)
        ev["book_ask_sz"] = np.where(ask_px < 9_999_999_999, ask_sz, 0)
    return EventDataset(name or message_file.name.split("_")[0], times, etype, T, ev, diag=diag)


def to_lobster_messages(t: np.ndarray, types: np.ndarray, size: np.ndarray, price_ticks: np.ndarray,
                        t_offset: float = 34_200.0, tick_usd: float = 0.01) -> pd.DataFrame:
    """Write simulated events in LOBSTER message format (used for round-trip tests)."""
    tp = np.array([_INV_MAP[int(e)] for e in types])
    return pd.DataFrame({"time": t + t_offset, "type": tp[:, 0], "order_id": np.arange(t.size),
                         "size": size, "price": np.round(price_ticks * tick_usd * 10_000).astype(np.int64),
                         "direction": tp[:, 1]})


def fit_report(times, types, T, bin_minutes: float = 5.0) -> dict:
    """Constant-baseline and piecewise-constant-baseline fits + time-rescaling KS."""
    from model.hawkes_fit import fit_hawkes, ks_exp1, time_rescaled_residuals
    edges = np.append(np.arange(0.0, T, bin_minutes * 60.0), T)
    out = {}
    for label, kw in (("constant μ", {}), (f"μ(t) in {bin_minutes:g}-min bins", {"baseline_edges": edges})):
        fit = fit_hawkes(times, types, T, D=6, names=EVENT_TYPES, beta_bounds=(1e-2, 1e5),
                         n_grid=36, compute_stderr=False, **kw)
        res = time_rescaled_residuals(times, types, fit.params, fit.baseline)
        out[label] = {"fit": fit, "residuals": res, "ks": ks_exp1(res)}
    return out


def print_fit_report(rep: dict) -> None:
    for label, r in rep.items():
        fit, p = r["fit"], r["fit"].params
        print(f"\n== {label}:  loglik {fit.loglik:.1f}  AIC {fit.aic:.1f}  ({fit.n_params} params)")
        print("mu (time avg)", np.round(p.mu, 3))
        print("beta         ", np.round(p.beta, 2))
        print("branching n = alpha/beta (row = target, col = source)")
        print(pd.DataFrame(p.branching, index=EVENT_TYPES, columns=EVENT_TYPES).round(3).to_string())
        print(f"spectral radius {p.spectral_radius:.3f}")
        for name, res, (ks, pv) in zip(EVENT_TYPES, r["residuals"], r["ks"]):
            print(f"  KS vs Exp(1) {name:<8} n={res.size:>6}  D={ks:.4f}  p={pv:.1e}  "
                  f"mean={res.mean():.3f}  var={res.var():.3f}")


def main() -> None:
    import json

    from model.paths import PRIVATE_FIGURES, PRIVATE_RESULTS
    from model.plots import plot_qq

    ap = argparse.ArgumentParser(description="Fit the 6-type Hawkes model to LOBSTER data")
    ap.add_argument("message_file", type=Path)
    ap.add_argument("--start", default="10:00", help="window start, HH:MM or seconds after midnight")
    ap.add_argument("--end", default="11:00")
    ap.add_argument("--bin-minutes", type=float, default=5.0)
    ap.add_argument("--fig-dir", type=Path, default=PRIVATE_FIGURES)
    ap.add_argument("--out-dir", type=Path, default=PRIVATE_RESULTS)
    args = ap.parse_args()

    ticker = args.message_file.name.split("_")[0]
    df = read_messages(args.message_file)
    times, types, T, diag = messages_to_events(df, _clock(args.start), _clock(args.end))
    print(f"{ticker} window {args.start}-{args.end} ({T:.0f}s): {diag}")
    rep = fit_report(times, types, T, args.bin_minutes)
    print_fit_report(rep)

    args.fig_dir.mkdir(parents=True, exist_ok=True)
    fig = args.fig_dir / f"lobster_{ticker}_qq.png"
    plot_qq({k: v["residuals"] for k, v in rep.items()}, EVENT_TYPES, fig, log=True,
            title=f"{ticker} 2012-06-21 {args.start}–{args.end}: time-rescaled residuals vs Exp(1)")
    summary = {"ticker": ticker, "window": [args.start, args.end], "diag": diag, "fits": {
        label: {"loglik": r["fit"].loglik, "aic": r["fit"].aic, "n_params": r["fit"].n_params,
                "params": r["fit"].params.to_dict(), "spectral_radius": r["fit"].params.spectral_radius,
                "baseline_bins": None if r["fit"].baseline is None else r["fit"].baseline.values.tolist(),
                "ks": {n: {"D": ks, "p": pv} for n, (ks, pv) in zip(EVENT_TYPES, r["ks"])}}
        for label, r in rep.items()}}
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / f"lobster_{ticker}_hawkes.json").write_text(json.dumps(summary, indent=2))
    print(f"\nQQ plot -> {fig}")


if __name__ == "__main__":
    main()
