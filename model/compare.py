"""Market-microstructure comparison: synthetic vs AAPL (small tick) vs MSFT (large tick).

    python -I model/compare.py --lobster-dir data/lobster --start 10:00 --end 12:00

Writes private/results/market_stats.json, private/results/compare_table.md and
private/figures/spread_distribution.png (git-ignored: derived from LOBSTER data).
Model results are read from {results,private/results}/<dataset>/predict_report.json.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402

from model.features import label_direction, mid2  # noqa: E402
from model.paths import PRIVATE_FIGURES, PRIVATE_RESULTS, PUBLIC_RESULTS  # noqa: E402


def market_stats(ev: dict, seconds: float) -> dict:
    spread = ev["ask"] - ev["bid"]
    m = mid2(ev)
    dm = np.diff(m)
    moves = dm != 0
    sizes = np.abs(dm[moves]) / 2.0
    counts = np.bincount(np.minimum(spread, 60))
    return {
        "events": int(spread.size),
        "events_per_sec": float(spread.size / seconds),
        "spread_mean": float(spread.mean()), "spread_median": float(np.median(spread)),
        "p_spread_1": float(np.mean(spread == 1)), "p_spread_2": float(np.mean(spread == 2)),
        "p_spread_ge3": float(np.mean(spread >= 3)),
        "spread_hist": (counts / counts.sum()).tolist(),          # index = ticks (60 = 60+)
        "p_mid_moves_per_event": float(moves.mean()),
        "mid_move_median_ticks": float(np.median(sizes)),
        "p_flat_k10": float(np.mean(label_direction(ev, 10)[:-10] == 1)),
        "queue_at_touch_mean": float(np.mean((ev["bid_sz"] + ev["ask_sz"]) / 2)),
    }


def compare_markdown(stats: dict, reports: dict) -> str:
    names = list(stats)
    head = "| | " + " | ".join(names) + " |\n|---|" + "---|" * len(names)
    rows = [
        ("events / second", lambda s: f"{s['events_per_sec']:.1f}"),
        ("spread: mean / median (ticks)", lambda s: f"{s['spread_mean']:.1f} / {s['spread_median']:.0f}"),
        ("P(spread = 1 tick)", lambda s: f"{s['p_spread_1']:.3f}"),
        ("P(spread = 2 ticks)", lambda s: f"{s['p_spread_2']:.3f}"),
        ("P(spread ≥ 3 ticks)", lambda s: f"{s['p_spread_ge3']:.3f}"),
        ("P(mid changes on an event)", lambda s: f"{s['p_mid_moves_per_event']:.3f}"),
        ("median |mid change| when it moves (ticks)", lambda s: f"{s['mid_move_median_ticks']:.1f}"),
        ("P(flat over k = 10 events)", lambda s: f"{s['p_flat_k10']:.3f}"),
        ("mean queue at touch (shares / lots)", lambda s: f"{s['queue_at_touch_mean']:.0f}"),
    ]
    out = ["**Market statistics**", "", head]
    out += [f"| {label} | " + " | ".join(f(stats[n]) for n in names) + " |" for label, f in rows]

    def cell(rep, feats, model, metric):
        r = next(r for r in rep["results"][str(rep["main_horizon"])]
                 if r["features"] == feats and r["model"] == model)[metric]
        return f"{r['mean']:.3f} ± {r['std']:.3f}"

    have = [n for n in names if n in reports]
    if have:
        out += ["", "**Model results, k = 10 events** (mean ± sd across walk-forward test folds)", "",
                "| metric | features | model | " + " | ".join(have) + " |",
                "|---|---|---|" + "---|" * len(have)]
        for metric, label in (("macro_f1", "macro-F1"), ("move_auc", "move AUC"),
                              ("direction_auc", "direction AUC")):
            for feats, model in (("-", "majority"), ("QI only", "logreg"), ("QI only", "gbm"),
                                 ("Book", "logreg"), ("Book + Hawkes", "logreg"), ("Book + Hawkes", "gbm")):
                out.append(f"| {label} | {feats} | {model} | "
                           + " | ".join(cell(reports[n], feats, model, metric) for n in have) + " |")
        out += ["", "**Grouped permutation importance** (drop in AUC when shuffled; GBM, book + Hawkes)", "",
                "| group | " + " | ".join(f"{n} move / direction" for n in have) + " |",
                "|---|" + "---|" * len(have)]
        groups = [g for g in reports[have[0]]["permutation_importance"] if g.startswith("[group]")]
        for g in groups:
            cells = []
            for n in have:
                v = reports[n]["permutation_importance"][g]
                cells.append(f"{v['move_auc']['mean']:+.3f} / {v['direction_auc']['mean']:+.3f}")
            out.append(f"| {g.replace('[group] ', '')} | " + " | ".join(cells) + " |")
    return "\n".join(out) + "\n"


def plot_spreads(stats: dict, path: Path) -> None:
    from matplotlib.ticker import MaxNLocator

    from model.plots import SERIES, TEXT, plt
    fig, axes = plt.subplots(1, len(stats), figsize=(3.6 * len(stats), 3.2), layout="constrained")
    for ax, (name, s) in zip(np.atleast_1d(axes), stats.items()):
        h = np.array(s["spread_hist"])
        top = min(len(h) - 1, max(3, int(np.searchsorted(np.cumsum(h), 0.995)) + 1))
        ax.bar(np.arange(1, top + 1), h[1: top + 1], color=SERIES, width=0.8)
        med = int(s["spread_median"])
        ax.set_title(f"{name}  (median spread {med} tick{'s' if med != 1 else ''})")
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        ax.set_xlabel("spread (ticks)")
        ax.set_ylabel("share of events")
        ax.grid(axis="x", visible=False)
    fig.suptitle("Bid-ask spread distribution (tick = $0.01; synthetic: model ticks)", color=TEXT)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main() -> None:
    from model.lobster import _clock, load_lobster_dataset
    from sim.orderbook import LOBSimulation

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--lobster-dir", type=Path, default=Path("data/lobster"))
    ap.add_argument("--tickers", nargs="+", default=["AAPL", "MSFT"])
    ap.add_argument("--sim", type=Path, default=Path("data/sim_predict.npz"))
    ap.add_argument("--start", default="10:00")
    ap.add_argument("--end", default="12:00")
    args = ap.parse_args()

    stats = {}
    if args.sim.exists():
        sim = LOBSimulation.load(args.sim)
        stats["synthetic"] = market_stats(sim.ev, sim.ev["t"][-1] - sim.ev["t"][0])
    t0, t1 = _clock(args.start), _clock(args.end)
    for tk in args.tickers:
        msg = next(args.lobster_dir.glob(f"*{tk}*/{tk}_*_message_*.csv"))
        stats[tk] = market_stats(load_lobster_dataset(msg, t0, t1).ev, t1 - t0)
    reports = {}
    for n in stats:
        p = (PUBLIC_RESULTS if n == "synthetic" else PRIVATE_RESULTS) / n / "predict_report.json"
        if p.exists():
            reports[n] = json.loads(p.read_text())
    PRIVATE_RESULTS.mkdir(parents=True, exist_ok=True)
    PRIVATE_FIGURES.mkdir(parents=True, exist_ok=True)
    (PRIVATE_RESULTS / "market_stats.json").write_text(json.dumps(stats, indent=2))
    md = compare_markdown(stats, reports)
    (PRIVATE_RESULTS / "compare_table.md").write_text(md)
    plot_spreads(stats, PRIVATE_FIGURES / "spread_distribution.png")
    print(md)


if __name__ == "__main__":
    main()
