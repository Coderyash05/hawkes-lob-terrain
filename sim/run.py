"""Simulate a Hawkes-driven LOB and save it to .npz.

    python -m sim.run --T 20000 --seed 0 --out data/sim.npz
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np

from sim.hawkes import EVENT_TYPES
from sim.orderbook import BookConfig, LOBSimulation, simulate_lob


JUMP_BINS = ((0.5, 0.5), (1.0, 1.0), (1.5, 2.0), (2.5, 5.0), (5.5, np.inf))


def mid_jump_table(ev: dict) -> list[tuple[str, float, float]]:
    """Per-event |Δmid| (ticks) among events that move the mid.

    Returns (bin label, share of mid moves, share of total |Δmid|) per bin.
    """
    dm = np.abs(np.diff((ev["bid"] + ev["ask"]) / 2.0))
    dm = dm[dm > 0]
    out = []
    for lo, hi in JUMP_BINS:
        m = (dm >= lo) & (dm <= hi)
        label = f"{lo:g}" if lo == hi else (f"> 5" if np.isinf(hi) else f"{lo:g}–{hi:g}")
        out.append((label, float(m.mean()), float(dm[m].sum() / dm.sum())))
    return out


def mid_jump_report(ev: dict) -> str:
    dm = np.abs(np.diff((ev["bid"] + ev["ask"]) / 2.0))
    lines = [f"mid moves on {np.mean(dm > 0):.3f} of events; max |Δmid| {dm.max():g} ticks",
             f"{'|Δmid| (ticks)':<16}{'share of moves':>16}{'share of |Δmid|':>17}"]
    lines += [f"{lab:<16}{a:>16.3f}{b:>17.3f}" for lab, a, b in mid_jump_table(ev)]
    return "\n".join(lines)


def summarize(sim: LOBSimulation) -> str:
    ev, sn = sim.ev, sim.snap
    mid = 0.5 * (ev["bid"] + ev["ask"])
    spread = ev["ask"] - ev["bid"]
    dmid = np.diff(mid)
    counts = np.bincount(sim.types, minlength=len(EVENT_TYPES))
    lines = [
        f"events: {sim.times.size} on [0, {sim.T:g}]s  ({sim.times.size / sim.T:.2f}/s), "
        f"recorded {ev['t'].size}, snapshots {sn['t'].size}",
        "by type: " + ", ".join(f"{n}={c}" for n, c in zip(EVENT_TYPES, counts)),
        f"spread (ticks): mean {spread.mean():.2f}, P(spread=1) {np.mean(spread == 1):.2f}, max {spread.max()}",
        f"mid changes: {np.mean(dmid != 0):.3f} of events, range {mid.min():.1f}..{mid.max():.1f}",
        f"queue at touch: bid {ev['bid_sz'].mean():.1f}, ask {ev['ask_sz'].mean():.1f}",
        "mean depth by level (bid, first 10): " + " ".join(f"{x:.1f}" for x in sn["bid_depth"].mean(0)[:10]),
        "mean depth by level (bid, last 5):   " + " ".join(f"{x:.1f}" for x in sn["bid_depth"].mean(0)[-5:]),
        mid_jump_report(ev),
    ]
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser(description="Simulate a Hawkes-driven limit order book")
    ap.add_argument("--T", type=float, default=20_000.0, help="horizon in seconds")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--snapshot-every", type=int, default=10)
    ap.add_argument("--out", type=Path, default=Path("data/sim.npz"))
    args = ap.parse_args()

    t0 = time.perf_counter()
    sim = simulate_lob(T=args.T, seed=args.seed, config=BookConfig(snapshot_every=args.snapshot_every))
    print(f"simulated in {time.perf_counter() - t0:.1f}s")
    print(summarize(sim))
    sim.save(args.out)
    print(f"saved -> {args.out}")


if __name__ == "__main__":
    main()
