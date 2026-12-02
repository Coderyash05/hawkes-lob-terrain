"""Level-2 limit order book driven by an exogenous stream of Hawkes events.

The book lives on an integer tick grid. Each event type acts on aggregate
volume per price level (no individual-order queue priority, i.e. L2):

* LO_bid / LO_ask  - add volume k ticks behind the opposite best
                     (k ~ truncated geometric; k = 0 improves/joins the touch)
* MO_buy / MO_sell - consume volume from the opposite best, walking the book
* CX_bid / CX_ask  - remove a random fraction of one level within the window,
                     level chosen proportional to its volume (this makes depth
                     mean-reverting, so the book has a stationary profile)

Snapshots of the visible window (``n_levels`` ticks on each side of the touch,
empty levels included) are recorded every ``snapshot_every`` events.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

from sim.hawkes import EVENT_TYPES, HawkesParams, default_lob_params, simulate_hawkes

LO_BID, LO_ASK, MO_BUY, MO_SELL, CX_BID, CX_ASK = range(6)


@dataclass
class BookConfig:
    n_levels: int = 40              # visible ticks per side
    grid_size: int = 4096           # internal tick grid (recentred when needed)
    init_depth: int = 12            # initial volume per level
    lo_geom_p: float = 0.30         # P(k) ~ (1-p)^k p for limit-order distance from touch
    size_log_mean: float = 1.2      # order sizes ~ 1 + floor(LogNormal(m, s))
    size_log_sigma: float = 0.7
    mo_size_mult: float = 1.6       # market orders are larger than limit orders
    cancel_frac: tuple[float, float] = (0.2, 0.8)
    refill_ticks: tuple[int, int] = (1, 3)   # an emptied side is refilled this far from the opposite best
    empty_window: int = 4           # a side counts as empty if no volume within this many ticks of the opposite best
    snapshot_every: int = 10
    burn_in_events: int = 2000      # events applied before recording starts


class OrderBook:
    """Aggregate-volume book on an integer tick grid."""

    def __init__(self, cfg: BookConfig, start_tick: int = 10_000,
                 rng: np.random.Generator | int | None = None):
        self.cfg = cfg
        self.rng = np.random.default_rng(rng)
        self.refills = 0                     # how often a side emptied and was refilled
        g = cfg.grid_size
        self.bid = np.zeros(g, dtype=np.int64)
        self.ask = np.zeros(g, dtype=np.int64)
        c = g // 2
        self.bb, self.ba = c - 1, c          # best bid / ask grid indices
        self.bid[: self.bb + 1] = cfg.init_depth
        self.ask[self.ba:] = cfg.init_depth
        self.offset = start_tick - c         # absolute tick = grid index + offset

    # ----- queries ---------------------------------------------------------- #
    @property
    def best_bid(self) -> int:
        return self.bb + self.offset

    @property
    def best_ask(self) -> int:
        return self.ba + self.offset

    @property
    def mid(self) -> float:
        return 0.5 * (self.best_bid + self.best_ask)

    @property
    def spread(self) -> int:
        return self.ba - self.bb

    def depth(self) -> tuple[np.ndarray, np.ndarray]:
        """Volumes at bb, bb-1, ... and ba, ba+1, ... (n_levels each)."""
        L = self.cfg.n_levels
        return self.bid[self.bb - L + 1: self.bb + 1][::-1].copy(), self.ask[self.ba: self.ba + L].copy()

    # ----- events ----------------------------------------------------------- #
    def limit(self, side: int, k: int, size: int) -> int:
        """Place ``size`` at k ticks behind the opposite touch. Returns grid price."""
        k = min(k, self.cfg.n_levels - 1)
        if side == 0:
            px = self.ba - 1 - k
            self.bid[px] += size
            self.bb = max(self.bb, px)
        else:
            px = self.bb + 1 + k
            self.ask[px] += size
            self.ba = min(self.ba, px)
        return px

    def market(self, side: int, size: int) -> tuple[int, int]:
        """side 0 = buy (hits asks), 1 = sell (hits bids). Returns (last grid px, filled).

        Note: side here is the aggressor; the consumed book side is ``1 - side``.
        """
        book = self.ask if side == 0 else self.bid
        step = 1 if side == 0 else -1
        px = self.ba if side == 0 else self.bb
        left = size
        while True:
            take = min(left, book[px])
            book[px] -= take
            left -= take
            if left == 0 or not (0 < px < self.cfg.grid_size - 1):
                break
            px += step
        self._settle_touch(1 - side)
        return px, size - left

    def cancel(self, side: int, u_level: float, frac: float) -> tuple[int, int]:
        """Cancel a fraction of one visible level (chosen ∝ volume). Returns (grid px, qty)."""
        L = self.cfg.n_levels
        if side == 0:
            lo, hi, book = self.bb - L + 1, self.bb + 1, self.bid
        else:
            lo, hi, book = self.ba, self.ba + L, self.ask
        cum = np.cumsum(book[lo:hi])
        if cum[-1] == 0:
            return -1, 0
        px = lo + int(np.searchsorted(cum, u_level * cum[-1], side="right"))
        qty = max(1, int(round(frac * book[px])))
        qty = min(qty, int(book[px]))
        book[px] -= qty
        self._settle_touch(side)
        return px, qty

    def _settle_touch(self, side: int) -> None:
        """Move the bid (side 0) / ask (side 1) touch past emptied levels.

        Empty side: if no volume is left within ``n_levels`` ticks of the
        opposite touch, the side is refilled with the default depth k ticks from
        the opposite best, k ~ U{refill_ticks}. (An earlier version refilled at
        the 40-tick edge; the next limit order -- placed relative to the opposite
        touch -- then teleported the price, and those jumps made up two thirds of
        all mid movement.)
        """
        L, d = min(self.cfg.empty_window, self.cfg.n_levels), self.cfg.init_depth
        lo, hi = self.cfg.refill_ticks
        if side == 0:
            while self.bid[self.bb] == 0:
                if self.bb <= self.ba - L:
                    self.bb = self.ba - int(self.rng.integers(lo, hi + 1))
                    self.bid[self.bb] = d
                    self.refills += 1
                    break
                self.bb -= 1
        else:
            while self.ask[self.ba] == 0:
                if self.ba >= self.bb + L:
                    self.ba = self.bb + int(self.rng.integers(lo, hi + 1))
                    self.ask[self.ba] = d
                    self.refills += 1
                    break
                self.ba += 1

    def recenter_if_needed(self) -> None:
        """Shift the grid so the touch stays far from the edges."""
        g, margin = self.cfg.grid_size, 4 * self.cfg.n_levels
        if margin < self.bb and self.ba < g - margin:
            return
        shift = g // 2 - (self.bb + self.ba) // 2           # >0: move contents up
        d = self.cfg.init_depth
        self.bid = np.roll(self.bid, shift)
        self.ask = np.roll(self.ask, shift)
        if shift > 0:
            self.bid[:shift] = d
            self.ask[:shift] = 0
        else:
            self.bid[shift:] = 0
            self.ask[shift:] = d
        self.bb += shift
        self.ba += shift
        self.offset -= shift


@dataclass
class LOBSimulation:
    """Output of :func:`simulate_lob`. Prices are in integer ticks."""
    params: HawkesParams
    config: BookConfig
    T: float
    seed: int
    # full Hawkes path (used for estimation)
    times: np.ndarray
    types: np.ndarray
    # per-event book state *after* each recorded event (post burn-in)
    ev: dict[str, np.ndarray] = field(default_factory=dict)
    # snapshots every `snapshot_every` recorded events
    snap: dict[str, np.ndarray] = field(default_factory=dict)

    @property
    def names(self) -> tuple[str, ...]:
        return self.params.names

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        arrays = {"times": self.times, "types": self.types}
        arrays.update({f"ev_{k}": v for k, v in self.ev.items()})
        arrays.update({f"snap_{k}": v for k, v in self.snap.items()})
        meta = {"T": self.T, "seed": self.seed, "params": self.params.to_dict(),
                "config": asdict(self.config), "event_types": list(EVENT_TYPES)}
        np.savez_compressed(path, meta=json.dumps(meta), **arrays)

    @classmethod
    def load(cls, path: str | Path) -> "LOBSimulation":
        z = np.load(path, allow_pickle=False)
        meta = json.loads(str(z["meta"]))
        cfg = meta["config"]
        cfg["cancel_frac"] = tuple(cfg["cancel_frac"])
        return cls(params=HawkesParams.from_dict(meta["params"]), config=BookConfig(**cfg),
                   T=meta["T"], seed=meta["seed"], times=z["times"], types=z["types"],
                   ev={k[3:]: z[k] for k in z.files if k.startswith("ev_")},
                   snap={k[5:]: z[k] for k in z.files if k.startswith("snap_")})


def simulate_lob(params: HawkesParams | None = None, T: float = 3600.0, seed: int = 0,
                 config: BookConfig | None = None) -> LOBSimulation:
    """Simulate Hawkes events on [0, T] and replay them through the book."""
    params = params or default_lob_params()
    cfg = config or BookConfig()
    rng = np.random.default_rng(seed)
    times, types = simulate_hawkes(params, T, rng)
    n = times.size

    # pre-draw all randomness
    sizes = 1 + np.floor(rng.lognormal(cfg.size_log_mean, cfg.size_log_sigma, n)).astype(np.int64)
    mo_sizes = 1 + np.floor(sizes * cfg.mo_size_mult).astype(np.int64)
    offsets = rng.geometric(cfg.lo_geom_p, n) - 1
    u_level = rng.random(n)
    fracs = rng.uniform(*cfg.cancel_frac, n)

    book = OrderBook(cfg, rng=rng)     # all per-event draws above are already taken
    n_rec = max(n - cfg.burn_in_events, 0)
    L = cfg.n_levels
    ev = {
        "idx": np.arange(cfg.burn_in_events, n, dtype=np.int64),
        "t": times[cfg.burn_in_events:],
        "type": types[cfg.burn_in_events:],
        "price": np.empty(n_rec, np.int64),   # absolute tick touched (-1: no-op)
        "size": np.empty(n_rec, np.int64),    # executed / added / cancelled volume
        "bid": np.empty(n_rec, np.int64),     # best bid after event
        "ask": np.empty(n_rec, np.int64),
        "bid_sz": np.empty(n_rec, np.int64),  # volume at best bid after event
        "ask_sz": np.empty(n_rec, np.int64),
        "bid_d5": np.empty((n_rec, 5), np.int64),   # volume at best_bid - k, k < 5
        "ask_d5": np.empty((n_rec, 5), np.int64),   # volume at best_ask + k, k < 5
    }
    n_snap = n_rec // cfg.snapshot_every
    snap = {
        "ev_pos": np.empty(n_snap, np.int64),       # index into ev arrays
        "t": np.empty(n_snap),
        "bid": np.empty(n_snap, np.int64),
        "ask": np.empty(n_snap, np.int64),
        "bid_depth": np.empty((n_snap, L), np.int64),   # [:, k] = volume at best_bid - k
        "ask_depth": np.empty((n_snap, L), np.int64),   # [:, k] = volume at best_ask + k
    }

    s = 0
    for m in range(n):
        e = types[m]
        if e == LO_BID or e == LO_ASK:
            px, q = book.limit(e - LO_BID, int(offsets[m]), int(sizes[m])), int(sizes[m])
        elif e == MO_BUY or e == MO_SELL:
            px, q = book.market(e - MO_BUY, int(mo_sizes[m]))
        else:
            px, q = book.cancel(e - CX_BID, u_level[m], fracs[m])
        abs_px = px + book.offset if px >= 0 else -1
        book.recenter_if_needed()

        r = m - cfg.burn_in_events
        if r < 0:
            continue
        ev["price"][r] = abs_px
        ev["size"][r] = q
        ev["bid"][r] = book.best_bid
        ev["ask"][r] = book.best_ask
        ev["bid_sz"][r] = book.bid[book.bb]
        ev["ask_sz"][r] = book.ask[book.ba]
        ev["bid_d5"][r] = book.bid[book.bb - 4: book.bb + 1][::-1]
        ev["ask_d5"][r] = book.ask[book.ba: book.ba + 5]
        if (r + 1) % cfg.snapshot_every == 0 and s < n_snap:
            snap["ev_pos"][s] = r
            snap["t"][s] = times[m]
            snap["bid"][s] = book.best_bid
            snap["ask"][s] = book.best_ask
            snap["bid_depth"][s], snap["ask_depth"][s] = book.depth()
            s += 1

    return LOBSimulation(params=params, config=cfg, T=T, seed=seed,
                         times=times, types=types, ev=ev, snap=snap)
