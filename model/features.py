"""Labels and causal features for mid-price direction prediction.

Every feature for sample r uses only information available right after event r
(book state) or strictly before t_r (Hawkes intensities). Labels look k events
ahead. Leakage control between train and test is done in ``model.predict``.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from sim.hawkes import HawkesParams, intensity_at

DOWN, FLAT, UP = 0, 1, 2
CLASS_NAMES = ("down", "flat", "up")


def mid2(ev: dict) -> np.ndarray:
    """Twice the mid price, in ticks (integer, so 'flat' is exact)."""
    return ev["bid"] + ev["ask"]


def label_direction(ev: dict, k: int) -> np.ndarray:
    """y[r] = sign(mid[r + k] - mid[r]) mapped to {0: down, 1: flat, 2: up}; -1 where undefined."""
    m = mid2(ev)
    y = np.full(m.size, -1, dtype=np.int64)
    d = np.sign(m[k:] - m[:-k]) if k > 0 else np.zeros(0)
    y[: m.size - k] = d.astype(np.int64) + 1
    return y


def order_flow_imbalance(ev: dict) -> np.ndarray:
    """Per-event OFI contribution at the touch (Cont, Kukanov & Stoikov 2014)."""
    pb, qb, pa, qa = ev["bid"], ev["bid_sz"], ev["ask"], ev["ask_sz"]
    e = np.zeros(pb.size)
    e[1:] = (qb[1:] * (pb[1:] >= pb[:-1]) - qb[:-1] * (pb[1:] <= pb[:-1])
             - qa[1:] * (pa[1:] <= pa[:-1]) + qa[:-1] * (pa[1:] >= pa[:-1]))
    return e


def _rolling_sum(x: np.ndarray, w: int) -> np.ndarray:
    c = np.concatenate([[0.0], np.cumsum(x, dtype=float)])
    out = c[w:] - c[:-w]
    return np.concatenate([np.full(w - 1, np.nan), out]) if w > 1 else out


def _lag_diff(x: np.ndarray, w: int) -> np.ndarray:
    out = np.full(x.size, np.nan)
    out[w:] = x[w:] - x[:-w]
    return out


BOOK_FEATURES = ["qi", "depth_imb5", "spread", "ofi_10", "ofi_50", "ret_10", "ret_50", "log_dt_10"]


def book_features(ev: dict) -> pd.DataFrame:
    qb, qa = ev["bid_sz"].astype(float), ev["ask_sz"].astype(float)
    db, da = ev["bid_d5"].sum(1).astype(float), ev["ask_d5"].sum(1).astype(float)
    ofi = order_flow_imbalance(ev)
    m = mid2(ev) / 2.0
    t = ev["t"]
    return pd.DataFrame({
        "qi": (qb - qa) / (qb + qa),                    # queue imbalance at the touch
        "depth_imb5": (db - da) / (db + da),             # imbalance over 5 levels
        "spread": (ev["ask"] - ev["bid"]).astype(float),
        "ofi_10": _rolling_sum(ofi, 10),
        "ofi_50": _rolling_sum(ofi, 50),
        "ret_10": _lag_diff(m, 10),                      # recent mid move (ticks)
        "ret_50": _lag_diff(m, 50),
        "log_dt_10": np.log(np.maximum(_lag_diff(t, 10), 1e-9)),   # activity clock
    })


def hawkes_features(t_samples: np.ndarray, times: np.ndarray, types: np.ndarray,
                    params: HawkesParams) -> pd.DataFrame:
    """Fitted intensities lambda(t-) -- strictly-before-t events only -- plus imbalances."""
    lam = intensity_at(t_samples, times, types, params)
    names = params.names
    out = {f"log_lam_{n}": np.log(lam[:, i]) for i, n in enumerate(names)}
    L = dict(zip(names, lam.T))

    def imb(a, b):
        return (a - b) / (a + b)

    out["lam_mo_imb"] = imb(L["MO_buy"], L["MO_sell"])       # aggressive buy vs sell pressure
    out["lam_lo_imb"] = imb(L["LO_bid"], L["LO_ask"])        # passive support
    out["lam_cx_imb"] = imb(L["CX_ask"], L["CX_bid"])        # ask-side withdrawal (bullish)
    out["lam_total_log"] = np.log(lam.sum(1))
    return pd.DataFrame(out)


HAWKES_FEATURES = ([f"log_lam_{n}" for n in ("LO_bid", "LO_ask", "MO_buy", "MO_sell", "CX_bid", "CX_ask")]
                   + ["lam_mo_imb", "lam_lo_imb", "lam_cx_imb", "lam_total_log"])
