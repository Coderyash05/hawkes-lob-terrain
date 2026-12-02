import numpy as np
import pandas as pd

from model.lobster import messages_to_events, read_messages, to_lobster_messages
from model.lobster import spread_ties
from sim.orderbook import BookConfig, simulate_lob


def test_round_trip_simulated_events_through_lobster_format(tmp_path):
    sim = simulate_lob(T=600.0, seed=3, config=BookConfig(burn_in_events=100))
    assert sim.ev["t"].size > 1000
    ev = sim.ev
    msgs = to_lobster_messages(ev["t"], ev["type"], ev["size"], np.maximum(ev["price"], 0))
    path = tmp_path / "msg.csv"
    msgs.to_csv(path, header=False, index=False)
    times, types, T, diag = messages_to_events(read_messages(path))
    np.testing.assert_array_equal(types, ev["type"])
    np.testing.assert_allclose(times, ev["t"] - ev["t"][0], atol=1e-6)
    assert diag["executions_merged"] == 0 and diag["tied_events_spread"] == 0


def test_walking_market_order_is_merged_and_ties_are_broken():
    rows = [  # time, type, id, size, price, direction
        (36000.0, 1, 1, 100, 5850000, 1),     # LO_bid
        (36000.5, 4, 2, 50, 5851000, -1),     # buy MO hits ask level 1 ...
        (36000.5, 4, 3, 30, 5852000, -1),     # ... and walks to level 2  -> merged
        (36000.5, 1, 4, 20, 5851000, -1),     # LO_ask at the same timestamp -> tie, spread
        (36001.0, 5, 5, 10, 5851000, -1),     # hidden execution -> dropped
        (36002.0, 3, 1, 100, 5850000, 1),     # CX_bid
    ]
    df = pd.DataFrame(rows, columns=["time", "type", "order_id", "size", "price", "direction"])
    times, types, T, diag = messages_to_events(df, start=36000.0, end=36010.0)
    assert list(types) == [0, 2, 1, 4]
    assert np.all(np.diff(times) > 0)
    assert diag["executions_merged"] == 1
    assert diag["tied_events_spread"] == 1
    assert diag["dropped_hidden_cross_halt"] == 1
    assert T == 10.0


def test_spread_ties_preserves_order_and_untied_times():
    t = np.array([1.0, 1.0, 1.0, 2.0, 3.0, 3.0])
    out, n = spread_ties(t)
    assert n == 3 and np.all(np.diff(out) > 0)
    assert out[0] == 1.0 and out[3] == 2.0 and out[4] == 3.0
    assert np.all(np.abs(out - t) <= 1e-9)
