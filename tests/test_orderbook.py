import numpy as np

from sim.orderbook import BookConfig, LOBSimulation, OrderBook, simulate_lob


def small_book(**kw):
    return OrderBook(BookConfig(n_levels=5, grid_size=200, init_depth=10, **kw))


def test_limit_inside_spread_improves_touch():
    b = small_book()
    b.market(0, 10)                 # clear the best ask -> spread 2
    assert b.spread == 2
    b.limit(0, 0, 3)                # bid at ba - 1: improves the bid
    assert b.spread == 1 and b.bid[b.bb] == 3


def test_market_order_walks_the_book():
    b = small_book()
    ba0 = b.best_ask
    _, filled = b.market(0, 25)     # 10 + 10 + 5
    assert filled == 25
    assert b.best_ask == ba0 + 2 and b.ask[b.ba] == 5


def test_cancel_removes_volume_and_moves_touch():
    b = small_book()
    total = b.bid.sum()
    px, q = b.cancel(0, u_level=0.999, frac=1.0)   # top of cumsum -> best bid level, all of it
    assert px == b.bb + 1 and q == 10
    assert b.bid.sum() == total - 10


def test_touch_never_falls_beyond_window():
    b = small_book()
    for _ in range(50):
        b.cancel(0, 0.999, 1.0)
        assert b.spread <= b.cfg.n_levels


def test_simulation_invariants(tmp_path):
    sim = simulate_lob(T=1500.0, seed=4, config=BookConfig(burn_in_events=500))
    ev, sn = sim.ev, sim.snap
    assert np.all(ev["ask"] > ev["bid"])
    assert np.all(ev["bid_sz"] > 0) and np.all(ev["ask_sz"] > 0)
    assert sn["bid_depth"].shape == (sn["t"].size, 40) and (sn["bid_depth"] >= 0).all()
    np.testing.assert_array_equal(sn["bid_depth"][:, 0], ev["bid_sz"][sn["ev_pos"]])
    assert 0.02 < np.mean(np.diff(ev["bid"] + ev["ask"]) != 0) < 0.6   # price actually moves

    sim.save(tmp_path / "s.npz")
    back = LOBSimulation.load(tmp_path / "s.npz")
    np.testing.assert_array_equal(back.snap["ask_depth"], sn["ask_depth"])
    np.testing.assert_allclose(back.params.alpha, sim.params.alpha)
