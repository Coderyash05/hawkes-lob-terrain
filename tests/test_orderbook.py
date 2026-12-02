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


def test_emptied_side_refills_near_opposite_best():
    """Wiping out the bid side never opens a gap: the bid is refilled 1-3 ticks below the ask."""
    b = small_book(empty_window=4)
    for _ in range(50):
        b.cancel(0, 0.999, 1.0)                       # remove the whole best-bid level each time
        assert 1 <= b.spread <= 4
    assert b.refills > 0
    b.bid[:] = 0                                      # the entire bid side disappears
    b.bid[b.bb] = 1
    b.cancel(0, 0.999, 1.0)
    lo, hi = b.cfg.refill_ticks
    assert lo <= b.spread <= hi and b.bid[b.bb] == b.cfg.init_depth


def test_multi_tick_mid_jumps_are_rare():
    """Moves of more than one tick are a small share of total mid movement (was ~85% with the old reservoir)."""
    from sim.run import mid_jump_table
    sim = simulate_lob(T=3000.0, seed=11, config=BookConfig(burn_in_events=500))
    dm = np.abs(np.diff((sim.ev["bid"] + sim.ev["ask"]) / 2))
    moves = dm[dm > 0]
    assert moves[moves > 1].sum() / moves.sum() < 0.25
    assert dm.max() <= 2.0
    assert mid_jump_table(sim.ev)[-1][2] == 0.0      # no jumps > 5 ticks at all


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
