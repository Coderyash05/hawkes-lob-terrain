# Hawkes LOB Terrain

A limit order book driven by a 6-dimensional Hawkes process, a maximum-likelihood estimator that
recovers the generating parameters, a leakage-controlled mid-price direction predictor, and a Three.js
"terrain" that replays the book with the model's out-of-sample predictions. The same pipeline runs on
LOBSTER order-book files you are licensed for; real-data results stay on your machine (see
[Real data](#real-data-lobster-bring-your-own-licence)).

**Live demo:** <https://coderyash05.github.io/hawkes-lob-terrain/> (the viz on synthetic data; drag to orbit).

> **Data.** Everything published in this repository (numbers, figures, the GIF, the viz demo) comes from
> the **synthetic** simulator in `sim/`. None of it is observed market data.

![Hawkes LOB Terrain viz on synthetic data: order-book terrain with out-of-sample predictions](docs/viz.gif)

*The viz on synthetic data, replayed at about 34× simulated time. Bids are teal, asks coral, and the white line
is the mid. The arrow is the model's out-of-sample prediction for the next 10 events; it flashes ✓/✗ once the
outcome is known. See [Visualization](#visualization).*

## Status

| Stage | Status |
|---|---|
| `sim/` Hawkes simulator (Ogata thinning) + L2 order book | done |
| `model/hawkes_fit.py` MLE (constant or piecewise-constant baseline) + time-rescaling GoF | done |
| `model/predict.py` walk-forward mid-price direction predictor | done |
| `model/lobster.py`, `model/compare.py`, `model/leakage_check.py` real-data pipeline | done; outputs private |
| `viz/` Three.js terrain with out-of-sample predictions | done (synthetic demo; real data local only) |
| `tests/` 24 tests: parameter recovery, likelihood, book invariants, LOBSTER parsing, fold leakage | passing |

## Model

Six event types: limit / market / cancel × bid / ask
(`LO_bid, LO_ask, MO_buy, MO_sell, CX_bid, CX_ask`). The intensity of type *i* is

$$
\lambda_i(t) = \mu_i(t) + \sum_{j=1}^{6} \sum_{t^j_m < t} \alpha_{ij}\, e^{-\beta_i (t - t^j_m)}
$$

`alpha[i, j]` is the jump in λ<sub>i</sub> caused by one type-*j* event. The decay
β<sub>i</sub> belongs to the target type. The branching matrix
n<sub>ij</sub> = α<sub>ij</sub>/β<sub>i</sub> must have spectral radius < 1 for stationarity. The baseline
μ<sub>i</sub>(t) is either constant or piecewise constant in time bins.

**Simulation.** Ogata thinning. With α ≥ 0 every intensity decays between events, so the current total
intensity is an exact upper bound until the next candidate.

**Order book.** Integer tick grid with aggregate volume per level. Limit orders land *k* ~ Geometric ticks behind the
opposite touch. Market orders walk the book. Cancels remove a random fraction of a visible level, chosen in
proportion to its volume, which makes depth mean-revert. A side counts as **empty** when no volume is left within
4 ticks of the opposite best. It is then refilled with the default depth 1–3 ticks (uniform) from the opposite
best, so the spread never exceeds 4 ticks. Snapshots of 40 levels per side are recorded every *N* events.

### Empty-side refill (fixed simulator artefact)

An earlier version refilled an emptied side at a 40-tick "liquidity reservoir". The next limit order, placed
relative to the opposite touch, then teleported the price, sometimes several times in a row. Refilling at the
40-tick edge but 1–3 ticks from the opposite best was not enough on its own (moves > 1 tick were still 60% of
mid movement), because the book is thin away from the touch. Defining "empty" as "no volume within 4 ticks" fixes
it. Mid jump sizes on the 140k-event simulation used below (T = 40,000 s, seed 1), old rule vs current rule:

| \|Δmid\| per event (ticks) | share of mid moves, before | after | share of total \|Δmid\|, before | after |
|---|---|---|---|---|
| 0.5 | 0.471 | 0.677 | 0.085 | 0.486 |
| 1 | 0.189 | 0.254 | 0.068 | 0.365 |
| 1.5–2 | 0.140 | 0.069 | 0.084 | 0.149 |
| 2.5–5 | 0.085 | 0.000 | 0.099 | 0.000 |
| > 5 | 0.115 | 0.000 | 0.664 | 0.000 |

After: mid moves on 0.124 of events (before 0.159); largest move 1.5 ticks (before 19.5); moves > 1 tick are 14.9% of total |Δmid| (before 84.7%); mean spread 1.37 ticks (before 2.22), P(spread = 1) 0.744, P(spread ≥ 3) 0.093, max spread 4 (before 40).

**Independent check on another seed** (`python -m sim.run --T 20000 --seed 0`, 68,199 recorded events; the
window rule was chosen on seed 1). The mid moves on 12.2% of events, the largest move is 1.5 ticks, and the
spread is 1 tick 75% of the time with a max of 4.

| \|Δmid\| per event (ticks) | share of mid moves | share of total \|Δmid\| |
|---|---|---|
| 0.5 | 0.681 | 0.489 |
| 1 | 0.246 | 0.353 |
| 1.5–2 | 0.073 | 0.158 |
| 2.5–5 | 0 | 0 |
| > 5 | 0 | 0 |

Moves > 1 tick are 15.8% of total \|Δmid\|, against 14.9% on seed 1.

## Estimation

The log-likelihood separates by target type:

$$
\log L_i = \sum_{t_k \in \text{type } i} \log\Big(\mu_i(t_k) + \sum_j \alpha_{ij} A_{ij}(t_k)\Big)
\;-\; \int_0^T \mu_i \;-\; \sum_j \frac{\alpha_{ij}}{\beta_i}\big(N_j(T) - A_{ij}(T)\big),
\qquad A_{ij}(t) = \sum_{t^j_m < t} e^{-\beta_i (t - t^j_m)}
$$

*A* follows the recursion V<sub>m</sub> = 1 + e<sup>−β(t<sub>m</sub>−t<sub>m−1</sub>)</sup> V<sub>m−1</sub>. It is
evaluated vectorised in log space with `np.logaddexp.accumulate`. A plain-loop reference implementation
(`sim.hawkes.loglik_recursive`) agrees with it to 1e-10.

For fixed β<sub>i</sub>, the row likelihood is **concave** in the baseline values and α<sub>i·</sub>; a
piecewise baseline simply replaces the constant column with bin-indicator columns. It is solved by
L-BFGS-B with an analytic gradient. β<sub>i</sub> is then chosen by maximising the profile likelihood (log
grid plus bounded Brent). Standard errors come from a numerical Hessian.

**Goodness of fit.** By the time-rescaling theorem, compensator increments
Λ<sub>i</sub>(t<sub>k</sub>) − Λ<sub>i</sub>(t<sub>k−1</sub>) are i.i.d. Exp(1) under the true model.

On synthetic data the estimator recovers the truth. Across 8 seeds with about 28k events each, μ is within 10%,
β within 17%, and every branching entry within 0.04. All interior parameters fall within 4 s.e., and the
QQ plots sit inside the 95% band. (The Hawkes event stream is unaffected by the order-book limitation above.)

![parameter recovery](docs/figures/hawkes_recovery.png)
![QQ plot, synthetic](docs/figures/hawkes_qq.png)

## Mid-price direction prediction

**Task.** At event *r*, predict the sign of mid(*r + k*) − mid(*r*): down, flat or up. The horizon *k* is
counted in events. The main results use *k* = 10, with a sweep over 5, 10 and 20.

**Leakage controls** (`model/predict.py`, tested in `tests/test_predict.py`)
- Walk-forward over 6 contiguous blocks: fold *f* trains on blocks < *f* (expanding) and tests on block *f*.
- A purge gap of 20 events (≥ every horizon) before each test block, so no train label overlaps the test period.
- Hawkes parameters for the intensity features are **re-fitted in every fold on train-window events only**;
  the intensity at *t* uses events strictly before *t*.
- Scalers and models are fitted on train rows only, with balanced class weights.

`model/leakage_check.py` adds stress tests for any dataset:
- labels starting at t+1, or after every event sharing t's exchange timestamp;
- clock-time horizons (Δ seconds) with an exact time-based purge;
- deliberately stale features (n events, or ≥ L ms, old);
- a shuffled-label control.

**Features.**
- Queue imbalance (QI) at the touch.
- Book: 5-level depth imbalance, spread, OFI over 10 and 50 events, mid return over 10 and 50 events, and an event clock.
- Hawkes: 6 fitted log-intensities, plus buy-vs-sell intensity imbalances for market, limit and cancel orders.

**Metrics.** Accuracy and macro-F1 against a majority-class baseline. Macro-F1 is then split into two parts:
- **Move AUC:** does 1 − P(flat) separate moves from non-moves?
- **Direction AUC:** among samples that moved, does P(up) − P(down) separate up from down?

Every number is the **mean ± sd across the 5 walk-forward test folds**.

### Synthetic book

Class balance (share of test samples): "flat" dominates at short horizons.

| horizon *k* | down | flat | up |
|---|---|---|---|
| 5 | 0.171 ± 0.008 | 0.662 ± 0.011 | 0.167 ± 0.007 |
| 10 | 0.225 ± 0.011 | 0.556 ± 0.009 | 0.219 ± 0.007 |
| 20 | 0.281 ± 0.013 | 0.443 ± 0.011 | 0.276 ± 0.015 |

*k* = 10 events (140k events, 45,856 samples):

| features | model | accuracy | macro-F1 | move AUC | direction AUC |
|---|---|---|---|---|---|
| — | majority class | 0.556 ± 0.009 | 0.238 ± 0.003 | 0.500 ± 0.000 | 0.500 ± 0.000 |
| QI only | logistic | 0.273 ± 0.006 | 0.268 ± 0.004 | 0.507 ± 0.014 | **0.589 ± 0.013** |
| QI only | GBM | 0.349 ± 0.014 | 0.344 ± 0.012 | 0.541 ± 0.013 | 0.574 ± 0.011 |
| QI + Hawkes | logistic | 0.491 ± 0.009 | 0.426 ± 0.005 | 0.648 ± 0.010 | 0.582 ± 0.014 |
| Book | logistic | 0.628 ± 0.009 | 0.478 ± 0.002 | 0.725 ± 0.007 | 0.572 ± 0.012 |
| Book | GBM | 0.569 ± 0.015 | 0.471 ± 0.003 | 0.734 ± 0.006 | 0.574 ± 0.011 |
| Book + Hawkes | logistic | 0.617 ± 0.014 | **0.480 ± 0.005** | **0.742 ± 0.007** | 0.573 ± 0.012 |
| Book + Hawkes | GBM | 0.581 ± 0.013 | **0.480 ± 0.004** | **0.742 ± 0.008** | 0.581 ± 0.012 |

Horizon sweep, macro-F1: majority 0.265 / 0.238 / 0.205, Book + Hawkes GBM 0.494 / 0.480 / 0.443 at *k* = 5 / 10 / 20.
Full tables: `results/synthetic/predict_table.md`.

![synthetic confusion matrices](docs/figures/synthetic_confusion.png)
![synthetic grouped permutation importance](docs/figures/synthetic_importance.png)

**What the model learns beyond queue imbalance (synthetic).**
- **Almost everything beyond QI is about *whether* the mid moves, not *which way*.** Move AUC climbs from 0.51 to
  0.74. Direction AUC does not: QI alone in a logistic regression (0.589) is as good as any richer model.
- **Spread carries most of the move signal.** A spread wider than one tick is about to be closed by a limit order
  inside it, which moves the mid. Shuffling spread costs 0.18 move AUC.
- **Fitted Hawkes intensities add a little, mostly to move detection.** Adding them to the book features raises
  move AUC by +0.017 (logistic) and +0.008 (GBM), positive in all 5 folds. For direction the gain is +0.008 for GBM
  (positive in all 5 folds, but small) and +0.001 for logistic regression (noise). So there is a weak nonlinear
  direction signal in the intensities.
- This is a property of the simulator. Its book reacts to order flow, but the flow does not react to the book.

## Real data: LOBSTER (bring your own licence)

The pipeline runs on [LOBSTER](https://lobsterdata.com) message + orderbook files. **No LOBSTER data, and nothing
derived from it, is in this repository.** LOBSTER's Terms (§5.1) prohibit publicly disseminating the data
*or* "results, tables, figures, statistics, screenshots, or findings derived from the Data" without a licence
that covers it. The trial/sample notice adds that downloading is not permission to publish. So every real-data
script writes to git-ignored locations: `private/` for results and figures, and `viz/data/` for viz JSON.
Publish real-data results only if your LOBSTER licence covers it.

`model/lobster.py` follows the LOBSTER sample ReadMe: time in seconds after midnight, price in dollars × 10000,
direction +1 = buy / −1 = sell limit order, and an execution of a sell (buy) limit order is a buyer- (seller-)
initiated trade. Event mapping:

| LOBSTER message | model event |
|---|---|
| type 1, submission | `LO_bid` / `LO_ask` by direction |
| type 4, visible execution | `MO_buy` (direction −1) / `MO_sell` (direction +1) |
| types 2, 3, partial / full deletion | `CX_bid` / `CX_ask` |
| type 5, hidden execution; type 7, halt | dropped (hidden fills don't change the visible book) |

A walking market order appears as several executions with the same timestamp and side. These are merged
into one `MO` event, with the book state taken after the last execution. Remaining exact ties are spread
evenly in time while keeping file order. Book features come from the orderbook file; LOBSTER "levels" are
*occupied* price levels, not consecutive ticks.

Put your files under `data/lobster/<anything containing TICKER>/` (git-ignored), then:

```bash
M=data/lobster/LOBSTER_SampleFile_AAPL_2012-06-21_10/AAPL_2012-06-21_34200000_57600000_message_10.csv
python -I model/lobster.py "$M" --start 10:00 --end 11:00                 # Hawkes fit: constant vs 5-min baseline, QQ
python -I model/predict.py --lobster "$M" --start 10:00 --end 12:00 --stride 2   # walk-forward predictor
python -I model/leakage_check.py --lobster "$M"                            # leakage stress tests
python -I model/compare.py --tickers AAPL MSFT                             # cross-ticker table + spread figure
python -I model/export_viz.py --lobster-dir data/lobster --tickers AAPL MSFT   # viz/data/*.json + manifest
```

All outputs land in `private/` or `viz/data/`. `python -I` keeps the interpreter from importing anything from
the data folders.

## Visualization

Live: <https://coderyash05.github.io/hawkes-lob-terrain/>, deployed by `.github/workflows/pages.yml` on every push
that touches the page or the demo data. Only `index.html`, `main.js`, `style.css` and `demo/` are published.

`viz/` is a static Three.js page (no build step; Three.js 0.170 from a CDN import map). By default it replays the
**synthetic** book from `viz/demo/synthetic.json`, which is committed (0.4 MB). If you've exported real tickers
locally (above), `viz/data/manifest.json` exists and a dataset toggle appears. Real datasets carry a
"REAL DATA · your local LOBSTER files (do not redistribute)" badge.

- **Terrain.** x = price (right is higher), z = time (newest at the front), height = depth at up to 10
  occupied levels per side (√ scale). Bids are teal and asks coral; the white line is the mid.
- **Prediction arrow.** It floats above the current mid: ↑ up, ↓ down, ○ flat, sized by the predicted
  probability. These are the **out-of-sample walk-forward test-fold predictions** from `model/predict.py` (GBM,
  book + Hawkes features, *k* = 10 events). After a short delay it flashes ✓ right / ✗ wrong. Frames in the first
  training window have no prediction and are labelled as such.
- **Side panel.** Clock, mid, spread; predicted probabilities and outcome; a rolling hit rate over the last 100
  predictions **next to the always-"flat" baseline on the same frames**; and live Hawkes intensities λ(t−), using
  parameters fitted on each fold's training window only.
- **Controls.** Play/pause (space), speed (1–16 frames/s), scrub bar, ←/→ to step, orbit/zoom with the mouse,
  dataset toggle (when local real data exists), reset view.

```bash
python -m http.server 8765 -d viz                      # open http://localhost:8765
# regenerate the synthetic demo (needs results/synthetic/predictions_k10.npz from model.predict)
python -m model.export_viz
# re-record the README GIF (synthetic only; headless Chrome via puppeteer-core)
cd viz/tools && npm install && cd ../..
node viz/tools/record.mjs --url http://127.0.0.1:8765/ --out /tmp/frames
python viz/tools/make_gif.py /tmp/frames docs/viz.gif --width 720 --fps 5 --step 2 --colors 48
node viz/tools/smoke.mjs --url http://127.0.0.1:8765/  # interactive smoke test
```

`record.mjs --stocks AAPL,MSFT` records your local real datasets instead. Keep that GIF in `private/`, not in
the README.

## Usage

```bash
pip install -e ".[dev]"
python -m pytest                                       # 24 tests, ~10 s
python -m sim.run --T 20000 --out data/sim.npz         # ~70k events, ~2 s
python -m model.hawkes_fit --T 8000 --seed 2024        # recovery table + figures
python -m model.predict --T 40000 --seed 1             # synthetic walk-forward, ~6 min
# real data: see "Real data: LOBSTER (bring your own licence)" above
```
