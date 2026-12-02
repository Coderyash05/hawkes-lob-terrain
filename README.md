# Hawkes LOB Terrain

A limit order book driven by a 6-dimensional Hawkes process, a maximum-likelihood estimator that
recovers the generating parameters, a leakage-controlled mid-price direction predictor, and a Three.js
"terrain" that replays the book with the model's out-of-sample predictions. The same pipeline runs on
LOBSTER order-book files you are licensed for; real-data results stay on your machine (see
[Real data](#real-data-lobster-bring-your-own-licence)).

> **Data.** Everything published in this repository (numbers, figures, the GIF, the viz demo) comes from
> the **synthetic** simulator in `sim/`. None of it is observed market data.

![Hawkes LOB Terrain viz on synthetic data: order-book terrain with out-of-sample predictions](docs/viz.gif)

*The viz on synthetic data, replayed at about 34× simulated time. Bids are teal, asks coral, and the white line
is the mid. The arrow is the model's out-of-sample prediction for the next 10 events; it flashes ✓/✗ once the
outcome is known. The occasional long sideways jump of the mid line is a simulator artefact, explained under
[Known limitation](#known-limitation-reservoir-jumps-in-the-synthetic-book). See [Visualization](#visualization).*

## Status

| Stage | Status |
|---|---|
| `sim/` Hawkes simulator (Ogata thinning) + L2 order book | done (see known limitation) |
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
proportion to its volume, which makes depth mean-revert. Beyond the 40-tick window a liquidity reservoir is
assumed, so the spread is capped at 40 ticks. Snapshots of 40 levels per side are recorded every *N* events.

### Known limitation: reservoir jumps in the synthetic book

The reservoir and the limit-order placement rule interact badly. When one side empties, its touch snaps to 40 ticks
from the opposite touch. The next limit order on that side is placed relative to the *opposite* touch, so it can
land right next to it, and the mid jumps by up to about 20 ticks. This can repeat several times in a row.
Measured on the 140k-event simulation used below:

- 1.8% of events move the mid by more than 5 ticks (max 19.5).
- Those jumps account for **66% of all absolute mid movement**.
- The spread sits at the 40-tick cap 1.3% of the time.

The synthetic predictor results below are therefore partly about predicting these artefact jumps, which is one
reason the spread feature dominates move detection. A fix (placing limit orders relative to the own-side touch,
or refilling several reservoir levels) would change every synthetic number here; it is the next planned change.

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
| 5 | 0.196 ± 0.012 | 0.611 ± 0.016 | 0.194 ± 0.009 |
| 10 | 0.252 ± 0.014 | 0.501 ± 0.016 | 0.247 ± 0.009 |
| 20 | 0.307 ± 0.019 | 0.387 ± 0.019 | 0.306 ± 0.012 |

*k* = 10 events (140k events, 45,856 samples):

| features | model | accuracy | macro-F1 | move AUC | direction AUC |
|---|---|---|---|---|---|
| — | majority class | 0.501 ± 0.016 | 0.223 ± 0.005 | 0.500 ± 0.000 | 0.500 ± 0.000 |
| QI only | logistic | 0.303 ± 0.010 | 0.291 ± 0.007 | 0.513 ± 0.009 | **0.603 ± 0.007** |
| QI only | GBM | 0.378 ± 0.012 | 0.373 ± 0.009 | 0.564 ± 0.007 | 0.585 ± 0.010 |
| QI + Hawkes | logistic | 0.502 ± 0.008 | 0.444 ± 0.002 | 0.671 ± 0.008 | 0.597 ± 0.006 |
| Book | logistic | 0.608 ± 0.015 | 0.496 ± 0.006 | 0.750 ± 0.011 | 0.587 ± 0.006 |
| Book + Hawkes | logistic | 0.586 ± 0.011 | **0.498 ± 0.005** | **0.766 ± 0.009** | 0.587 ± 0.005 |
| Book + Hawkes | GBM | 0.565 ± 0.025 | 0.488 ± 0.012 | 0.765 ± 0.009 | 0.578 ± 0.014 |

![synthetic confusion matrices](docs/figures/synthetic_confusion.png)
![synthetic grouped permutation importance](docs/figures/synthetic_importance.png)

**What the model learns beyond queue imbalance (synthetic).**
- **Everything beyond QI is about *whether* the mid moves, not *which way*.** Move AUC climbs from 0.51 to 0.77.
  Direction AUC does not improve: QI alone in a logistic regression (0.603) is as good as any richer model.
- **Spread carries most of the move signal.** A wide spread is about to be closed by a limit order inside it,
  which moves the mid. Part of this is the reservoir artefact above.
- **Fitted Hawkes intensities add a little move detection and no direction signal.** Adding them to the book
  features changes direction AUC by −0.001 (logistic, per-fold differences within ±0.002).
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
