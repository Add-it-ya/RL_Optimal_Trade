# Pre-registration: the trained policies on real market data

This file fixes, before the test period is scored, what will be run on real market data,
how it will be measured and how each result will be read. It is committed together with
the code that runs and evaluates the experiments, and the test-period runs are made from
that commit with a clean working tree (every result's `meta.json` records the commit and
`git_dirty: false`). Anything decided after the test period has been looked at is reported
as exploratory, never as a result of this study.

The validation period (2022-01-01 to 2023-12-31) was used freely: to build and debug the
pipeline, choose the volatility forecast, fit `SignalRule` and rehearse every run below.
What was seen there is summarised in section 8, so the reader can judge how much the
reading rules could have been tuned to it.

## 1. The question

Every policy in this repository was trained and evaluated on a simulator: an arithmetic
Brownian price (or a randomised family of markets), a synthetic order-flow signal, and a
linear impact model. This study asks whether the trained policies still behave sensibly,
and stay close to the Almgren-Chriss schedule, when the price path is a real one: fat
tails, volatility clustering, intraday patterns, whatever autocorrelation there is, and the
real order flow in place of the synthetic signal.

No policy is retrained and no existing number changes. The committed weights are scored,
together with the baselines, on windows of real data replayed through the unchanged
environment.

## 2. What is real and what is modelled

The simulator draws the whole exogenous market before the first action and adds the
trader's own impact on top of it. The replay keeps that structure and takes the exogenous
part from data:

| Ingredient | In the replay |
|---|---|
| Mid-price path at the 20 decision times | **Real**: the last trade price before each decision time |
| Order-flow imbalance seen by the policy | **Real**: taker-flow imbalance of the previous 20 minutes |
| Volatility level and intraday pattern | **Real**, through forecasts that use only past data |
| Bid-ask spread, depth ladder | The simulator's training values (no noise) |
| The trader's own temporary and permanent impact | The simulator's linear model, unchanged |
| Policy, baselines, objective `J`, reward | Unchanged |

Nobody can observe how the market would have reacted to orders that were never sent, so
the cost of the trader's own impact has to be modelled; it is the same model the policies
were trained on. Its parameters correspond to an order of roughly a tenth of the market's
volume over a window (section 4.5), and R4 brackets it at half and twice its size.

**This test can show** whether the policies behave sensibly on real price dynamics; the
realised risk of each schedule against the model's prediction; whether the order-flow
signal the simulator assumes exists at a 20-minute horizon, and what policies trained on a
synthetic signal do with the real one; and the realised value of state-dependence through
the timing cost (section 7.3), which depends on no impact parameter.

**It cannot show** that the impact model is right (that needs real fills of real parent
orders; it is bracketed, not tested), anything about limit orders, queue position or
latency, or live trading performance.

## 3. Data

- **Source.** Binance USD-M perpetual futures, 1-minute bars, from the public archive at
  `data.binance.vision` (no account), monthly files with their SHA-256 checksums. Ten
  symbols: BTCUSDT, ETHUSDT, SOLUSDT, BNBUSDT, XRPUSDT, DOGEUSDT, ADAUSDT, AVAXUSDT,
  LINKUSDT, LTCUSDT; October 2021 to September 2026 (600 files, 960 MB). `rlx fetch-data`
  downloads them and verifies every checksum; `rlx build-data` bins them. Input hash
  (`raw_sha256` in the manifest) `e4619d5579a16298...`; binned table (`bins_sha256`)
  `5a3454c2edd2423b...`.
- **Bins.** One 20-minute grid per symbol, aligned to midnight UTC (72 bins a day). The
  price a decision at time `t` sees is the close of the 1-minute bar ending at `t`.
- **Windows.** Every day at 00:00, 08:00 and 16:00 UTC a window of 20 decision steps of 20
  minutes starts (22 decision prices, the environment's path length). Each window is
  scored as a sell and as its **mirror image**: the path reflected about its starting
  price, which turns a sell on it into a buy on the original path, so the sample's drift
  cancels.
- **Splits** (by the UTC date of a window's start): warm-up October to December 2021
  (forecast history only); **validation** 2022-01-01 to 2023-12-31; **test** 2024-01-01 to
  2026-09-30. Within each split the windows are put in a fixed random order (numpy
  `default_rng(0)`); window `w` answers to seed 1,000,000 + `w` (validation) or
  2,000,000 + `w` (test), the repository's seed blocks.
- **Filters**, fixed before any result: a window is dropped if any of its 22 decision prices
  is missing, if any bin it uses has more than 2 missing minutes, if any of those bins
  traded nothing, or if a forecast it needs is undefined. Large moves are never dropped or
  winsorised. Counts: validation 21,838 of 21,900 windows kept, test 30,110 of 30,120. The
  archive's monthly files of SOLUSDT, XRPUSDT and LTCUSDT lack the same five days in 2022
  (26-28 February and 1-2 April); those days' windows are among the 62 dropped.

## 4. Mapping a real window onto the simulator

### 4.1 Volatility forecast

`sigma_hat(t_0)` forecasts the standard deviation of one 20-minute log return from bins
that ended at or before the window's start. Four candidates were compared on the
validation period by the QLIKE loss of next-bin forecasts, `mean(r^2 / s^2 + ln s^2)`:

| forecast | QLIKE | vs flat 7-day | 95% interval (days resampled) |
|---|---|---|---|
| flat, last 7 days | -9.8093 | 0 | — |
| **EWMA of squared returns, half-life 1 day** | **-9.9039** | **-0.0946** | [-0.1283, -0.0690] |
| EWMA, half-life 2 days | -9.8755 | -0.0663 | [-0.0896, -0.0491] |
| EWMA, half-life 4 days | -9.8358 | -0.0266 | [-0.0478, -0.0107] |

The rule written in advance was to take the best by QLIKE unless the candidates were
within noise of each other, and the flat window otherwise. The one-day EWMA is better than
the flat window beyond noise, so it is the forecast of this study (`--sigma ewma_1d`, the
default). Every candidate is calibrated: per symbol, mean realised over mean forecast
variance is 0.994-1.005.

### 4.2 Price path

With `rel_k = C(t_k) / C(t_0) - 1`:

- **Normalised** (primary): `mid_k = 100 (1 + c rel_k)` with `c = 0.004 / sigma_hat`, so the
  forecast per-step volatility is the training value; the window's `volatility` is 0.004.
- **Raw**: `mid_k = 100 (1 + rel_k)`; the window's `volatility` is `sigma_hat` (or, with the
  seasonal pattern, the root mean square of the per-step forecasts over the 19 holding
  steps), and both impact coefficients are multiplied by `sigma_hat / 0.004`.

The price level is rescaled to 100 so the simulator's tick, spread and impact keep their
meaning in basis points.

### 4.3 Seasonal volatility (R2 only)

`m_b = mean(r^2 | bin of day b) / mean(r^2)` over the 28 days strictly before the window's
day, clipped to [0.25, 4]; the per-step forecast is `sigma_hat * sqrt(m_b)`. Policies
trained at a constant volatility input (every policy except E3's) are only ever run with a
flat volatility.

### 4.4 Imbalance feature

`q_k = (2B - V) / V`, the taker-flow imbalance of the 20 minutes before `t_k` (`B` taker-buy
volume, `V` volume), standardised with the mean and standard deviation of `q` over the 28
days before `t_0` and clipped to [-1, 1], like the simulator's latent factor. Variants: the
real feature; the feature of another window of the same symbol and split (**shuffled**,
fixed seed: the link to the window's own path is broken, the distribution kept); zero.

### 4.5 Book, impact and order size

The `deep` book (`abm_ac_optimal`: depth 1,500 shares at the touch, spread 0.01) for every
policy trained there, the `default` book (depth 500, spread 0.02) for E3's; temporary
impact 1.5e-4 and permanent impact 2e-5 per share; every noise source of the simulator
off. Half the spread is paid on every share by every strategy, so it cancels in every
paired comparison. By Almgren, Thum, Hauptmann and Li (2005) the simulator's impact
corresponds to a participation of about 13% (temporary term) and 9.5-11% (permanent term)
of the market's volume over the window: in money, a median order of about $277M in
BTCUSDT, $148M in ETHUSDT and $6-21M in the other eight symbols. This is interpretation
only and enters no score.

## 5. Experiments

All runs score both directions of every window of the **test** split, once. The baselines
are TWAP, Almgren-Chriss (`AlmgrenChriss`), `DumpAtStart`, `WaitThenDump` and
`SignalRule` (its coefficient fitted on the first 2,000 validation windows, in mirror
pairs); R2 adds `AlmgrenChrissTV`, the optimum of the model objective when the volatility
forecast varies inside the window. Policies are the committed runs, 10 training seeds each.

| run | market | policies | command |
|---|---|---|---|
| **R1** | deep, normalised, flat, real flow | `e1` (PPO 2M, DoubleDQN), `e1b_5m` (PPO 5M), `e1t_C` (tuned VecPPO, the headline) | `rlx replay --experiment e1 e1b_5m e1t_C --split test --out results/real/r1` |
| R1-raw | deep, raw, flat, real flow | as R1 | `... --mode raw --out results/real/r1_raw` |
| R2 | default book, raw, seasonal, real flow | `e3` (PPO, domain-randomised) | `rlx replay --experiment e3 --split test --mode raw --seasonal --liquidity default --out results/real/r2` |
| R3a | — | — | `rlx data-report --split test --out results/real/diagnostics_test` |
| R3b | deep, normalised, flat; real and shuffled flow | `e2_ic050`, `e2_ic100` (PPO), `e2t_ic050`, `e2t_ic100` (VecPPO) | `rlx replay --experiment e2_ic050 e2_ic100 e2t_ic050 e2t_ic100 --baselines TWAP AlmgrenChriss SignalRule --split test [--imbalance shuffled] --out results/real/r3b[_shuffled]` |
| R4 | as R1, impact x0.5 and x2 | `e1t_C` | `rlx replay --experiment e1t_C --split test --impact-mult 0.5|2 --out results/real/r4_x0.5|r4_x2` |

Every run is followed by `rlx replay-report` (R1 with `--p3b-reference` set to the value in
section 6, R3b with `--paired-with results/real/r3b_shuffled`). All of it, in this order and
with the batched engine (section 7.5), is `SPLIT=test bash scripts/lab/run_replay.sh`, which
also re-fetches and verifies the data, re-checks the engine against the reference, writes the
R3a diagnostics and packs the results.

## 6. Reading rules

Tuned VecPPO (`e1t_C`) is the headline; the other R1 families are reported the same way.
`gap` is the mean paired difference in the objective `J` (implementation shortfall plus the
Almgren-Chriss variance penalty, bps) to Almgren-Chriss on the same episodes.

| id | statistic | rule |
|---|---|---|
| P1 | mean paired gap to AlmgrenChriss in `J`, test split, both sides; 95% two-way CI (days × seeds) | **transfers** if the whole CI lies inside ±0.5 bps; **does not transfer** if the CI lies wholly outside; otherwise inconclusive. Simulator value for reference: +0.09 |
| P1b | shift = (gap on real paths) − (gap on the simulator's test block, from `results/e1t_C`) | reported with its CI; flagged if the absolute shift exceeds 0.25 bps |
| P2 | degenerate seeds (mean effective steps < 5) and median-seed L1 of the mean schedule to AlmgrenChriss | pass if none and L1 < 0.10 |
| P3 | realised sd of IS: (a) AlmgrenChriss / TWAP; (b) TWAP's sd relative to the model's 99.4 bps | (a) "risk reduction holds" if the ratio is in [0.66, 0.80] (simulator 0.73). (b) A noisy volatility forecast inflates this ratio above 1, so its validation value is written into the pre-registration (expected 1.0–1.2): **1.072**; "risk scale stable" if the test value is within ±10% of it (0.965–1.179) |
| P4 | empirical mean–variance objective `mean(IS) + λ·var(IS)` of AlmgrenChriss minus TWAP's, day-bootstrap CI | reported; expected negative (AlmgrenChriss better) |
| P5 | exogenous timing cost (section 7.3) of each policy minus AlmgrenChriss's | expected: CI covers 0 for policies trained on Brownian paths. A significantly negative value (the policy times real prices profitably) triggers the placebo check F3 before it is believed |
| P6 | R2: gap of E3's PPO to AlmgrenChrissTV and to TWAP overall and split by `sigma_hat / 0.004`: inside the training band [0.75, 1.25], below it, above it | report all three bands with CIs. Expectation written in advance (from E3): close to the benchmark inside the band, worse above it. No pass/fail |
| P7 | R3: the pooled information coefficient of the imbalance feature for the next step's move (R3a), and each E2 policy's value of the real signal, `J(shuffled) − J(real)` paired by window (R3b) | if the pooled absolute IC is below 0.025 the real signal is weaker than the weakest E2 setting; the expectation is then that these policies do no better than AlmgrenChriss and that the value of the real signal is not distinguishable from zero. Report what happens either way, and the fitted SignalRule β |

R4 has no pass/fail either: it reports the headline policy's gap to AlmgrenChriss at each
impact multiplier, AlmgrenChriss being told the true multiplier and the policy having been
trained at 1×.

The P1b reference for the other R1 families is their own committed simulator result
(`results/e1` for PPO 2M and DoubleDQN, `results/e1b_5m_10seed` for PPO 5M).

## 7. Statistics

### 7.1 Units and clusters

An observation is one episode (window × direction) of one strategy. A strategy's paired gap
is its per-episode metric minus Almgren-Chriss's on the same episode. The cluster is the
UTC calendar date of a window's start: all symbols, all three windows and both directions
of a date are resampled together. For an agent with several training seeds the point
estimate is the mean over seeds of the mean over episodes.

### 7.2 Intervals and tests

- **Two-way bootstrap** for agents (the headline interval): dates and training seeds drawn
  with replacement, independently; 5,000 draws; percentile interval.
- **Day bootstrap** for baselines and for statistics without seeds (the IC, sd ratios).
- The across-seed interval the simulator results use is printed next to them (`ci_low`,
  `ci_high`) so the tables can be read against `RESULTS.md`.
- Equivalence (P1): the 95% interval inside ±0.5 bps, stricter than a two one-sided test at
  5% each and simpler to explain. Its p-value is twice the larger bootstrap tail mass beyond
  ±0.5 bps, which is below 0.05 exactly when the interval lies inside the margin.
- Holm adjustment over the headline policy's three tested statements: P1 (equivalence),
  P4 and P5. A verdict that rests on rejecting a null is said to hold after adjustment only
  if its Holm-adjusted p-value is below 0.05.
- Coverage of the intervals was checked by simulation before any real result (1,000
  repetitions of synthetic clustered data with a known mean): day bootstrap 93.6%; two-way
  bootstrap 94.4% when day-to-day variation dominates and 91.1% when the spread between
  ten training seeds dominates. The last is a property of having ten seeds (it applies
  equally to the across-seed interval of the simulator results) and is stated next to the
  results.

### 7.3 Cost decomposition

For a sell with trades `n_t` on the exogenous path `mid_t` (no own impact), order size `X`
and arrival price `mid_0`, every episode's implementation shortfall splits exactly into

    IS = timing_exo + perm_cost + impact_cost + fee
    timing_exo = 1e4 · Σ_t n_t (mid_0 − mid_t) / (mid_0 X)
    perm_cost  = 1e4 · γ · Σ_t n_t (Σ_{s<t} n_s) / (mid_0 X)

with `impact_cost` the spread, book-walk and temporary-impact cost. `timing_exo` is what the
real path did to the schedule actually traded and depends on no impact parameter; it leads
any discussion of whether reacting to the state pays.

### 7.4 Falsification checks (run before any real number was read)

- F1: the simulator's own paths, stored and replayed, reproduce the native environment in
  every reward and observation to 1e-12 (three markets, four strategies, both action spaces).
- F2: rewriting the data from any decision time on leaves every earlier forecast, price,
  imbalance and observation of a window unchanged.
- F3 (validation): (a) with the 19 holding-step bins of each window in a random order, each
  bin's move together with its own flow, and (b) separately with the imbalance shuffled
  across windows, every policy's timing cost relative to Almgren-Chriss has a CI covering 0.
  Result, including a first design of (a) that failed for a reason of its own, in section 8.
- F4: for a fixed schedule, a mirror pair's timing costs cancel to 1e-9.
- F5: synthetic Brownian minute bars through the whole pipeline give TWAP `J` 32.83 and
  Almgren-Chriss `J` 28.86 (simulator 32.83, 28.87) and TWAP's IS sd 0.994 of the model's.

### 7.5 Engines

The reference implementation scores one episode at a time on the numpy environment
(`rl_execution/replay/runner.py`). The test runs use the batched engine
(`rl_execution/replay/batched.py`): the same windows, in the same order and mirror pairs,
through the batched environment of the GPU path (`rl_execution/vec/torch_env.py`, float64),
with the baselines restated as batched rules that send the environment the same float32
actions, and the trained policies evaluated on the whole batch. It was checked against the
reference before this file was frozen, on the full validation split of R1 (1,965,420
episodes, 45 strategies): per episode, the rule-based strategies agree to 6e-12 bps, the PPO
and VecPPO policies to 3.3e-5 bps (float32 inference in one batch instead of one row at a
time), and DoubleDQN differs in 8 of its 436,760 episodes, where a near-tie between two
Q-values resolves the other way (up to 1 bps in those episodes, 5e-6 bps on the family mean).
`SignalRule`'s fitted coefficient and fit scores agree to 12 decimals. The engine is about 40
times faster on one CPU core than the reference on six processes, which is what makes the
whole study a matter of minutes. `scripts/reproduce_real.py --quick --engine numpy` re-scores
the first 4,000 test windows on the reference engine.

## 8. What was looked at on the validation period

Everything below is from the validation split (2022-2023, 21,838 windows, 43,676 episodes
per strategy). It was used to build, debug and rehearse; none of it is a result, and the
rules of section 6 were not changed after seeing it, except where stated.

**The data against the simulator.** Holding-step moves in units of the forecast volatility:
excess kurtosis 39.0 (simulator 0.04); lag-1 autocorrelation of moves -0.007 (simulator
-0.010) and of their size 0.22 (simulator 0.00: volatility clusters inside a window);
variance ratio over a window 0.98 (0.99); realised over forecast variance 1.13 (0.99). The
realised per-step volatility of the normalised windows is 1.06 times the forecast, 1.14 for
windows starting at 16:00 UTC.

**The signal (R3a).** The imbalance feature's IC for the next step's move is -0.0094 (95%
interval -0.0147 to -0.0038; 2022 -0.007, 2023 -0.011), its persistence from one decision to
the next 0.016, against the simulator's +0.075 and 0.85. A bin's flow does go with its own
move (correlation +0.52: order flow moves the price as it trades), but that is visible only
after the fact. So on validation the pooled absolute IC is below 0.025, the case P7 describes.

**The rehearsal (gap to Almgren-Chriss in `J`, bps, two-way 95% intervals).**

| run | strategy | gap | interval | note |
|---|---|---|---|---|
| R1 | VecPPO tuned | +0.061 | 0.025 to 0.099 | P1 transfers, P1b shift -0.024, P2 pass (L1 0.036), P5 timing -0.004 (covers 0) |
| R1 | PPO 5M | +0.224 | 0.101 to 0.357 | transfers; L1 0.061 |
| R1 | PPO 2M | +0.476 | 0.246 to 0.752 | inconclusive; L1 0.122 (P2 fails, as on the simulator) |
| R1 | DoubleDQN | +1.579 | 1.366 to 1.763 | does not transfer; L1 0.207 |
| R1 | TWAP | +3.971 | | sd ratio AC/TWAP 0.734 (P3a holds); TWAP sd / model 1.072 (P3b's reference); P4 -4.79 (-5.51 to -4.10) |
| R1-raw | VecPPO tuned | +1.42 | 1.07 to 1.83 | +0.12 inside the training volatility band, +4.04 above it, +0.19 below |
| R2 | E3's PPO vs AlmgrenChrissTV | +1.59 / +3.32 / +12.69 | | below / inside / above the band; against TWAP +0.70 / -0.70 (covers 0) / -11.66 |
| R3b | the four E2 policies | +1.6 to +4.2 | | value of the real signal covers 0 for all four (e.g. VecPPO, IC 0.05: -0.05, -0.25 to 0.16) |
| R4 | VecPPO tuned at impact x0.5 / x2 | +0.70 / +0.93 | 0.61 to 0.80 / 0.78 to 1.06 | |

`SignalRule`'s fitted coefficient is 0 in every run on real flow, so it trades as
Almgren-Chriss. Two readings differ from the simulator and are recorded here before the test
period is scored: E3's domain-randomised PPO is 3.3 bps behind the volatility-aware benchmark
even inside its training band (on the simulator it was 0.4 bps better than Almgren-Chriss in
the matching regime), and the E2 policies, trained on a persistent signal, lose 1.6 to 4.2
bps reacting to a feature that carries none.

**Placebos.** F3b (imbalance shuffled across windows): every policy's timing cost covers 0.
F3a, as first built, shuffled the 19 moves of each window and left the flow series in place.
It failed: SignalRule, fitted on it, gained 1.5 bps of timing and the tuned VecPPO 0.11. The
cause was the placebo, not the replay. Moving a bin's price change away from the flow that
went with it turns that same-bin link into a forecast: in the shuffled windows the flow
correlates +0.075 with the rest of the window's move, against -0.0001 in the real ones. F3a
was rebuilt to shuffle whole bins (each move with its own flow), which breaks every link
across bins and keeps the one within a bin. Rebuilt, it passes: SignalRule's coefficient is
0 and every policy's timing cost covers 0 (tuned VecPPO -0.035, -0.078 to 0.002). This is the
one change made after looking at validation output, and it concerns a check, not a rule.

**Reproducibility.** A repeated run (R4 at x2) wrote byte-identical files. The batched engine
was checked against the reference on the whole of R1 (section 7.5).

The test split has not been scored. The only test-period numbers computed so far are the
window counts of section 3.

## 9. Commitments

- The test split is scored once, with the commands of section 5 (the batched engine of
  section 7.5), from this commit and a clean tree, on data whose manifest hashes are those of
  section 3.
- The forecast, filters, window definition, impact model, statistics and rules above are
  not changed after the test results are seen. A problem found afterwards is reported, and
  any re-analysis is labelled exploratory.
- Every rule is evaluated mechanically by `rlx replay-report` and reported as it comes out,
  including nulls and failures.
