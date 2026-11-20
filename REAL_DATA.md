# Results on real market data

Every policy in [RESULTS.md](RESULTS.md) was trained and scored on a simulator. This page
asks what happens when the price path is a real one: fat tails, volatility clustering,
intraday patterns, real order flow. No policy is retrained. The committed weights and the
baselines are replayed through the unchanged environment on 30,110 windows of 2024–2026
crypto futures data, and the results are read against rules written down before the test
period was scored ([the pre-registration](docs/prereg/real_data_replay.md), committed in
`16de08a`). The test period was scored once, from that commit, on a lab GPU, and its tables
are committed here as they came back (`eb7e1bd`).

**In short**

- **The execution policies carry over to real price paths.** The tuned VecPPO policy ends
  **+0.06 bps** from the Almgren-Chriss optimum (95% CI 0.03–0.10, calendar days and training
  seeds resampled), against +0.09 on the simulator. Every E1 policy keeps its simulator gap to
  within 0.1 bps. None gains or loses by *when* it trades on real paths: each one's timing
  cost relative to Almgren-Chriss covers zero.
- **The model's risk scale holds; its tails do not.** Almgren-Chriss cuts the spread of costs
  to 0.74 of TWAP's (simulator 0.73), and TWAP's realised spread is within 4% of what the
  model predicts. But one episode in a thousand costs Almgren-Chriss more than 456 bps,
  against 246 on the simulator. During the crash of 10 October 2025, some 20-minute moves
  exceeded 100 forecast standard deviations.
- **The order-flow signal the simulator assumes is not in the data.** Taker-flow imbalance
  predicts the next 20 minutes with an information coefficient (IC) of **−0.007** (simulator
  +0.075), and it does not persist (0.04 against 0.85). The E2 policies, trained to use such
  a signal, trade on noise. They end 1.7–4.3 bps behind Almgren-Chriss, and the real signal is
  worth nothing to them that can be told from zero.
- **Where they fail is volatility and impact, as on the simulator.** At the real price scale,
  policies trained at one volatility are 7–11 bps behind in the most volatile 29% of windows;
  the domain-randomised E3 policy trails the volatility-aware optimum by 2.9 bps even inside
  its training band. Halve or double the policy's own market impact and the tuned policy
  loses 0.7–0.9 bps. That impact is a model throughout: testing it would take real fills of
  real parent orders.

Results labelled *pre-registered* follow the rules of the pre-registration, evaluated
mechanically by `rlx replay-report`. Anything computed after the test results were seen is
labelled *exploratory*.

---

## What was done

The simulator draws the whole exogenous market (price path, order-flow feature, volatility)
before the first action and adds the trader's own impact on top. The replay keeps that
structure and takes the exogenous part from data:

```
Binance 1-minute bars ──► 20-minute bins ──► causal forecasts ──► episode store
 (price, volume,            (decision-time      (volatility,          (market settings and
  taker-buy volume)          prices, flow)       flow statistics)       paths per window)
                                                                             │
                           unchanged ExecutionEnv  ◄── ReplayMarketSimulator ┘
                           unchanged agents, baselines, objective, metrics
```

| Ingredient | In the replay |
|---|---|
| Mid-price path at the 20 decision times | **Real**: the last trade price before each decision time |
| Order-flow imbalance the policy sees | **Real**: taker-flow imbalance of the previous 20 minutes |
| Volatility level and intraday pattern | **Real**, through forecasts that use only past data |
| Bid-ask spread, depth ladder | The simulator's training values |
| The trader's own temporary and permanent impact | The simulator's linear model, unchanged |
| Policies, baselines, objective `J`, reward | Unchanged |

**Why impact has to be modelled.** Nobody can observe how the market would have reacted to
orders that were never sent. Without a charge for the trader's own impact, little would stop
a policy from trading the whole order at once, and the question of how to schedule it would
disappear. So the replay charges the impact model the policies were trained under. Its
parameters correspond to an order of roughly a tenth of the market's volume over a window
(by Almgren, Thum, Hauptmann and Li, 2005), and R4 brackets them at half and twice their
size.

**This test can show** whether the learned policies behave sensibly and stay close to the
Almgren-Chriss schedule on real price paths; the realised risk of each schedule against the
model's prediction; whether the order-flow signal the simulator assumes exists at a
20-minute horizon, and what policies trained on a synthetic signal do with the real one; and
the realised value of reacting to the state, through the timing cost below, which depends on
no impact parameter.

**It cannot show** that the impact model is right (that needs real fills of real parent
orders; it is bracketed, not tested), anything about limit orders, queue position or latency,
or live trading performance.

**How it is measured.**

- Each window is scored as a sell and as its **mirror image**: the path reflected about its
  starting price, on which a sell is a buy on the original path. The sample's drift cancels
  between the two.
- **Normalised** (the primary runs): each window's returns are scaled so that its forecast
  per-step volatility equals the training value. This isolates real price *dynamics* from
  the volatility *level*. The **raw** runs keep the real scale, with impact scaled to match.
- A strategy's **gap** is its objective `J` (implementation shortfall plus the Almgren-Chriss
  variance penalty, in bps) minus Almgren-Chriss's on the same episodes. Intervals resample
  calendar days (all symbols, windows and both directions of a day together) and, for
  trained policies, the ten training seeds. Their coverage was checked by simulation before
  any real result: 94% when days dominate the noise, 91% when the spread between ten seeds
  does.
- Every episode's shortfall splits exactly into **timing** (what the real path did to the
  schedule actually traded, independent of any impact parameter), permanent impact,
  temporary impact and the fee.
- On normalised paths, a fixed schedule's mean cost is set by the impact model: the mirror
  pairs cancel the path's drift. So Almgren-Chriss's and TWAP's mean `J` match the
  simulator's by construction (to 0.01 bps, a proportional fee charged on real notionals).
  Real paths change their *risk*, and they change a policy's cost only through what it
  reacts to.

## Data

- **Source.** Binance USD-M perpetual futures, 1-minute bars, from the public archive at
  `data.binance.vision` (no account), monthly files verified against their SHA-256
  checksums. BTC, ETH, SOL, BNB, XRP, DOGE, ADA, AVAX, LINK and LTC against USDT; October
  2021 to September 2026; 600 files, 960 MB. The files are public but not redistributed here:
  `rlx fetch-data` downloads them.
- **Windows.** 20 decision steps of 20 minutes, starting every day at 00:00, 08:00 and 16:00
  UTC. The price a decision sees is the close of the minute bar ending at it.
- **Splits** by the window's start date: warm-up October–December 2021 (forecast history
  only); **validation** 2022–2023, used to build and debug the pipeline, choose the
  volatility forecast, fit `SignalRule` and rehearse every run; **test** 1 January 2024 to
  30 September 2026, scored once.
- **Filters**, fixed in advance: a window is dropped if a decision price is missing, if a bin
  it uses misses more than 2 of its 20 minutes or traded nothing, or if a forecast is
  undefined. Large moves are never dropped or winsorised. **Test: 30,110 of 30,120 windows
  kept (60,220 episodes per strategy over 1,004 days)**; validation 21,838 of 21,900.
- **Quality.** Three symbols' monthly files lack the same five days of 2022 (all in
  validation), and all ten symbols share four bins in which the whole exchange traded nothing
  (BTC has four more); nothing else is missing (`rlx build-data` writes the full report).
- **Volatility forecast.** One-day EWMA of squared 20-minute returns, chosen on validation by
  the QLIKE loss against flat 7-day and 2- and 4-day EWMA forecasts. On the test period it is
  still the best of the four (QLIKE −0.187 against the flat forecast, 95% CI −0.399 to
  −0.079), and realised over forecast variance is 1.000 per bin.
- **How big the order is.** About a tenth of the window's traded value: a median of $347M in
  BTC and $244M in ETH, $70M in SOL and $4–24M in the other seven.

## R1: the E1 policies on real price paths

*Pre-registered.* The policies trained on the no-signal market (E1), on normalised real paths
with the simulator's deep book. Simulator rows are the E1 test block of
[RESULTS.md](RESULTS.md). The gap's interval resamples days and seeds on real paths, and seeds
on the simulator. The timing cost is the policy's minus Almgren-Chriss's.

| strategy | data | J | IS mean | IS sd | IS CVaR95 | eff. steps | L1 to AC | gap to AC [95% CI] | timing vs AC |
|---|---|---|---|---|---|---|---|---|---|
| Almgren-Chriss | simulator | 28.87 | 21.55 | 71.6 | 168.4 | 14.7 | 0 | reference | — |
| | **real** | 28.86 | 21.54 | 76.5 | 197.5 | 14.7 | 0 | reference | — |
| TWAP | simulator | 32.83 | 19.00 | 98.1 | 220.0 | 20.0 | 0.503 | +3.96 | — |
| | **real** | 32.83 | 19.00 | 103.2 | 256.4 | 20.0 | 0.503 | +3.97 | 0 |
| VecPPO tuned (headline) | simulator | 28.96 | 21.40 | 72.5 | 173.2 | 15.0 | 0.039 | +0.09 [0.05, 0.12] | — |
| | **real** | 28.92 | 21.41 | 78.1 | 202.5 | 14.9 | 0.036 | **+0.06 [0.03, 0.10]** | −0.00 [−0.03, 0.02] |
| PPO 5M (E1b) | simulator | 29.07 | 21.18 | 74.0 | 177.5 | 15.3 | 0.065 | +0.20 [0.07, 0.35] | — |
| | **real** | 29.08 | 21.22 | 79.7 | 207.9 | 15.2 | 0.061 | +0.22 [0.10, 0.35] | −0.01 [−0.08, 0.05] |
| PPO 2M (E1) | simulator | 29.34 | 20.72 | 77.4 | 183.7 | 16.2 | 0.125 | +0.47 [0.23, 0.79] | — |
| | **real** | 29.33 | 20.75 | 82.8 | 214.3 | 16.2 | 0.122 | +0.47 [0.25, 0.76] | −0.01 [−0.08, 0.05] |
| DoubleDQN 2M (E1) | simulator | 30.60 | 22.80 | 73.8 | 176.4 | 13.5 | 0.197 | +1.73 [1.52, 1.96] | — |
| | **real** | 30.50 | 22.65 | 79.9 | 208.6 | 13.6 | 0.205 | +1.64 [1.45, 1.82] | −0.01 [−0.10, 0.06] |

All in bps except effective steps (inverse Herfindahl of the schedule: 20 = TWAP, 1 = block
trade) and L1 (distance of the median seed's mean schedule from Almgren-Chriss's: 0 = same
shape, 2 = disjoint). No seed of any family is degenerate. `SignalRule`'s coefficient, fitted
on validation windows, is 0, so it trades exactly as Almgren-Chriss.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/real_gap_per_seed-dark.png">
  <img alt="Gap to Almgren-Chriss of each training seed on the simulator (hollow dots) and on real paths (filled dots), joined by a line per seed. DoubleDQN's seeds sit between 1.0 and 2.3 bps on both, PPO 2M's between 0.1 and 1.6, PPO 5M's between 0 and 0.7, and the tuned VecPPO's ten seeds between 0 and 0.2 bps on both, with means +0.09 on the simulator and +0.06 on real paths." src="docs/figures/real_gap_per_seed.png">
</picture>

**Verdict against the pre-registered rules.**

- **P1, transfer: the tuned VecPPO transfers.** Its interval lies inside ±0.5 bps
  (equivalence p 0.0004, 0.0012 after the Holm adjustment over the headline's three tested
  statements). PPO 5M transfers too (+0.22, 0.10–0.35). PPO 2M is *inconclusive*: +0.47,
  with an interval that crosses 0.5. DoubleDQN *does not transfer* (+1.64, 1.45–1.82). The
  same rule applied to the simulator's intervals gives the same four verdicts.
- **P1b, shift from the simulator: none flagged.** The real gap minus the simulator gap is
  −0.02 bps for VecPPO (−0.06 to 0.02), +0.02 for PPO 5M, +0.00 for PPO 2M and −0.09 for
  DoubleDQN, all well under the 0.25 bps flag.
- **P2, schedules: VecPPO and PPO 5M pass** (median-seed L1 0.036 and 0.061, under 0.10),
  **PPO 2M and DoubleDQN fail** (0.122 and 0.205), as on the simulator.
- **P3, realised risk: both hold.** Almgren-Chriss's sd of shortfall over TWAP's is 0.741
  (0.732–0.749), inside [0.66, 0.80] (simulator 0.73). TWAP's sd over the model's 99.4 bps is
  1.038 (0.995–1.084), within ±10% of the 1.072 frozen from validation.
- **P4: Almgren-Chriss beats TWAP on the realised mean-variance objective** by 4.19 bps
  (3.60–4.84; Holm-adjusted p 0.0012).
- **P5, timing: every family's timing cost covers 0** (VecPPO −0.004, −0.034 to 0.022). No
  policy times real prices profitably, so the placebo that a negative value would have
  triggered was not needed.

So the policies do on real paths what they did on the simulator. Their mean schedules are
the same (the tuned VecPPO's L1 to Almgren-Chriss is 0.036 here and 0.039 there), they
react to nothing in the real observations that costs or pays, and what separates them from
the optimum is the same small schedule error. Only the *risk* is larger: the spread of
shortfall is 5–8% wider than on the simulator for every strategy, and its tail (CVaR95)
17–18% heavier.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/real_schedule-dark.png">
  <img alt="Mean share of the order traded at each of 20 steps on real paths. Almgren-Chriss starts at 12% and decays to 2%; TWAP is flat at 5%; PPO 5M and the tuned VecPPO lie almost on top of Almgren-Chriss; PPO 2M starts at 10% and is flatter; DoubleDQN starts at 11%, trades more in steps 5 to 11 and less at the end." src="docs/figures/real_schedule.png">
</picture>

## R1-raw and R2: at the real volatility scale

*Pre-registered, read without pass/fail (P6).* The same windows at their real scale: the
forecast volatility now varies from window to window, impact scales with it, and
Almgren-Chriss is told each window's forecast. Windows are grouped by forecast volatility
over the training value.

**R1-raw**, the E1 policies (trained at a single volatility), gap to Almgren-Chriss in bps:

| strategy | all windows | below 0.75× (25% of episodes) | 0.75–1.25×, the training band (46%) | above 1.25× (29%) |
|---|---|---|---|---|
| TWAP | +11.01 [7.83, 15.63] | +1.03 | +3.92 | +30.97 [20.66, 46.05] |
| DoubleDQN 2M | +4.21 [2.71, 6.52] | +1.07 [0.83, 1.32] | +1.66 [1.46, 1.84] | +11.00 [5.69, 19.05] |
| PPO 2M | +3.36 [1.65, 5.87] | +0.21 [0.13, 0.32] | +0.48 [0.24, 0.76] | +10.68 [5.08, 18.95] |
| PPO 5M | +2.54 [1.20, 4.58] | +0.23 [0.16, 0.32] | +0.23 [0.10, 0.37] | +8.22 [3.68, 15.04] |
| VecPPO tuned | +2.14 [0.92, 4.03] | +0.20 [0.16, 0.24] | **+0.09 [0.05, 0.13]** | +7.09 [2.94, 13.31] |

Inside the training band the policies are as close to the optimum as on normalised paths.
Outside it they keep their training pace: the tuned VecPPO trades over 14.9 effective steps in
every band, while Almgren-Chriss spreads the order over 17.1 below the band and speeds up to
11.9 above it (from the per-episode table). Above the band that costs them 7–11 bps. On the
simulator, E3 found the same failure: its policy was 28.8 bps behind at twice the training
volatility ([RESULTS.md](RESULTS.md)).

**R2**, the PPO policy of E3 (trained on a randomised family of markets, including a range of
volatilities) on raw paths with the intraday volatility pattern and the default book, against
`AlmgrenChrissTV`, the optimum of the same objective when the volatility forecast varies
inside the window:

| gap to AlmgrenChrissTV, bps | below 0.75× | 0.75–1.25× (training band) | above 1.25× |
|---|---|---|---|
| TWAP | +0.91 | +3.79 | +22.60 |
| Almgren-Chriss (constant volatility) | +0.03 | +0.12 | +0.60 |
| **PPO, E3** | +1.90 [1.44, 2.42] | **+2.92 [2.32, 3.56]** | +11.25 [9.04, 13.92] |
| PPO, E3, gap to TWAP instead | +0.99 [0.52, 1.51] | −0.86 [−1.46, −0.22] | −11.35 [−13.77, −9.07] |

The expectation written in advance was "close to the benchmark inside the band, worse above
it". Worse above it holds. Close inside it does not: 2.9 bps behind, where on the simulator
the same policy was 0.4 bps *better* than Almgren-Chriss in the matching regime. It is
cheaper than Almgren-Chriss in mean shortfall (24.1 against 24.6 bps), but it carries more
risk (sd 100 against 86 bps), and the objective charges for it: +4.6 bps overall. Knowing the
intraday volatility pattern is worth 0.22 bps to the analytic schedule (`AlmgrenChrissTV`
against Almgren-Chriss, 0.18–0.27).

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/real_volatility_bands-dark.png">
  <img alt="Two panels, log scale. Left, R1-raw: in the training band the E1 policies are 0.09 to 1.7 bps behind Almgren-Chriss and TWAP 3.9; above 1.25 times the training volatility they are 7 to 11 bps behind and TWAP 31. Right, R2: against the volatility-aware optimum, E3's PPO is 1.9, 2.9 and 11.3 bps behind in the three bands, Almgren-Chriss with constant volatility 0.03 to 0.6, and TWAP 0.9 to 22.6." src="docs/figures/real_volatility_bands.png">
</picture>

## R3: the order-flow signal

*Pre-registered (P7).* E2 trained policies on a simulator whose order-book signal predicts
the next step's return with an IC of 0.025–0.20, and found the learned policy worth more than
a two-line rule only from IC 0.10. The real taker-flow imbalance, measured on the test
windows (R3a):

| | simulator (default market) | validation, 2022–2023 | test, 2024–2026 |
|---|---|---|---|
| IC: correlation with the next step's move | +0.075 | −0.0094 [−0.0147, −0.0038] | **−0.0072 [−0.0116, −0.0028]** |
| persistence from one decision to the next | 0.85 | 0.016 | 0.039 |
| correlation with its *own* bin's move | — | +0.52 | +0.49 |
| feature sd / share clipped at ±1 | 0.72 / 32% | 0.71 / 31% | 0.72 / 32% |

Order flow moves the price while it trades (+0.49 within the bin), but the 20 minutes of flow
before a decision say nothing useful about the 20 minutes after it. The IC is slightly
negative in every year (2024 −0.008, 2025 −0.002, 2026 −0.015) and every symbol but one, and
its size is under a third of the weakest E2 setting (0.025) and a tenth of the simulator's
default. That is the case P7 describes: the E2 policies
should do no better than Almgren-Chriss, and the value of the real signal should not be
distinguishable from zero. Both came true (R3b; gap to Almgren-Chriss in bps, negative =
cheaper):

| policy | trained at IC | gap on the simulator | gap on real flow [95% CI] | on shuffled flow | value of the real signal | timing vs AC |
|---|---|---|---|---|---|---|
| VecPPO tuned (E2) | 0.05 | −0.32 | +1.71 [1.45, 2.00] | +1.63 | −0.08 [−0.27, 0.10] | +0.11 [−0.06, 0.29] |
| PPO (E2) | 0.05 | −0.20 | +1.83 [1.45, 2.23] | +1.78 | −0.05 [−0.24, 0.14] | +0.11 [−0.03, 0.26] |
| DoubleDQN (E2) | 0.05 | +1.27 | +2.95 [2.15, 3.75] | +2.96 | +0.01 [−0.18, 0.20] | +0.08 [−0.09, 0.25] |
| VecPPO tuned (E2) | 0.10 | −3.38 | +3.60 [3.32, 3.89] | +3.47 | −0.13 [−0.41, 0.16] | +0.17 [−0.07, 0.42] |
| PPO (E2) | 0.10 | −2.95 | +4.34 [3.94, 4.76] | +4.22 | −0.13 [−0.44, 0.19] | +0.19 [−0.07, 0.45] |

The value of the real signal is the gap on shuffled flow (each window given another window's
feature: same distribution, no link to its own path) minus the gap on real flow, paired by
episode. It covers zero for all five. The policies lose 1.7–4.3 bps not by trading at the
wrong moments (their timing costs cover zero) but by reacting at all: uneven trades driven by
a feature with no information cost more impact than an even schedule. The ones trained on the
stronger signal lean on it harder and lose more. `SignalRule`, whose one coefficient was
fitted on validation windows, set that coefficient to 0 and lost nothing.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/real_signal-dark.png">
  <img alt="Saving over Almgren-Chriss against the information coefficient. On the simulator, PPO and the tuned VecPPO save about 0 bps at IC 0 to 0.05, 3 to 3.4 at 0.10 and 13.5 at 0.20. The IC measured in the real flow is -0.007, a thin band just left of zero. The same policies scored on real flow lose 1.7 to 2.9 bps (trained at 0.05) and 3.6 to 4.3 bps (trained at 0.10)." src="docs/figures/real_signal.png">
</picture>

## R4: a smaller or larger own impact

*Pre-registered, no pass/fail.* The tuned VecPPO, trained at 1×, scored with both impact
coefficients halved and doubled; Almgren-Chriss is told the true multiplier and re-optimises.

| own impact | ×0.5 | ×1 (R1) | ×2 |
|---|---|---|---|
| VecPPO tuned, gap to Almgren-Chriss | +0.70 [0.61, 0.80] | +0.06 [0.03, 0.10] | +0.93 [0.79, 1.06] |
| TWAP, gap to Almgren-Chriss | +5.82 | +3.97 | +2.44 |
| Almgren-Chriss's sd of shortfall over TWAP's | 0.63 | 0.74 | 0.84 |

A policy tuned for the wrong impact pays for its schedule, not for its reactions (its timing
cost covers zero at every multiplier). Misjudging impact by a factor of two costs it under
1 bps, about a quarter of what separates TWAP from the optimum at 1×.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/real_impact-dark.png">
  <img alt="The tuned VecPPO's gap to Almgren-Chriss at half, the trained and double impact: +0.70, +0.06 and +0.93 bps, with intervals of about plus or minus 0.1." src="docs/figures/real_impact.png">
</picture>

## Simulator against reality

Holding-step moves of the normalised windows, in units of the forecast volatility (a
perfectly forecast Gaussian path gives 0, 0, 0, 1, 1, 0):

| | simulator | validation, 2022–2023 | test, 2024–2026 | test without 10 Oct 2025 (exploratory) |
|---|---|---|---|---|
| excess kurtosis | 0.04 | 39.0 | **760.6** | 37.0 |
| lag-1 autocorrelation of moves | −0.010 | −0.007 | −0.037 | −0.020 |
| lag-1 autocorrelation of their size | −0.001 | 0.224 | 0.291 | 0.222 |
| variance ratio over a window | 0.991 | 0.982 | 0.861 | 0.951 |
| realised over forecast variance | 0.992 | 1.130 | 1.226 | 1.082 |
| share of moves beyond 4 sd | 0.0001 | 0.008 | 0.006 | 0.006 |

- **Fat tails, clustering, slight reversion.** Real moves have tails no Gaussian model
  produces, their size clusters inside a window (the simulator's E1 market has no volatility
  clustering), and over a window they partly reverse.
- **One evening dominates the test period's tails** (*exploratory*, found after the results
  were in). In the window starting at 16:00 UTC on 10 October 2025, the 20-minute move from
  21:00 fell by 114 forecast standard deviations in ADA, 113 in AVAX and 109 in XRP, and by
  47–87 in DOGE, LINK, LTC, BNB and SOL. The next bin rebounded by up to 65. The ten largest moves of the
  test period all come from that window and carry 93% of the fourth moment. Without that day
  the test period looks like validation (excess kurtosis 37.0 against 39.0), and the headline
  numbers barely move: the tuned VecPPO's gap is +0.061 instead of +0.062, the sd ratio
  0.743 instead of 0.741, TWAP's sd over the model's 1.034 instead of 1.038.
- **Intraday pattern.** Volatility is lowest in the window starting at 00:00 UTC (0.75 of the
  day's mean) and highest in the one starting at 16:00 (1.36), the US session; on validation
  0.89 and 1.06. The normalised runs give every window the training volatility, so they
  remove this pattern, and R2 puts it back.
- **Costs.** One episode in a hundred costs TWAP more than 303 bps on real paths (simulator
  244), one in a thousand more than 606 (simulator 330); for Almgren-Chriss 232 and 456
  (simulator 188 and 246). The worst real episode costs 1,030 bps under TWAP and 803 under
  Almgren-Chriss; the simulator's worst of 5,000, 358 and 273.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/real_is_tails-dark.png">
  <img alt="Share of episodes whose implementation shortfall exceeds a level, on a log scale, for TWAP and Almgren-Chriss. The simulator and real paths agree down to about one episode in fifty; beyond that the simulator's tail falls off steeply near 250 to 350 bps while the real paths' tail extends to 800 to 1,000 bps." src="docs/figures/real_is_tails.png">
</picture>

## Departures from the pre-registration

- **The binned table's hash.** Section 3 of the pre-registration lists the hash of the raw
  files (`raw_sha256` `e4619d55…`) and of the binned table (`bins_sha256` `5a3454c2…`), and
  section 9 commits to scoring on data with those hashes. The lab machine fetched the same
  600 files (identical raw hash) and binned them into a table whose hash is `40a10a86…`.
  Its build of numpy on Linux rounds some of the bins' sums and logarithms differently in the
  last bit from the laptop's on Windows, where the hash in the pre-registration was taken.
  Three checks say the data is the same. The window counts are identical. On the 2,000
  validation windows both machines fit `SignalRule` on, their scores agree to 3e-14
  relative. And all seven test runs, re-scored from the laptop's own table, reproduce the
  committed tables to within 1.5e-5 bps (see [Reproducing](#reproducing-these-numbers)). The
  pre-registration's hash therefore identified one machine's build, not the data;
  `scripts/reproduce_real.py` now identifies the data by its raw files.
- **Added after the results were seen** (exploratory, and labelled so above): the
  decomposition of the test period's kurtosis, and the point estimates without
  10 October 2025.
- Nothing else changed: the forecast, filters, windows, impact model, statistics and rules
  are those of the frozen pre-registration, and every rule is reported as it came out.

## Limits

- **Own impact is a model.** It is the simulator's linear model, at parameters that
  correspond to about a tenth of the window's volume, and it cannot be tested without real
  fills of real parent orders. R4 brackets it; the square-root law that empirical studies
  favour is not tried here.
- **Order placement is not modelled**: no limit orders, queue position or latency, and the
  spread and depth ladder are the simulator's. Every strategy pays the same half-spread on
  every share, so it cancels in the comparisons, but its real variation does not enter.
- **One market.** Crypto perpetual futures trade around the clock, without opening or closing
  auctions or overnight gaps, and their order flow may differ from equities'. The signal
  tested is one feature, taker-flow imbalance over 20 minutes; order-book imbalance at finer
  horizons is not.
- **Not live trading.** Nothing here forecasts the costs of a live strategy.
- **Ten training seeds** give intervals whose coverage is 91–94% rather than 95% when the seed
  spread dominates; the across-seed intervals of the simulator results share this.

Real order-level data (Nasdaq's public ITCH sample days, for instance) is the natural next
step: it lets the placement of child orders and their queue position be simulated against a
real book, which is where a learned policy has more room than in the schedule.

## Reproducing these numbers

What is committed: for every run, `results/real/<run>/` with `REPORT.md`, the tables
(`comparison.csv`, `per_seed.csv`, `summary.csv`, `schedules.csv`, `quick.csv`, and per run
`rules.csv`, `risk.json`, `bands.csv` or `signal_value.csv`) and `meta.json` (commit, data
hashes, store fingerprint, options); `results/real/diagnostics_test/` (R3a); the validation
rehearsal in `results/real/validation/`; and the lab's console log in
`results/lab_logs/replay_test_20261120_160619.log`. Per-episode tables (70–265 MB each) and
the market data are not. The data is public and fetched with checksums:

```bash
pip install -e ".[rl,dev,data]"
```
```bash
rlx fetch-data
```
```bash
rlx build-data
```
```bash
python scripts/reproduce_real.py --quick
```
```bash
python scripts/reproduce_real.py --all
```
```bash
python scripts/make_figures.py --only real
```

- `rlx fetch-data` downloads the 600 monthly files (~1 GB, every checksum verified) and
  `rlx build-data` bins them, with a data-quality report.
- `reproduce_real.py` repeats each committed run from its `meta.json` with the batched replay
  engine on the CPU (`--device cuda` for a GPU, `--engine numpy` for the one-episode-at-a-time
  reference) and compares the tables with the committed ones at 1e-3 bps. `--quick` re-scores
  the tuned VecPPO and the baselines on the first 4,000 test windows. Run on 20 November 2026
  on a laptop CPU under Windows, from that laptop's own binned table (whose hash differs from
  the lab's, see [Departures](#departures-from-the-pre-registration)), `--all` reproduced all
  seven committed results in 17 minutes: worst deviation 1.5e-5 bps (R3b), every other run
  under 3e-6.
- `make_figures.py --only real` redraws this page's figures from the committed tables
  (`--compute-tails` re-derives the shortfall tails, which needs R1's per-episode table).
- The whole study, data included, is `SPLIT=test bash scripts/lab/run_replay.sh` on a GPU
  machine ([scripts/lab/README.md](scripts/lab/README.md)); its seven replays took about four
  minutes on an RTX 4000 Ada, and the reference engine is checked against the batched one
  before they start.
