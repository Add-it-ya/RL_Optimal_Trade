# Replay: `f3a_path_shuffled`

- Data: binance_um (validation split), 21,838 windows scored as sells and as their mirror image (43,676 episodes per strategy).
- Market: normalised prices, deep book, imbalance `flow`, path `shuffled`, impact x1.0.
- Store fingerprint `04891b35f8a8f17d`, bins `5a3454c2edd2423b`.
- Windows in the split: 21,900; dropped by the data filters 62, for missing forecasts 0; kept 21,838.

`vs_AlmgrenChriss` is the mean paired gap in `objective_bps` (negative = cheaper). `ci_low`/`ci_high` is the across-seed 95% interval used for the simulator results (episode-level for baselines); `day_ci_low`/`day_ci_high` resamples calendar days and, for trained agents, training seeds too -- the interval to read on real data. `p_holm` is Holm-adjusted over the table.

| strategy | n_seeds | n_degenerate | J_bps | IS_bps | IS_std | IS_cvar95 | eff_steps | L1_vs_AC | vs_AlmgrenChriss | ci_low | ci_high | day_ci_low | day_ci_high | p_holm |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| SignalRule | — | — | 28.27 | 20.9 | 77.2 | 195.4 | 13.6 | 0.001 | -0.59 | -0.68 | -0.50 | -0.73 | -0.46 | 0.0032 |
| VecPPO@e1t_C | 10 | 0 | 28.81 | 21.3 | 78.4 | 205.2 | 14.9 | 0.034 | -0.05 | -0.10 | 0.02 | -0.10 | 0.02 | 0.2 |
| AlmgrenChriss | — | — | 28.86 | 21.5 | 76.6 | 199.8 | 14.7 | 0.000 | 0.00 | — | — | — | — | — |
| PPO@e1b_5m | 10 | 0 | 29.07 | 21.2 | 80.2 | 211.4 | 15.2 | 0.062 | 0.21 | 0.06 | 0.41 | 0.04 | 0.42 | 0.0 |
| PPO@e1 | 10 | 0 | 29.30 | 20.7 | 83.5 | 218.1 | 16.1 | 0.121 | 0.45 | 0.20 | 0.73 | 0.19 | 0.72 | 0.0032 |
| DoubleDQN@e1 | 10 | 0 | 30.42 | 22.6 | 80.3 | 210.3 | 13.5 | 0.211 | 1.56 | 1.27 | 1.84 | 1.26 | 1.86 | 0.0032 |
| TWAP | — | — | 32.83 | 19.0 | 105.2 | 265.3 | 20.0 | 0.503 | 3.97 | 3.97 | 3.97 | 3.97 | 3.97 | 0.0032 |
| DumpAtStart | — | — | 154.41 | 154.4 | 0.7 | 155.5 | 1.0 | 1.759 | 125.55 | 125.55 | 125.55 | 125.55 | 125.55 | 0.0032 |
| WaitThenDump | — | — | 196.97 | 154.4 | 183.7 | 586.9 | 1.0 | 1.959 | 168.11 | 168.11 | 168.11 | 168.11 | 168.11 | 0.0032 |

## Where the cost comes from

Mean per episode, bps: `timing_exo` is what the real path did to the schedule (no impact assumption); `perm_cost` and `market_impact` are the impact model's charges; `fee` the commission. They add up to the implementation shortfall.

| strategy | IS_bps | timing_exo_bps | perm_cost_bps | market_impact_bps | fee_bps | timing_vs_AlmgrenChriss | timing_ci_low | timing_ci_high |
|---|---|---|---|---|---|---|---|---|
| TWAP | 19.00 | 0.00 | 9.50 | 8.50 | 1.00 | 0.00 | 0.00 | 0.00 |
| PPO@e1 | 20.73 | -0.03 | 9.37 | 10.39 | 1.00 | -0.03 | -0.16 | 0.10 |
| SignalRule | 20.90 | -1.50 | 9.26 | 12.14 | 1.00 | -1.50 | -1.64 | -1.37 |
| PPO@e1b_5m | 21.23 | -0.01 | 9.34 | 10.90 | 1.00 | -0.01 | -0.18 | 0.14 |
| VecPPO@e1t_C | 21.33 | -0.11 | 9.33 | 11.11 | 1.00 | -0.11 | -0.17 | -0.05 |
| AlmgrenChriss | 21.54 | 0.00 | 9.32 | 11.22 | 1.00 | — | — | — |
| DoubleDQN@e1 | 22.61 | -0.07 | 9.24 | 12.44 | 1.00 | -0.07 | -0.29 | 0.16 |
| DumpAtStart | 154.41 | 0.00 | 0.00 | 153.43 | 0.98 | 0.00 | 0.00 | 0.00 |
| WaitThenDump | 154.41 | 0.00 | 0.00 | 153.43 | 0.98 | 0.00 | 0.00 | 0.00 |

## Realised risk

- sd of IS: Almgren-Chriss 76.6, TWAP 105.2 bps; ratio 0.728 [0.723, 0.733] (simulator 0.73).
- TWAP's sd over the model's 99.4 bps: 1.059 [1.014, 1.107].
- Mean-variance objective of Almgren-Chriss minus TWAP's: -4.74 [-5.49, -4.09] bps.

## Pre-registered reading rules

P1-P5 of `docs/prereg/real_data_replay.md`, evaluated mechanically. Intervals resample days and training seeds; `p_value` is the equivalence p-value for P1 and the two-sided p-value of 'no difference' otherwise; `p_holm` adjusts the headline policy's P1, P4 and P5 together (VecPPO@e1t_C).

| family | rule | statistic | value | ci_low | ci_high | p_value | verdict | p_holm |
|---|---|---|---|---|---|---|---|---|
| VecPPO@e1t_C | P1 | gap to AlmgrenChriss in J (bps) | -0.045 | -0.102 | 0.021 | 0.000 | transfers | 0.001 |
| VecPPO@e1t_C | P1b | shift: real gap - simulator gap (e1t_C) (bps) | -0.130 | -0.200 | -0.057 | 0.001 | not flagged | — |
| VecPPO@e1t_C | P2 | median-seed L1 to AlmgrenChriss (degenerate seeds: 0) | 0.034 | — | — | — | pass | — |
| VecPPO@e1t_C | P5 | timing cost minus AlmgrenChriss's (bps) | -0.107 | -0.167 | -0.051 | 0.000 | below 0: times real prices profitably (check placebo F3) | 0.001 |
| PPO@e1b_5m | P1 | gap to AlmgrenChriss in J (bps) | 0.211 | 0.043 | 0.415 | 0.009 | transfers | — |
| PPO@e1b_5m | P1b | shift: real gap - simulator gap (e1b_5m_10seed) (bps) | 0.011 | -0.172 | 0.188 | 0.884 | not flagged | — |
| PPO@e1b_5m | P2 | median-seed L1 to AlmgrenChriss (degenerate seeds: 0) | 0.062 | — | — | — | pass | — |
| PPO@e1b_5m | P5 | timing cost minus AlmgrenChriss's (bps) | -0.014 | -0.175 | 0.142 | 0.924 | covers 0 | — |
| PPO@e1 | P1 | gap to AlmgrenChriss in J (bps) | 0.445 | 0.193 | 0.723 | 0.694 | inconclusive | — |
| PPO@e1 | P1b | shift: real gap - simulator gap (e1) (bps) | -0.023 | -0.171 | 0.128 | 0.754 | not flagged | — |
| PPO@e1 | P2 | median-seed L1 to AlmgrenChriss (degenerate seeds: 0) | 0.121 | — | — | — | fail | — |
| PPO@e1 | P5 | timing cost minus AlmgrenChriss's (bps) | -0.031 | -0.159 | 0.095 | 0.639 | covers 0 | — |
| DoubleDQN@e1 | P1 | gap to AlmgrenChriss in J (bps) | 1.565 | 1.258 | 1.861 | 1.000 | does not transfer | — |
| DoubleDQN@e1 | P1b | shift: real gap - simulator gap (e1) (bps) | -0.169 | -0.442 | 0.081 | 0.207 | not flagged | — |
| DoubleDQN@e1 | P2 | median-seed L1 to AlmgrenChriss (degenerate seeds: 0) | 0.211 | — | — | — | fail | — |
| DoubleDQN@e1 | P5 | timing cost minus AlmgrenChriss's (bps) | -0.068 | -0.291 | 0.159 | 0.564 | covers 0 | — |
| baselines | P3a | sd(IS) AlmgrenChriss / TWAP | 0.728 | 0.723 | 0.733 | — | risk reduction holds | — |
| baselines | P3b | sd(IS of TWAP) / the model's 99.4 bps | 1.059 | 1.014 | 1.107 | — | reference value (validation) | — |
| baselines | P4 | mean + lambda var of IS: AlmgrenChriss - TWAP (bps) | -4.744 | -5.487 | -4.088 | 0.000 | negative (AlmgrenChriss better, as expected) | 0.001 |

SignalRule coefficient fitted on validation windows: beta = 1.0.
