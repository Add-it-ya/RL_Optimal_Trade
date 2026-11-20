# Replay: `f3a_path_shuffled_v2`

- Data: binance_um (validation split), 21,838 windows scored as sells and as their mirror image (43,676 episodes per strategy).
- Market: normalised prices, deep book, imbalance `flow`, path `shuffled`, impact x1.0.
- Store fingerprint `bec945efe0db1e1b`, bins `5a3454c2edd2423b`.
- Windows in the split: 21,900; dropped by the data filters 62, for missing forecasts 0; kept 21,838.

`vs_AlmgrenChriss` is the mean paired gap in `objective_bps` (negative = cheaper). `ci_low`/`ci_high` is the across-seed 95% interval used for the simulator results (episode-level for baselines); `day_ci_low`/`day_ci_high` resamples calendar days and, for trained agents, training seeds too -- the interval to read on real data. `p_holm` is Holm-adjusted over the table.

| strategy | n_seeds | n_degenerate | J_bps | IS_bps | IS_std | IS_cvar95 | eff_steps | L1_vs_AC | vs_AlmgrenChriss | ci_low | ci_high | day_ci_low | day_ci_high | p_holm |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| SignalRule | — | — | 28.86 | 21.5 | 76.6 | 199.8 | 14.7 | 0.000 | -0.00 | -0.00 | -0.00 | -0.00 | -0.00 | 0.0032 |
| AlmgrenChriss | — | — | 28.86 | 21.5 | 76.6 | 199.8 | 14.7 | 0.000 | 0.00 | — | — | — | — | — |
| VecPPO@e1t_C | 10 | 0 | 28.89 | 21.4 | 78.4 | 205.3 | 14.9 | 0.035 | 0.03 | -0.01 | 0.07 | -0.02 | 0.08 | 0.3 |
| PPO@e1b_5m | 10 | 0 | 29.05 | 21.2 | 80.2 | 211.3 | 15.2 | 0.060 | 0.19 | 0.07 | 0.36 | 0.04 | 0.36 | 0.0 |
| PPO@e1 | 10 | 0 | 29.29 | 20.7 | 83.5 | 218.1 | 16.2 | 0.121 | 0.43 | 0.21 | 0.72 | 0.20 | 0.72 | 0.0032 |
| DoubleDQN@e1 | 10 | 0 | 30.43 | 22.6 | 80.5 | 211.1 | 13.6 | 0.207 | 1.57 | 1.36 | 1.76 | 1.35 | 1.78 | 0.0032 |
| TWAP | — | — | 32.83 | 19.0 | 105.2 | 265.3 | 20.0 | 0.503 | 3.97 | 3.97 | 3.97 | 3.97 | 3.97 | 0.0032 |
| DumpAtStart | — | — | 154.41 | 154.4 | 0.7 | 155.5 | 1.0 | 1.759 | 125.55 | 125.55 | 125.55 | 125.55 | 125.55 | 0.0032 |
| WaitThenDump | — | — | 196.98 | 154.4 | 183.7 | 586.8 | 1.0 | 1.959 | 168.12 | 168.11 | 168.12 | 168.11 | 168.12 | 0.0032 |

## Where the cost comes from

Mean per episode, bps: `timing_exo` is what the real path did to the schedule (no impact assumption); `perm_cost` and `market_impact` are the impact model's charges; `fee` the commission. They add up to the implementation shortfall.

| strategy | IS_bps | timing_exo_bps | perm_cost_bps | market_impact_bps | fee_bps | timing_vs_AlmgrenChriss | timing_ci_low | timing_ci_high |
|---|---|---|---|---|---|---|---|---|
| TWAP | 19.00 | 0.00 | 9.50 | 8.50 | 1.00 | 0.00 | 0.00 | 0.00 |
| PPO@e1 | 20.72 | -0.04 | 9.37 | 10.39 | 1.00 | -0.04 | -0.15 | 0.03 |
| PPO@e1b_5m | 21.21 | -0.04 | 9.34 | 10.90 | 1.00 | -0.04 | -0.15 | 0.06 |
| VecPPO@e1t_C | 21.39 | -0.04 | 9.33 | 11.10 | 1.00 | -0.04 | -0.08 | 0.00 |
| AlmgrenChriss | 21.54 | 0.00 | 9.32 | 11.22 | 1.00 | — | — | — |
| SignalRule | 21.54 | 0.00 | 9.32 | 11.22 | 1.00 | 0.00 | 0.00 | 0.00 |
| DoubleDQN@e1 | 22.58 | -0.07 | 9.24 | 12.41 | 1.00 | -0.07 | -0.20 | 0.06 |
| DumpAtStart | 154.41 | 0.00 | 0.00 | 153.43 | 0.98 | 0.00 | 0.00 | 0.00 |
| WaitThenDump | 154.42 | 0.00 | 0.00 | 153.43 | 0.98 | 0.00 | 0.00 | 0.00 |

## Realised risk

- sd of IS: Almgren-Chriss 76.6, TWAP 105.2 bps; ratio 0.728 [0.723, 0.733] (simulator 0.73).
- TWAP's sd over the model's 99.4 bps: 1.059 [1.014, 1.107].
- Mean-variance objective of Almgren-Chriss minus TWAP's: -4.74 [-5.49, -4.09] bps.

## Pre-registered reading rules

P1-P5 of `docs/prereg/real_data_replay.md`, evaluated mechanically. Intervals resample days and training seeds; `p_value` is the equivalence p-value for P1 and the two-sided p-value of 'no difference' otherwise; `p_holm` adjusts the headline policy's P1, P4 and P5 together (VecPPO@e1t_C).

| family | rule | statistic | value | ci_low | ci_high | p_value | verdict | p_holm |
|---|---|---|---|---|---|---|---|---|
| VecPPO@e1t_C | P1 | gap to AlmgrenChriss in J (bps) | 0.027 | -0.020 | 0.075 | 0.000 | transfers | 0.001 |
| VecPPO@e1t_C | P1b | shift: real gap - simulator gap (e1t_C) (bps) | -0.058 | -0.104 | -0.011 | 0.020 | not flagged | — |
| VecPPO@e1t_C | P2 | median-seed L1 to AlmgrenChriss (degenerate seeds: 0) | 0.035 | — | — | — | pass | — |
| VecPPO@e1t_C | P5 | timing cost minus AlmgrenChriss's (bps) | -0.035 | -0.078 | 0.002 | 0.060 | covers 0 | 0.060 |
| PPO@e1b_5m | P1 | gap to AlmgrenChriss in J (bps) | 0.188 | 0.043 | 0.359 | 0.001 | transfers | — |
| PPO@e1b_5m | P1b | shift: real gap - simulator gap (e1b_5m_10seed) (bps) | -0.012 | -0.116 | 0.078 | 0.861 | not flagged | — |
| PPO@e1b_5m | P2 | median-seed L1 to AlmgrenChriss (degenerate seeds: 0) | 0.060 | — | — | — | pass | — |
| PPO@e1b_5m | P5 | timing cost minus AlmgrenChriss's (bps) | -0.036 | -0.152 | 0.062 | 0.543 | covers 0 | — |
| PPO@e1 | P1 | gap to AlmgrenChriss in J (bps) | 0.435 | 0.198 | 0.718 | 0.622 | inconclusive | — |
| PPO@e1 | P1b | shift: real gap - simulator gap (e1) (bps) | -0.034 | -0.119 | 0.035 | 0.335 | not flagged | — |
| PPO@e1 | P2 | median-seed L1 to AlmgrenChriss (degenerate seeds: 0) | 0.121 | — | — | — | fail | — |
| PPO@e1 | P5 | timing cost minus AlmgrenChriss's (bps) | -0.042 | -0.148 | 0.026 | 0.299 | covers 0 | — |
| DoubleDQN@e1 | P1 | gap to AlmgrenChriss in J (bps) | 1.568 | 1.353 | 1.780 | 1.000 | does not transfer | — |
| DoubleDQN@e1 | P1b | shift: real gap - simulator gap (e1) (bps) | -0.166 | -0.357 | 0.013 | 0.076 | not flagged | — |
| DoubleDQN@e1 | P2 | median-seed L1 to AlmgrenChriss (degenerate seeds: 0) | 0.207 | — | — | — | fail | — |
| DoubleDQN@e1 | P5 | timing cost minus AlmgrenChriss's (bps) | -0.068 | -0.196 | 0.058 | 0.280 | covers 0 | — |
| baselines | P3a | sd(IS) AlmgrenChriss / TWAP | 0.728 | 0.723 | 0.733 | — | risk reduction holds | — |
| baselines | P3b | sd(IS of TWAP) / the model's 99.4 bps | 1.059 | 1.014 | 1.107 | — | reference value (validation) | — |
| baselines | P4 | mean + lambda var of IS: AlmgrenChriss - TWAP (bps) | -4.744 | -5.487 | -4.088 | 0.000 | negative (AlmgrenChriss better, as expected) | 0.001 |

SignalRule coefficient fitted on validation windows: beta = 0.0.
