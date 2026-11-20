# Replay: `r1`

- Data: binance_um (validation split), 21,838 windows scored as sells and as their mirror image (43,676 episodes per strategy).
- Market: normalised prices, deep book, imbalance `flow`, path `real`, impact x1.0.
- Store fingerprint `c195e18bb7bda7f9`, bins `5a3454c2edd2423b`.
- Windows in the split: 21,900; dropped by the data filters 62, for missing forecasts 0; kept 21,838.

`vs_AlmgrenChriss` is the mean paired gap in `objective_bps` (negative = cheaper). `ci_low`/`ci_high` is the across-seed 95% interval used for the simulator results (episode-level for baselines); `day_ci_low`/`day_ci_high` resamples calendar days and, for trained agents, training seeds too -- the interval to read on real data. `p_holm` is Holm-adjusted over the table.

| strategy | n_seeds | n_degenerate | J_bps | IS_bps | IS_std | IS_cvar95 | eff_steps | L1_vs_AC | vs_AlmgrenChriss | ci_low | ci_high | day_ci_low | day_ci_high | p_holm |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| SignalRule | — | — | 28.86 | 21.5 | 78.3 | 203.1 | 14.7 | 0.000 | -0.00 | -0.00 | -0.00 | -0.00 | -0.00 | 0.0032 |
| AlmgrenChriss | — | — | 28.86 | 21.5 | 78.3 | 203.1 | 14.7 | 0.000 | 0.00 | — | — | — | — | — |
| VecPPO@e1t_C | 10 | 0 | 28.92 | 21.4 | 79.6 | 208.0 | 14.9 | 0.036 | 0.06 | 0.04 | 0.08 | 0.02 | 0.10 | 0.0052 |
| PPO@e1b_5m | 10 | 0 | 29.08 | 21.2 | 81.4 | 213.9 | 15.2 | 0.061 | 0.22 | 0.12 | 0.34 | 0.10 | 0.36 | 0.0032 |
| PPO@e1 | 10 | 0 | 29.34 | 20.8 | 84.8 | 221.1 | 16.2 | 0.122 | 0.48 | 0.25 | 0.76 | 0.25 | 0.75 | 0.0032 |
| DoubleDQN@e1 | 10 | 0 | 30.44 | 22.6 | 81.4 | 213.5 | 13.6 | 0.207 | 1.58 | 1.39 | 1.75 | 1.37 | 1.76 | 0.0032 |
| TWAP | — | — | 32.83 | 19.0 | 106.6 | 268.9 | 20.0 | 0.503 | 3.97 | 3.97 | 3.97 | 3.97 | 3.97 | 0.0032 |
| DumpAtStart | — | — | 154.41 | 154.4 | 0.7 | 155.5 | 1.0 | 1.759 | 125.55 | 125.55 | 125.55 | 125.55 | 125.55 | 0.0032 |
| WaitThenDump | — | — | 196.97 | 154.4 | 183.7 | 586.9 | 1.0 | 1.959 | 168.11 | 168.11 | 168.11 | 168.11 | 168.11 | 0.0032 |

## Where the cost comes from

Mean per episode, bps: `timing_exo` is what the real path did to the schedule (no impact assumption); `perm_cost` and `market_impact` are the impact model's charges; `fee` the commission. They add up to the implementation shortfall.

| strategy | IS_bps | timing_exo_bps | perm_cost_bps | market_impact_bps | fee_bps | timing_vs_AlmgrenChriss | timing_ci_low | timing_ci_high |
|---|---|---|---|---|---|---|---|---|
| TWAP | 19.00 | 0.00 | 9.50 | 8.50 | 1.00 | 0.00 | 0.00 | 0.00 |
| PPO@e1 | 20.75 | -0.01 | 9.37 | 10.39 | 1.00 | -0.01 | -0.08 | 0.06 |
| PPO@e1b_5m | 21.23 | -0.01 | 9.34 | 10.90 | 1.00 | -0.01 | -0.09 | 0.07 |
| VecPPO@e1t_C | 21.41 | -0.00 | 9.33 | 11.09 | 1.00 | -0.00 | -0.04 | 0.02 |
| AlmgrenChriss | 21.54 | 0.00 | 9.32 | 11.22 | 1.00 | — | — | — |
| SignalRule | 21.54 | 0.00 | 9.32 | 11.22 | 1.00 | 0.00 | 0.00 | 0.00 |
| DoubleDQN@e1 | 22.59 | -0.07 | 9.24 | 12.43 | 1.00 | -0.07 | -0.15 | 0.00 |
| DumpAtStart | 154.41 | 0.00 | 0.00 | 153.43 | 0.98 | 0.00 | 0.00 | 0.00 |
| WaitThenDump | 154.41 | 0.00 | 0.00 | 153.43 | 0.98 | 0.00 | 0.00 | 0.00 |

## Realised risk

- sd of IS: Almgren-Chriss 78.3, TWAP 106.6 bps; ratio 0.734 [0.724, 0.745] (simulator 0.73).
- TWAP's sd over the model's 99.4 bps: 1.072 [1.024, 1.121].
- Mean-variance objective of Almgren-Chriss minus TWAP's: -4.79 [-5.51, -4.10] bps.

## Pre-registered reading rules

P1-P5 of `docs/prereg/real_data_replay.md`, evaluated mechanically. Intervals resample days and training seeds; `p_value` is the equivalence p-value for P1 and the two-sided p-value of 'no difference' otherwise; `p_holm` adjusts the headline policy's P1, P4 and P5 together (VecPPO@e1t_C).

| family | rule | statistic | value | ci_low | ci_high | p_value | verdict | p_holm |
|---|---|---|---|---|---|---|---|---|
| VecPPO@e1t_C | P1 | gap to AlmgrenChriss in J (bps) | 0.061 | 0.025 | 0.099 | 0.000 | transfers | 0.001 |
| VecPPO@e1t_C | P1b | shift: real gap - simulator gap (e1t_C) (bps) | -0.024 | -0.060 | 0.019 | 0.225 | not flagged | — |
| VecPPO@e1t_C | P2 | median-seed L1 to AlmgrenChriss (degenerate seeds: 0) | 0.036 | — | — | — | pass | — |
| VecPPO@e1t_C | P5 | timing cost minus AlmgrenChriss's (bps) | -0.003 | -0.037 | 0.025 | 0.797 | covers 0 | 0.797 |
| PPO@e1b_5m | P1 | gap to AlmgrenChriss in J (bps) | 0.224 | 0.101 | 0.357 | 0.000 | transfers | — |
| PPO@e1b_5m | P1b | shift: real gap - simulator gap (e1b_5m_10seed) (bps) | 0.024 | -0.054 | 0.128 | 0.614 | not flagged | — |
| PPO@e1b_5m | P2 | median-seed L1 to AlmgrenChriss (degenerate seeds: 0) | 0.061 | — | — | — | pass | — |
| PPO@e1b_5m | P5 | timing cost minus AlmgrenChriss's (bps) | -0.006 | -0.085 | 0.066 | 0.877 | covers 0 | — |
| PPO@e1 | P1 | gap to AlmgrenChriss in J (bps) | 0.476 | 0.246 | 0.752 | 0.824 | inconclusive | — |
| PPO@e1 | P1b | shift: real gap - simulator gap (e1) (bps) | 0.007 | -0.071 | 0.108 | 0.945 | not flagged | — |
| PPO@e1 | P2 | median-seed L1 to AlmgrenChriss (degenerate seeds: 0) | 0.122 | — | — | — | fail | — |
| PPO@e1 | P5 | timing cost minus AlmgrenChriss's (bps) | -0.005 | -0.085 | 0.063 | 0.896 | covers 0 | — |
| DoubleDQN@e1 | P1 | gap to AlmgrenChriss in J (bps) | 1.579 | 1.366 | 1.763 | 1.000 | does not transfer | — |
| DoubleDQN@e1 | P1b | shift: real gap - simulator gap (e1) (bps) | -0.155 | -0.306 | -0.015 | 0.031 | not flagged | — |
| DoubleDQN@e1 | P2 | median-seed L1 to AlmgrenChriss (degenerate seeds: 0) | 0.207 | — | — | — | fail | — |
| DoubleDQN@e1 | P5 | timing cost minus AlmgrenChriss's (bps) | -0.070 | -0.155 | 0.004 | 0.063 | covers 0 | — |
| baselines | P3a | sd(IS) AlmgrenChriss / TWAP | 0.734 | 0.724 | 0.745 | — | risk reduction holds | — |
| baselines | P3b | sd(IS of TWAP) / the model's 99.4 bps | 1.072 | 1.024 | 1.121 | — | reference value (validation) | — |
| baselines | P4 | mean + lambda var of IS: AlmgrenChriss - TWAP (bps) | -4.789 | -5.507 | -4.097 | 0.000 | negative (AlmgrenChriss better, as expected) | 0.001 |

SignalRule coefficient fitted on validation windows: beta = 0.0.
