# Replay: `r1_raw`

- Data: binance_um (validation split), 21,838 windows scored as sells and as their mirror image (43,676 episodes per strategy).
- Market: raw prices, deep book, imbalance `flow`, path `real`, impact x1.0.
- Store fingerprint `46cd2b776b29cb1d`, bins `5a3454c2edd2423b`.
- Windows in the split: 21,900; dropped by the data filters 62, for missing forecasts 0; kept 21,838.

`vs_AlmgrenChriss` is the mean paired gap in `objective_bps` (negative = cheaper). `ci_low`/`ci_high` is the across-seed 95% interval used for the simulator results (episode-level for baselines); `day_ci_low`/`day_ci_high` resamples calendar days and, for trained agents, training seeds too -- the interval to read on real data. `p_holm` is Holm-adjusted over the table.

| strategy | n_seeds | n_degenerate | J_bps | IS_bps | IS_std | IS_cvar95 | eff_steps | L1_vs_AC | vs_AlmgrenChriss | ci_low | ci_high | day_ci_low | day_ci_high | p_holm |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| SignalRule | — | — | 35.95 | 26.1 | 88.2 | 247.4 | 14.5 | 0.000 | -0.00 | -0.00 | 0.00 | -0.00 | 0.00 | 0.2 |
| AlmgrenChriss | — | — | 35.95 | 26.1 | 88.2 | 247.4 | 14.5 | 0.000 | 0.00 | — | — | — | — | — |
| VecPPO@e1t_C | 10 | 0 | 37.36 | 24.3 | 97.3 | 269.9 | 14.9 | 0.046 | 1.41 | 1.31 | 1.54 | 1.07 | 1.83 | 0.0032 |
| PPO@e1b_5m | 10 | 0 | 37.74 | 24.1 | 99.4 | 276.0 | 15.2 | 0.071 | 1.79 | 1.51 | 2.11 | 1.32 | 2.36 | 0.0032 |
| PPO@e1 | 10 | 0 | 38.47 | 23.5 | 103.4 | 284.9 | 16.2 | 0.136 | 2.52 | 1.86 | 3.29 | 1.71 | 3.48 | 0.0032 |
| DoubleDQN@e1 | 10 | 0 | 39.28 | 25.6 | 99.5 | 277.9 | 13.6 | 0.222 | 3.34 | 2.79 | 3.93 | 2.66 | 4.13 | 0.0032 |
| TWAP | — | — | 45.63 | 21.5 | 129.6 | 343.2 | 20.0 | 0.515 | 9.69 | 9.30 | 10.09 | 8.55 | 11.04 | 0.0032 |
| DumpAtStart | — | — | 176.64 | 176.6 | 97.8 | 465.9 | 1.0 | 1.751 | 140.70 | 139.77 | 141.61 | 136.89 | 144.75 | 0.0032 |
| WaitThenDump | — | — | 250.85 | 176.6 | 244.0 | 845.2 | 1.0 | 1.960 | 214.90 | 212.28 | 217.51 | 205.21 | 225.52 | 0.0032 |

## Where the cost comes from

Mean per episode, bps: `timing_exo` is what the real path did to the schedule (no impact assumption); `perm_cost` and `market_impact` are the impact model's charges; `fee` the commission. They add up to the implementation shortfall.

| strategy | IS_bps | timing_exo_bps | perm_cost_bps | market_impact_bps | fee_bps | timing_vs_AlmgrenChriss | timing_ci_low | timing_ci_high |
|---|---|---|---|---|---|---|---|---|
| TWAP | 21.52 | 0.00 | 10.91 | 9.61 | 1.00 | 0.00 | 0.00 | 0.00 |
| PPO@e1 | 23.52 | -0.02 | 10.76 | 11.78 | 1.00 | -0.02 | -0.13 | 0.05 |
| PPO@e1b_5m | 24.06 | -0.02 | 10.73 | 12.36 | 1.00 | -0.02 | -0.13 | 0.05 |
| VecPPO@e1t_C | 24.29 | -0.01 | 10.71 | 12.59 | 1.00 | -0.01 | -0.05 | 0.02 |
| DoubleDQN@e1 | 25.63 | -0.08 | 10.61 | 14.10 | 1.00 | -0.08 | -0.19 | 0.02 |
| SignalRule | 26.14 | 0.00 | 10.58 | 14.56 | 1.00 | 0.00 | 0.00 | 0.00 |
| AlmgrenChriss | 26.14 | 0.00 | 10.58 | 14.56 | 1.00 | — | — | — |
| DumpAtStart | 176.64 | 0.00 | 0.00 | 175.66 | 0.98 | 0.00 | 0.00 | 0.00 |
| WaitThenDump | 176.64 | 0.00 | 0.00 | 175.66 | 0.98 | 0.00 | 0.00 | 0.00 |

## By volatility band (forecast / training volatility)

| band | benchmark | strategy | n_episodes | gap | ci_low | ci_high |
|---|---|---|---|---|---|---|
| below 0.75 | AlmgrenChriss | TWAP | 11380 | 0.96 | 0.93 | 0.99 |
| below 0.75 | AlmgrenChriss | DumpAtStart | 11380 | 74.14 | 73.17 | 75.11 |
| below 0.75 | AlmgrenChriss | WaitThenDump | 11380 | 88.50 | 87.17 | 89.83 |
| below 0.75 | AlmgrenChriss | SignalRule | 11380 | -0.00 | -0.00 | 0.00 |
| below 0.75 | AlmgrenChriss | DoubleDQN@e1 | 11380 | 0.98 | 0.76 | 1.23 |
| below 0.75 | AlmgrenChriss | PPO@e1 | 11380 | 0.18 | 0.10 | 0.27 |
| below 0.75 | AlmgrenChriss | PPO@e1b_5m | 11380 | 0.21 | 0.13 | 0.28 |
| below 0.75 | AlmgrenChriss | VecPPO@e1t_C | 11380 | 0.19 | 0.15 | 0.23 |
| below 0.75 | TWAP | AlmgrenChriss | 11380 | -0.96 | -0.99 | -0.93 |
| below 0.75 | TWAP | DumpAtStart | 11380 | 73.18 | 72.24 | 74.12 |
| below 0.75 | TWAP | WaitThenDump | 11380 | 87.54 | 86.24 | 88.84 |
| below 0.75 | TWAP | SignalRule | 11380 | -0.96 | -0.99 | -0.93 |
| below 0.75 | TWAP | DoubleDQN@e1 | 11380 | 0.02 | -0.20 | 0.27 |
| below 0.75 | TWAP | PPO@e1 | 11380 | -0.78 | -0.87 | -0.68 |
| below 0.75 | TWAP | PPO@e1b_5m | 11380 | -0.75 | -0.83 | -0.67 |
| below 0.75 | TWAP | VecPPO@e1t_C | 11380 | -0.76 | -0.82 | -0.71 |
| 0.75-1.25 (training) | AlmgrenChriss | TWAP | 18076 | 4.00 | 3.94 | 4.05 |
| 0.75-1.25 (training) | AlmgrenChriss | DumpAtStart | 18076 | 123.87 | 123.21 | 124.52 |
| 0.75-1.25 (training) | AlmgrenChriss | WaitThenDump | 18076 | 166.16 | 165.02 | 167.28 |
| 0.75-1.25 (training) | AlmgrenChriss | SignalRule | 18076 | -0.00 | -0.00 | 0.00 |
| 0.75-1.25 (training) | AlmgrenChriss | DoubleDQN@e1 | 18076 | 1.65 | 1.42 | 1.86 |
| 0.75-1.25 (training) | AlmgrenChriss | PPO@e1 | 18076 | 0.56 | 0.32 | 0.86 |
| 0.75-1.25 (training) | AlmgrenChriss | PPO@e1b_5m | 18076 | 0.31 | 0.18 | 0.48 |
| 0.75-1.25 (training) | AlmgrenChriss | VecPPO@e1t_C | 18076 | 0.12 | 0.08 | 0.18 |
| 0.75-1.25 (training) | TWAP | AlmgrenChriss | 18076 | -4.00 | -4.05 | -3.94 |
| 0.75-1.25 (training) | TWAP | DumpAtStart | 18076 | 119.88 | 119.27 | 120.47 |
| 0.75-1.25 (training) | TWAP | WaitThenDump | 18076 | 162.16 | 161.08 | 163.23 |
| 0.75-1.25 (training) | TWAP | SignalRule | 18076 | -4.00 | -4.05 | -3.94 |
| 0.75-1.25 (training) | TWAP | DoubleDQN@e1 | 18076 | -2.35 | -2.58 | -2.13 |
| 0.75-1.25 (training) | TWAP | PPO@e1 | 18076 | -3.43 | -3.68 | -3.13 |
| 0.75-1.25 (training) | TWAP | PPO@e1b_5m | 18076 | -3.68 | -3.82 | -3.51 |
| 0.75-1.25 (training) | TWAP | VecPPO@e1t_C | 18076 | -3.88 | -3.95 | -3.79 |
| above 1.25 | AlmgrenChriss | TWAP | 14220 | 23.91 | 20.93 | 27.50 |
| above 1.25 | AlmgrenChriss | DumpAtStart | 14220 | 215.35 | 209.80 | 221.80 |
| above 1.25 | AlmgrenChriss | WaitThenDump | 14220 | 378.02 | 357.32 | 401.33 |
| above 1.25 | AlmgrenChriss | SignalRule | 14220 | -0.00 | -0.00 | 0.00 |
| above 1.25 | AlmgrenChriss | DoubleDQN@e1 | 14220 | 7.37 | 5.33 | 9.79 |
| above 1.25 | AlmgrenChriss | PPO@e1 | 14220 | 6.88 | 4.72 | 9.59 |
| above 1.25 | AlmgrenChriss | PPO@e1b_5m | 14220 | 4.94 | 3.62 | 6.52 |
| above 1.25 | AlmgrenChriss | VecPPO@e1t_C | 14220 | 4.04 | 2.99 | 5.20 |
| above 1.25 | TWAP | AlmgrenChriss | 14220 | -23.91 | -27.50 | -20.93 |
| above 1.25 | TWAP | DumpAtStart | 14220 | 191.44 | 188.39 | 194.52 |
| above 1.25 | TWAP | WaitThenDump | 14220 | 354.11 | 336.56 | 373.66 |
| above 1.25 | TWAP | SignalRule | 14220 | -23.91 | -27.50 | -20.93 |
| above 1.25 | TWAP | DoubleDQN@e1 | 14220 | -16.54 | -19.39 | -14.05 |
| above 1.25 | TWAP | PPO@e1 | 14220 | -17.03 | -19.74 | -14.41 |
| above 1.25 | TWAP | PPO@e1b_5m | 14220 | -18.97 | -21.45 | -16.85 |
| above 1.25 | TWAP | VecPPO@e1t_C | 14220 | -19.87 | -22.30 | -17.78 |

SignalRule coefficient fitted on validation windows: beta = 0.0.
