# Replay: `r1_raw`

- Data: binance_um (test split), 30,110 windows scored as sells and as their mirror image (60,220 episodes per strategy).
- Market: raw prices, deep book, imbalance `flow`, path `real`, impact x1.0.
- Store fingerprint `9810f592e3994dd2`, bins `40a10a86df4bd59a`.
- Windows in the split: 30,120; dropped by the data filters 10, for missing forecasts 0; kept 30,110.

`vs_AlmgrenChriss` is the mean paired gap in `objective_bps` (negative = cheaper). `ci_low`/`ci_high` is the across-seed 95% interval used for the simulator results (episode-level for baselines); `day_ci_low`/`day_ci_high` resamples calendar days and, for trained agents, training seeds too -- the interval to read on real data. `p_holm` is Holm-adjusted over the table.

| strategy | n_seeds | n_degenerate | J_bps | IS_bps | IS_std | IS_cvar95 | eff_steps | L1_vs_AC | vs_AlmgrenChriss | ci_low | ci_high | day_ci_low | day_ci_high | p_holm |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| SignalRule | — | — | 35.29 | 25.7 | 87.4 | 244.0 | 14.6 | 0.000 | -0.00 | -0.00 | 0.00 | -0.00 | 0.00 | 0.2 |
| AlmgrenChriss | — | — | 35.29 | 25.7 | 87.4 | 244.0 | 14.6 | 0.000 | 0.00 | — | — | — | — | — |
| VecPPO@e1t_C | 10 | 0 | 37.44 | 23.9 | 92.3 | 253.1 | 14.9 | 0.043 | 2.14 | 2.03 | 2.28 | 0.92 | 4.03 | 0.0032 |
| PPO@e1b_5m | 10 | 0 | 37.84 | 23.6 | 94.1 | 258.5 | 15.2 | 0.068 | 2.54 | 2.24 | 2.90 | 1.20 | 4.58 | 0.0032 |
| PPO@e1 | 10 | 0 | 38.66 | 23.1 | 97.6 | 265.9 | 16.2 | 0.131 | 3.36 | 2.62 | 4.20 | 1.65 | 5.87 | 0.0032 |
| DoubleDQN@e1 | 10 | 0 | 39.50 | 25.2 | 94.4 | 261.2 | 13.6 | 0.216 | 4.21 | 3.57 | 4.90 | 2.71 | 6.52 | 0.0032 |
| TWAP | — | — | 46.30 | 21.1 | 120.3 | 314.5 | 20.0 | 0.509 | 11.01 | 10.09 | 12.07 | 7.83 | 15.63 | 0.0032 |
| DumpAtStart | — | — | 173.28 | 173.3 | 111.4 | 476.5 | 1.0 | 1.753 | 137.98 | 137.13 | 138.83 | 134.41 | 141.79 | 0.0032 |
| WaitThenDump | — | — | 250.71 | 173.3 | 232.9 | 798.3 | 1.0 | 1.959 | 215.42 | 211.09 | 220.35 | 199.28 | 237.20 | 0.0032 |

## Where the cost comes from

Mean per episode, bps: `timing_exo` is what the real path did to the schedule (no impact assumption); `perm_cost` and `market_impact` are the impact model's charges; `fee` the commission. They add up to the implementation shortfall.

| strategy | IS_bps | timing_exo_bps | perm_cost_bps | market_impact_bps | fee_bps | timing_vs_AlmgrenChriss | timing_ci_low | timing_ci_high |
|---|---|---|---|---|---|---|---|---|
| TWAP | 21.14 | 0.00 | 10.69 | 9.44 | 1.00 | 0.00 | 0.00 | 0.00 |
| PPO@e1 | 23.09 | -0.03 | 10.55 | 11.57 | 1.00 | -0.03 | -0.12 | 0.03 |
| PPO@e1b_5m | 23.63 | -0.03 | 10.52 | 12.14 | 1.00 | -0.03 | -0.12 | 0.04 |
| VecPPO@e1t_C | 23.85 | -0.01 | 10.50 | 12.36 | 1.00 | -0.01 | -0.05 | 0.02 |
| DoubleDQN@e1 | 25.22 | -0.02 | 10.40 | 13.84 | 1.00 | -0.02 | -0.13 | 0.07 |
| SignalRule | 25.73 | -0.00 | 10.37 | 14.37 | 1.00 | -0.00 | -0.00 | 0.00 |
| AlmgrenChriss | 25.73 | 0.00 | 10.37 | 14.37 | 1.00 | — | — | — |
| WaitThenDump | 173.27 | 0.00 | 0.00 | 172.29 | 0.98 | 0.00 | 0.00 | 0.00 |
| DumpAtStart | 173.28 | 0.00 | 0.00 | 172.29 | 0.98 | -0.00 | -0.00 | 0.00 |

## By volatility band (forecast / training volatility)

| band | benchmark | strategy | n_episodes | gap | ci_low | ci_high |
|---|---|---|---|---|---|---|
| below 0.75 | AlmgrenChriss | TWAP | 15356 | 1.03 | 1.01 | 1.05 |
| below 0.75 | AlmgrenChriss | DumpAtStart | 15356 | 76.77 | 76.09 | 77.47 |
| below 0.75 | AlmgrenChriss | WaitThenDump | 15356 | 92.03 | 91.11 | 93.00 |
| below 0.75 | AlmgrenChriss | SignalRule | 15356 | -0.00 | -0.00 | 0.00 |
| below 0.75 | AlmgrenChriss | DoubleDQN@e1 | 15356 | 1.07 | 0.83 | 1.32 |
| below 0.75 | AlmgrenChriss | PPO@e1 | 15356 | 0.21 | 0.13 | 0.32 |
| below 0.75 | AlmgrenChriss | PPO@e1b_5m | 15356 | 0.23 | 0.16 | 0.32 |
| below 0.75 | AlmgrenChriss | VecPPO@e1t_C | 15356 | 0.20 | 0.16 | 0.24 |
| below 0.75 | TWAP | AlmgrenChriss | 15356 | -1.03 | -1.05 | -1.01 |
| below 0.75 | TWAP | DumpAtStart | 15356 | 75.74 | 75.08 | 76.41 |
| below 0.75 | TWAP | WaitThenDump | 15356 | 91.00 | 90.10 | 91.94 |
| below 0.75 | TWAP | SignalRule | 15356 | -1.03 | -1.05 | -1.01 |
| below 0.75 | TWAP | DoubleDQN@e1 | 15356 | 0.04 | -0.21 | 0.28 |
| below 0.75 | TWAP | PPO@e1 | 15356 | -0.82 | -0.91 | -0.72 |
| below 0.75 | TWAP | PPO@e1b_5m | 15356 | -0.80 | -0.87 | -0.71 |
| below 0.75 | TWAP | VecPPO@e1t_C | 15356 | -0.83 | -0.88 | -0.78 |
| 0.75-1.25 (training) | AlmgrenChriss | TWAP | 27444 | 3.92 | 3.87 | 3.97 |
| 0.75-1.25 (training) | AlmgrenChriss | DumpAtStart | 27444 | 123.06 | 122.51 | 123.63 |
| 0.75-1.25 (training) | AlmgrenChriss | WaitThenDump | 27444 | 164.72 | 163.77 | 165.70 |
| 0.75-1.25 (training) | AlmgrenChriss | SignalRule | 27444 | 0.00 | -0.00 | 0.00 |
| 0.75-1.25 (training) | AlmgrenChriss | DoubleDQN@e1 | 27444 | 1.66 | 1.46 | 1.84 |
| 0.75-1.25 (training) | AlmgrenChriss | PPO@e1 | 27444 | 0.48 | 0.24 | 0.76 |
| 0.75-1.25 (training) | AlmgrenChriss | PPO@e1b_5m | 27444 | 0.23 | 0.10 | 0.37 |
| 0.75-1.25 (training) | AlmgrenChriss | VecPPO@e1t_C | 27444 | 0.09 | 0.05 | 0.13 |
| 0.75-1.25 (training) | TWAP | AlmgrenChriss | 27444 | -3.92 | -3.97 | -3.87 |
| 0.75-1.25 (training) | TWAP | DumpAtStart | 27444 | 119.15 | 118.65 | 119.66 |
| 0.75-1.25 (training) | TWAP | WaitThenDump | 27444 | 160.81 | 159.90 | 161.73 |
| 0.75-1.25 (training) | TWAP | SignalRule | 27444 | -3.92 | -3.97 | -3.87 |
| 0.75-1.25 (training) | TWAP | DoubleDQN@e1 | 27444 | -2.26 | -2.46 | -2.07 |
| 0.75-1.25 (training) | TWAP | PPO@e1 | 27444 | -3.44 | -3.68 | -3.15 |
| 0.75-1.25 (training) | TWAP | PPO@e1b_5m | 27444 | -3.68 | -3.83 | -3.54 |
| 0.75-1.25 (training) | TWAP | VecPPO@e1t_C | 27444 | -3.83 | -3.89 | -3.76 |
| above 1.25 | AlmgrenChriss | TWAP | 17420 | 30.97 | 20.66 | 46.05 |
| above 1.25 | AlmgrenChriss | DumpAtStart | 17420 | 215.45 | 208.00 | 224.36 |
| above 1.25 | AlmgrenChriss | WaitThenDump | 17420 | 404.05 | 355.40 | 474.24 |
| above 1.25 | AlmgrenChriss | SignalRule | 17420 | -0.00 | -0.00 | 0.00 |
| above 1.25 | AlmgrenChriss | DoubleDQN@e1 | 17420 | 11.00 | 5.69 | 19.05 |
| above 1.25 | AlmgrenChriss | PPO@e1 | 17420 | 10.68 | 5.08 | 18.95 |
| above 1.25 | AlmgrenChriss | PPO@e1b_5m | 17420 | 8.22 | 3.68 | 15.04 |
| above 1.25 | AlmgrenChriss | VecPPO@e1t_C | 17420 | 7.09 | 2.94 | 13.31 |
| above 1.25 | TWAP | AlmgrenChriss | 17420 | -30.97 | -46.05 | -20.66 |
| above 1.25 | TWAP | DumpAtStart | 17420 | 184.47 | 176.18 | 190.43 |
| above 1.25 | TWAP | WaitThenDump | 17420 | 373.07 | 334.71 | 428.35 |
| above 1.25 | TWAP | SignalRule | 17420 | -30.97 | -46.05 | -20.66 |
| above 1.25 | TWAP | DoubleDQN@e1 | 17420 | -19.98 | -28.64 | -13.98 |
| above 1.25 | TWAP | PPO@e1 | 17420 | -20.30 | -28.48 | -14.47 |
| above 1.25 | TWAP | PPO@e1b_5m | 17420 | -22.75 | -31.67 | -16.73 |
| above 1.25 | TWAP | VecPPO@e1t_C | 17420 | -23.88 | -32.94 | -17.54 |

SignalRule coefficient fitted on validation windows: beta = 0.0.
