# Replay: `r2`

- Data: binance_um (test split), 30,110 windows scored as sells and as their mirror image (60,220 episodes per strategy).
- Market: raw prices, default book, imbalance `flow`, path `real`, impact x1.0, seasonal volatility.
- Store fingerprint `f3eb51a63723f8a4`, bins `40a10a86df4bd59a`.
- Windows in the split: 30,120; dropped by the data filters 10, for missing forecasts 0; kept 30,110.

`vs_AlmgrenChriss` is the mean paired gap in `objective_bps` (negative = cheaper). `ci_low`/`ci_high` is the across-seed 95% interval used for the simulator results (episode-level for baselines); `day_ci_low`/`day_ci_high` resamples calendar days and, for trained agents, training seeds too -- the interval to read on real data. `p_holm` is Holm-adjusted over the table.

| strategy | n_seeds | n_degenerate | J_bps | IS_bps | IS_std | IS_cvar95 | eff_steps | L1_vs_AC | vs_AlmgrenChriss | ci_low | ci_high | day_ci_low | day_ci_high | p_holm |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| AlmgrenChrissTV | — | — | 34.19 | 24.7 | 85.2 | 234.6 | 14.7 | 0.026 | -0.22 | -0.24 | -0.20 | -0.27 | -0.18 | 0.0024 |
| AlmgrenChriss | — | — | 34.41 | 24.6 | 85.9 | 236.5 | 14.8 | 0.000 | 0.00 | — | — | — | — | — |
| SignalRule | — | — | 34.41 | 24.6 | 85.9 | 236.5 | 14.8 | 0.000 | 0.00 | -0.00 | 0.00 | -0.00 | 0.00 | 1.0 |
| PPO | 10 | 0 | 39.02 | 24.1 | 100.4 | 290.2 | 13.9 | 0.153 | 4.61 | 4.14 | 5.03 | 3.78 | 5.43 | 0.0024 |
| TWAP | — | — | 42.12 | 20.4 | 120.1 | 312.8 | 20.0 | 0.497 | 7.71 | 7.45 | 8.00 | 6.82 | 8.82 | 0.0024 |
| DumpAtStart | — | — | 168.76 | 168.8 | 92.1 | 437.3 | 1.0 | 1.758 | 134.36 | 133.59 | 135.11 | 131.32 | 137.54 | 0.0024 |
| WaitThenDump | — | — | 233.88 | 168.8 | 224.3 | 764.2 | 1.0 | 1.958 | 199.47 | 197.12 | 202.02 | 190.74 | 210.03 | 0.0024 |

## Where the cost comes from

Mean per episode, bps: `timing_exo` is what the real path did to the schedule (no impact assumption); `perm_cost` and `market_impact` are the impact model's charges; `fee` the commission. They add up to the implementation shortfall.

| strategy | IS_bps | timing_exo_bps | perm_cost_bps | market_impact_bps | fee_bps | timing_vs_AlmgrenChriss | timing_ci_low | timing_ci_high |
|---|---|---|---|---|---|---|---|---|
| TWAP | 20.38 | 0.00 | 10.20 | 9.18 | 1.00 | 0.00 | 0.00 | 0.00 |
| PPO | 24.13 | -0.14 | 9.95 | 13.32 | 1.00 | -0.14 | -0.60 | 0.31 |
| AlmgrenChriss | 24.56 | 0.00 | 9.92 | 13.65 | 1.00 | — | — | — |
| SignalRule | 24.56 | 0.00 | 9.92 | 13.65 | 1.00 | -0.00 | -0.00 | 0.00 |
| AlmgrenChrissTV | 24.70 | 0.00 | 9.91 | 13.79 | 1.00 | -0.00 | -0.00 | 0.00 |
| WaitThenDump | 168.76 | 0.00 | 0.00 | 167.78 | 0.98 | 0.00 | 0.00 | 0.00 |
| DumpAtStart | 168.76 | 0.00 | 0.00 | 167.78 | 0.98 | -0.00 | -0.00 | 0.00 |

## By volatility band (forecast / training volatility)

| band | benchmark | strategy | n_episodes | gap | ci_low | ci_high |
|---|---|---|---|---|---|---|
| below 0.75 | AlmgrenChrissTV | TWAP | 17914 | 0.91 | 0.89 | 0.93 |
| below 0.75 | AlmgrenChrissTV | AlmgrenChriss | 17914 | 0.03 | 0.03 | 0.03 |
| below 0.75 | AlmgrenChrissTV | DumpAtStart | 17914 | 78.24 | 77.65 | 78.88 |
| below 0.75 | AlmgrenChrissTV | WaitThenDump | 17914 | 92.99 | 92.18 | 93.87 |
| below 0.75 | AlmgrenChrissTV | SignalRule | 17914 | 0.03 | 0.03 | 0.03 |
| below 0.75 | AlmgrenChrissTV | PPO | 17914 | 1.90 | 1.44 | 2.42 |
| below 0.75 | AlmgrenChriss | TWAP | 17914 | 0.88 | 0.86 | 0.90 |
| below 0.75 | AlmgrenChriss | DumpAtStart | 17914 | 78.21 | 77.62 | 78.85 |
| below 0.75 | AlmgrenChriss | WaitThenDump | 17914 | 92.96 | 92.15 | 93.84 |
| below 0.75 | AlmgrenChriss | SignalRule | 17914 | -0.00 | -0.00 | 0.00 |
| below 0.75 | AlmgrenChriss | AlmgrenChrissTV | 17914 | -0.03 | -0.03 | -0.03 |
| below 0.75 | AlmgrenChriss | PPO | 17914 | 1.87 | 1.41 | 2.39 |
| below 0.75 | TWAP | AlmgrenChriss | 17914 | -0.88 | -0.90 | -0.86 |
| below 0.75 | TWAP | DumpAtStart | 17914 | 77.33 | 76.75 | 77.95 |
| below 0.75 | TWAP | WaitThenDump | 17914 | 92.08 | 91.28 | 92.94 |
| below 0.75 | TWAP | SignalRule | 17914 | -0.88 | -0.90 | -0.86 |
| below 0.75 | TWAP | AlmgrenChrissTV | 17914 | -0.91 | -0.93 | -0.89 |
| below 0.75 | TWAP | PPO | 17914 | 0.99 | 0.52 | 1.51 |
| 0.75-1.25 (training) | AlmgrenChrissTV | TWAP | 26314 | 3.79 | 3.74 | 3.84 |
| 0.75-1.25 (training) | AlmgrenChrissTV | AlmgrenChriss | 26314 | 0.12 | 0.11 | 0.12 |
| 0.75-1.25 (training) | AlmgrenChrissTV | DumpAtStart | 26314 | 124.94 | 124.48 | 125.41 |
| 0.75-1.25 (training) | AlmgrenChrissTV | WaitThenDump | 26314 | 166.25 | 165.44 | 167.07 |
| 0.75-1.25 (training) | AlmgrenChrissTV | SignalRule | 26314 | 0.12 | 0.11 | 0.12 |
| 0.75-1.25 (training) | AlmgrenChrissTV | PPO | 26314 | 2.92 | 2.32 | 3.56 |
| 0.75-1.25 (training) | AlmgrenChriss | TWAP | 26314 | 3.67 | 3.62 | 3.72 |
| 0.75-1.25 (training) | AlmgrenChriss | DumpAtStart | 26314 | 124.82 | 124.36 | 125.29 |
| 0.75-1.25 (training) | AlmgrenChriss | WaitThenDump | 26314 | 166.14 | 165.33 | 166.95 |
| 0.75-1.25 (training) | AlmgrenChriss | SignalRule | 26314 | -0.00 | -0.00 | 0.00 |
| 0.75-1.25 (training) | AlmgrenChriss | AlmgrenChrissTV | 26314 | -0.12 | -0.12 | -0.11 |
| 0.75-1.25 (training) | AlmgrenChriss | PPO | 26314 | 2.81 | 2.20 | 3.45 |
| 0.75-1.25 (training) | TWAP | AlmgrenChriss | 26314 | -3.67 | -3.72 | -3.62 |
| 0.75-1.25 (training) | TWAP | DumpAtStart | 26314 | 121.15 | 120.73 | 121.58 |
| 0.75-1.25 (training) | TWAP | WaitThenDump | 26314 | 162.47 | 161.70 | 163.24 |
| 0.75-1.25 (training) | TWAP | SignalRule | 26314 | -3.67 | -3.72 | -3.62 |
| 0.75-1.25 (training) | TWAP | AlmgrenChrissTV | 26314 | -3.79 | -3.84 | -3.74 |
| 0.75-1.25 (training) | TWAP | PPO | 26314 | -0.86 | -1.46 | -0.22 |
| above 1.25 | AlmgrenChrissTV | TWAP | 15992 | 22.60 | 19.75 | 26.30 |
| above 1.25 | AlmgrenChrissTV | AlmgrenChriss | 15992 | 0.60 | 0.47 | 0.77 |
| above 1.25 | AlmgrenChrissTV | DumpAtStart | 15992 | 213.53 | 207.69 | 220.26 |
| above 1.25 | AlmgrenChrissTV | WaitThenDump | 15992 | 374.23 | 349.32 | 406.19 |
| above 1.25 | AlmgrenChrissTV | SignalRule | 15992 | 0.60 | 0.47 | 0.77 |
| above 1.25 | AlmgrenChrissTV | PPO | 15992 | 11.25 | 9.04 | 13.92 |
| above 1.25 | AlmgrenChriss | TWAP | 15992 | 22.00 | 19.26 | 25.56 |
| above 1.25 | AlmgrenChriss | DumpAtStart | 15992 | 212.93 | 207.22 | 219.56 |
| above 1.25 | AlmgrenChriss | WaitThenDump | 15992 | 373.63 | 348.85 | 405.43 |
| above 1.25 | AlmgrenChriss | SignalRule | 15992 | 0.00 | -0.00 | 0.00 |
| above 1.25 | AlmgrenChriss | AlmgrenChrissTV | 15992 | -0.60 | -0.77 | -0.47 |
| above 1.25 | AlmgrenChriss | PPO | 15992 | 10.65 | 8.53 | 13.22 |
| above 1.25 | TWAP | AlmgrenChriss | 15992 | -22.00 | -25.56 | -19.26 |
| above 1.25 | TWAP | DumpAtStart | 15992 | 190.93 | 187.73 | 194.44 |
| above 1.25 | TWAP | WaitThenDump | 15992 | 351.63 | 329.59 | 379.95 |
| above 1.25 | TWAP | SignalRule | 15992 | -22.00 | -25.56 | -19.26 |
| above 1.25 | TWAP | AlmgrenChrissTV | 15992 | -22.60 | -26.30 | -19.75 |
| above 1.25 | TWAP | PPO | 15992 | -11.35 | -13.77 | -9.07 |

SignalRule coefficient fitted on validation windows: beta = 0.0.
