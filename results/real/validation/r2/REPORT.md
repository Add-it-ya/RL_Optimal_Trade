# Replay: `r2`

- Data: binance_um (validation split), 21,838 windows scored as sells and as their mirror image (43,676 episodes per strategy).
- Market: raw prices, default book, imbalance `flow`, path `real`, impact x1.0, seasonal volatility.
- Store fingerprint `c2d8e12ca5f86a43`, bins `5a3454c2edd2423b`.
- Windows in the split: 21,900; dropped by the data filters 62, for missing forecasts 0; kept 21,838.

`vs_AlmgrenChriss` is the mean paired gap in `objective_bps` (negative = cheaper). `ci_low`/`ci_high` is the across-seed 95% interval used for the simulator results (episode-level for baselines); `day_ci_low`/`day_ci_high` resamples calendar days and, for trained agents, training seeds too -- the interval to read on real data. `p_holm` is Holm-adjusted over the table.

| strategy | n_seeds | n_degenerate | J_bps | IS_bps | IS_std | IS_cvar95 | eff_steps | L1_vs_AC | vs_AlmgrenChriss | ci_low | ci_high | day_ci_low | day_ci_high | p_holm |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| AlmgrenChrissTV | — | — | 36.01 | 25.9 | 88.3 | 247.2 | 14.4 | 0.026 | -0.21 | -0.22 | -0.20 | -0.24 | -0.19 | 0.0024 |
| AlmgrenChriss | — | — | 36.22 | 25.6 | 88.9 | 248.2 | 14.6 | 0.000 | 0.00 | — | — | — | — | — |
| SignalRule | — | — | 36.22 | 25.6 | 88.9 | 248.2 | 14.6 | 0.000 | 0.00 | -0.00 | 0.00 | -0.00 | 0.00 | 0.8 |
| PPO | 10 | 0 | 41.71 | 25.0 | 107.4 | 313.6 | 14.0 | 0.161 | 5.48 | 4.92 | 5.98 | 4.49 | 6.54 | 0.0024 |
| TWAP | — | — | 45.36 | 21.0 | 129.6 | 342.4 | 20.0 | 0.503 | 9.14 | 8.69 | 9.65 | 8.02 | 10.47 | 0.0024 |
| DumpAtStart | — | — | 174.53 | 174.5 | 97.2 | 458.5 | 1.0 | 1.755 | 138.31 | 137.42 | 139.20 | 134.62 | 142.21 | 0.0024 |
| WaitThenDump | — | — | 245.05 | 174.5 | 243.8 | 841.1 | 1.0 | 1.958 | 208.83 | 206.18 | 211.48 | 199.42 | 219.02 | 0.0024 |

## Where the cost comes from

Mean per episode, bps: `timing_exo` is what the real path did to the schedule (no impact assumption); `perm_cost` and `market_impact` are the impact model's charges; `fee` the commission. They add up to the implementation shortfall.

| strategy | IS_bps | timing_exo_bps | perm_cost_bps | market_impact_bps | fee_bps | timing_vs_AlmgrenChriss | timing_ci_low | timing_ci_high |
|---|---|---|---|---|---|---|---|---|
| TWAP | 21.03 | 0.00 | 10.57 | 9.47 | 1.00 | 0.00 | 0.00 | 0.00 |
| PPO | 25.02 | 0.04 | 10.31 | 13.67 | 1.00 | 0.04 | -0.53 | 0.60 |
| AlmgrenChriss | 25.60 | 0.00 | 10.25 | 14.35 | 1.00 | — | — | — |
| SignalRule | 25.60 | 0.00 | 10.25 | 14.35 | 1.00 | 0.00 | 0.00 | 0.00 |
| AlmgrenChrissTV | 25.88 | 0.00 | 10.24 | 14.65 | 1.00 | 0.00 | 0.00 | 0.00 |
| DumpAtStart | 174.53 | 0.00 | 0.00 | 173.55 | 0.98 | 0.00 | 0.00 | 0.00 |
| WaitThenDump | 174.53 | 0.00 | 0.00 | 173.55 | 0.98 | 0.00 | 0.00 | 0.00 |

## By volatility band (forecast / training volatility)

| band | benchmark | strategy | n_episodes | gap | ci_low | ci_high |
|---|---|---|---|---|---|---|
| below 0.75 | AlmgrenChrissTV | TWAP | 12784 | 0.89 | 0.86 | 0.92 |
| below 0.75 | AlmgrenChrissTV | AlmgrenChriss | 12784 | 0.03 | 0.03 | 0.04 |
| below 0.75 | AlmgrenChrissTV | DumpAtStart | 12784 | 74.93 | 73.91 | 75.93 |
| below 0.75 | AlmgrenChrissTV | WaitThenDump | 12784 | 88.64 | 87.26 | 89.99 |
| below 0.75 | AlmgrenChrissTV | SignalRule | 12784 | 0.03 | 0.03 | 0.04 |
| below 0.75 | AlmgrenChrissTV | PPO | 12784 | 1.59 | 1.16 | 2.07 |
| below 0.75 | AlmgrenChriss | TWAP | 12784 | 0.86 | 0.83 | 0.89 |
| below 0.75 | AlmgrenChriss | DumpAtStart | 12784 | 74.90 | 73.88 | 75.90 |
| below 0.75 | AlmgrenChriss | WaitThenDump | 12784 | 88.61 | 87.23 | 89.95 |
| below 0.75 | AlmgrenChriss | SignalRule | 12784 | -0.00 | -0.00 | 0.00 |
| below 0.75 | AlmgrenChriss | AlmgrenChrissTV | 12784 | -0.03 | -0.04 | -0.03 |
| below 0.75 | AlmgrenChriss | PPO | 12784 | 1.56 | 1.13 | 2.03 |
| below 0.75 | TWAP | AlmgrenChriss | 12784 | -0.86 | -0.89 | -0.83 |
| below 0.75 | TWAP | DumpAtStart | 12784 | 74.04 | 73.05 | 75.01 |
| below 0.75 | TWAP | WaitThenDump | 12784 | 87.75 | 86.40 | 89.07 |
| below 0.75 | TWAP | SignalRule | 12784 | -0.86 | -0.89 | -0.83 |
| below 0.75 | TWAP | AlmgrenChrissTV | 12784 | -0.89 | -0.92 | -0.86 |
| below 0.75 | TWAP | PPO | 12784 | 0.70 | 0.26 | 1.18 |
| 0.75-1.25 (training) | AlmgrenChrissTV | TWAP | 17478 | 4.02 | 3.96 | 4.08 |
| 0.75-1.25 (training) | AlmgrenChrissTV | AlmgrenChriss | 17478 | 0.12 | 0.12 | 0.13 |
| 0.75-1.25 (training) | AlmgrenChrissTV | DumpAtStart | 17478 | 125.66 | 125.09 | 126.20 |
| 0.75-1.25 (training) | AlmgrenChrissTV | WaitThenDump | 17478 | 167.66 | 166.70 | 168.61 |
| 0.75-1.25 (training) | AlmgrenChrissTV | SignalRule | 17478 | 0.12 | 0.12 | 0.13 |
| 0.75-1.25 (training) | AlmgrenChrissTV | PPO | 17478 | 3.32 | 2.59 | 4.10 |
| 0.75-1.25 (training) | AlmgrenChriss | TWAP | 17478 | 3.90 | 3.84 | 3.96 |
| 0.75-1.25 (training) | AlmgrenChriss | DumpAtStart | 17478 | 125.53 | 124.96 | 126.07 |
| 0.75-1.25 (training) | AlmgrenChriss | WaitThenDump | 17478 | 167.54 | 166.57 | 168.48 |
| 0.75-1.25 (training) | AlmgrenChriss | SignalRule | 17478 | 0.00 | -0.00 | 0.00 |
| 0.75-1.25 (training) | AlmgrenChriss | AlmgrenChrissTV | 17478 | -0.12 | -0.13 | -0.12 |
| 0.75-1.25 (training) | AlmgrenChriss | PPO | 17478 | 3.20 | 2.46 | 3.98 |
| 0.75-1.25 (training) | TWAP | AlmgrenChriss | 17478 | -3.90 | -3.96 | -3.84 |
| 0.75-1.25 (training) | TWAP | DumpAtStart | 17478 | 121.63 | 121.10 | 122.12 |
| 0.75-1.25 (training) | TWAP | WaitThenDump | 17478 | 163.64 | 162.71 | 164.54 |
| 0.75-1.25 (training) | TWAP | SignalRule | 17478 | -3.90 | -3.96 | -3.84 |
| 0.75-1.25 (training) | TWAP | AlmgrenChrissTV | 17478 | -4.02 | -4.08 | -3.96 |
| 0.75-1.25 (training) | TWAP | PPO | 17478 | -0.70 | -1.44 | 0.08 |
| above 1.25 | AlmgrenChrissTV | TWAP | 13414 | 24.35 | 21.22 | 27.85 |
| above 1.25 | AlmgrenChrissTV | AlmgrenChriss | 13414 | 0.49 | 0.43 | 0.56 |
| above 1.25 | AlmgrenChrissTV | DumpAtStart | 13414 | 215.89 | 210.30 | 221.90 |
| above 1.25 | AlmgrenChrissTV | WaitThenDump | 13414 | 377.69 | 357.72 | 399.73 |
| above 1.25 | AlmgrenChrissTV | SignalRule | 13414 | 0.49 | 0.43 | 0.56 |
| above 1.25 | AlmgrenChrissTV | PPO | 13414 | 12.69 | 10.12 | 15.30 |
| above 1.25 | AlmgrenChriss | TWAP | 13414 | 23.85 | 20.81 | 27.31 |
| above 1.25 | AlmgrenChriss | DumpAtStart | 13414 | 215.40 | 209.86 | 221.35 |
| above 1.25 | AlmgrenChriss | WaitThenDump | 13414 | 377.19 | 357.27 | 399.14 |
| above 1.25 | AlmgrenChriss | SignalRule | 13414 | 0.00 | -0.00 | 0.00 |
| above 1.25 | AlmgrenChriss | AlmgrenChrissTV | 13414 | -0.49 | -0.56 | -0.43 |
| above 1.25 | AlmgrenChriss | PPO | 13414 | 12.20 | 9.64 | 14.76 |
| above 1.25 | TWAP | AlmgrenChriss | 13414 | -23.85 | -27.31 | -20.81 |
| above 1.25 | TWAP | DumpAtStart | 13414 | 191.54 | 188.16 | 194.94 |
| above 1.25 | TWAP | WaitThenDump | 13414 | 353.34 | 336.35 | 372.17 |
| above 1.25 | TWAP | SignalRule | 13414 | -23.85 | -27.31 | -20.81 |
| above 1.25 | TWAP | AlmgrenChrissTV | 13414 | -24.35 | -27.85 | -21.22 |
| above 1.25 | TWAP | PPO | 13414 | -11.66 | -14.24 | -9.30 |

SignalRule coefficient fitted on validation windows: beta = 0.0.
