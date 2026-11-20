# Replay: `r3b_shuffled`

- Data: binance_um (validation split), 21,838 windows scored as sells and as their mirror image (43,676 episodes per strategy).
- Market: normalised prices, deep book, imbalance `shuffled`, path `real`, impact x1.0.
- Store fingerprint `0a8dcf9a6fa387d0`, bins `5a3454c2edd2423b`.
- Windows in the split: 21,900; dropped by the data filters 62, for missing forecasts 0; kept 21,838.

`vs_AlmgrenChriss` is the mean paired gap in `objective_bps` (negative = cheaper). `ci_low`/`ci_high` is the across-seed 95% interval used for the simulator results (episode-level for baselines); `day_ci_low`/`day_ci_high` resamples calendar days and, for trained agents, training seeds too -- the interval to read on real data. `p_holm` is Holm-adjusted over the table.

| strategy | n_seeds | n_degenerate | J_bps | IS_bps | IS_std | IS_cvar95 | eff_steps | L1_vs_AC | vs_AlmgrenChriss | ci_low | ci_high | day_ci_low | day_ci_high | p_holm |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| SignalRule | — | — | 28.86 | 21.5 | 78.3 | 203.1 | 14.7 | 0.000 | -0.00 | -0.00 | -0.00 | -0.00 | -0.00 | 0.0028 |
| AlmgrenChriss | — | — | 28.86 | 21.5 | 78.3 | 203.1 | 14.7 | 0.000 | 0.00 | — | — | — | — | — |
| VecPPO@e2t_ic050 | 10 | 0 | 30.48 | 22.1 | 83.8 | 215.8 | 14.1 | 0.101 | 1.62 | 1.43 | 1.82 | 1.41 | 1.85 | 0.0028 |
| PPO@e2_ic050 | 10 | 0 | 30.62 | 22.2 | 83.9 | 218.4 | 14.0 | 0.108 | 1.76 | 1.42 | 2.11 | 1.40 | 2.14 | 0.0028 |
| DoubleDQN@e2_ic050 | 10 | 0 | 31.76 | 23.5 | 83.7 | 217.6 | 12.8 | 0.180 | 2.90 | 2.18 | 3.64 | 2.16 | 3.65 | 0.0028 |
| VecPPO@e2t_ic100 | 10 | 0 | 32.30 | 24.1 | 83.2 | 216.5 | 12.0 | 0.111 | 3.44 | 3.29 | 3.57 | 3.23 | 3.64 | 0.0028 |
| TWAP | — | — | 32.83 | 19.0 | 106.6 | 268.9 | 20.0 | 0.503 | 3.97 | 3.97 | 3.97 | 3.97 | 3.97 | 0.0028 |
| PPO@e2_ic100 | 10 | 0 | 33.04 | 24.3 | 85.9 | 223.5 | 11.9 | 0.137 | 4.18 | 3.89 | 4.46 | 3.85 | 4.50 | 0.0028 |

## Where the cost comes from

Mean per episode, bps: `timing_exo` is what the real path did to the schedule (no impact assumption); `perm_cost` and `market_impact` are the impact model's charges; `fee` the commission. They add up to the implementation shortfall.

| strategy | IS_bps | timing_exo_bps | perm_cost_bps | market_impact_bps | fee_bps | timing_vs_AlmgrenChriss | timing_ci_low | timing_ci_high |
|---|---|---|---|---|---|---|---|---|
| TWAP | 19.00 | 0.00 | 9.50 | 8.50 | 1.00 | 0.00 | 0.00 | 0.00 |
| AlmgrenChriss | 21.54 | 0.00 | 9.32 | 11.22 | 1.00 | — | — | — |
| SignalRule | 21.54 | 0.00 | 9.32 | 11.22 | 1.00 | 0.00 | 0.00 | 0.00 |
| VecPPO@e2t_ic050 | 22.15 | 0.06 | 9.28 | 11.81 | 1.00 | 0.06 | -0.05 | 0.16 |
| PPO@e2_ic050 | 22.24 | 0.05 | 9.28 | 11.91 | 1.00 | 0.05 | -0.05 | 0.16 |
| DoubleDQN@e2_ic050 | 23.51 | 0.02 | 9.18 | 13.30 | 1.00 | 0.02 | -0.12 | 0.15 |
| VecPPO@e2t_ic100 | 24.07 | 0.09 | 9.15 | 13.83 | 1.00 | 0.09 | -0.06 | 0.24 |
| PPO@e2_ic100 | 24.29 | 0.10 | 9.14 | 14.05 | 1.00 | 0.10 | -0.07 | 0.26 |

## Realised risk

- sd of IS: Almgren-Chriss 78.3, TWAP 106.6 bps; ratio 0.734 [0.724, 0.745] (simulator 0.73).
- TWAP's sd over the model's 99.4 bps: 1.072 [1.024, 1.121].
- Mean-variance objective of Almgren-Chriss minus TWAP's: -4.79 [-5.51, -4.10] bps.

SignalRule coefficient fitted on validation windows: beta = 0.0.
