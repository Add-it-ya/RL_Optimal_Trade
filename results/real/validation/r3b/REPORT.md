# Replay: `r3b`

- Data: binance_um (validation split), 21,838 windows scored as sells and as their mirror image (43,676 episodes per strategy).
- Market: normalised prices, deep book, imbalance `flow`, path `real`, impact x1.0.
- Store fingerprint `c195e18bb7bda7f9`, bins `5a3454c2edd2423b`.
- Windows in the split: 21,900; dropped by the data filters 62, for missing forecasts 0; kept 21,838.

`vs_AlmgrenChriss` is the mean paired gap in `objective_bps` (negative = cheaper). `ci_low`/`ci_high` is the across-seed 95% interval used for the simulator results (episode-level for baselines); `day_ci_low`/`day_ci_high` resamples calendar days and, for trained agents, training seeds too -- the interval to read on real data. `p_holm` is Holm-adjusted over the table.

| strategy | n_seeds | n_degenerate | J_bps | IS_bps | IS_std | IS_cvar95 | eff_steps | L1_vs_AC | vs_AlmgrenChriss | ci_low | ci_high | day_ci_low | day_ci_high | p_holm |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| SignalRule | — | — | 28.86 | 21.5 | 78.3 | 203.1 | 14.7 | 0.000 | -0.00 | -0.00 | -0.00 | -0.00 | -0.00 | 0.0028 |
| AlmgrenChriss | — | — | 28.86 | 21.5 | 78.3 | 203.1 | 14.7 | 0.000 | 0.00 | — | — | — | — | — |
| VecPPO@e2t_ic050 | 10 | 0 | 30.53 | 22.2 | 84.1 | 208.2 | 14.0 | 0.097 | 1.67 | 1.46 | 1.88 | 1.38 | 1.97 | 0.0028 |
| PPO@e2_ic050 | 10 | 0 | 30.64 | 22.3 | 84.3 | 211.0 | 14.0 | 0.105 | 1.78 | 1.45 | 2.12 | 1.41 | 2.17 | 0.0028 |
| DoubleDQN@e2_ic050 | 10 | 0 | 31.69 | 23.4 | 83.9 | 210.9 | 12.8 | 0.181 | 2.83 | 2.13 | 3.56 | 2.12 | 3.57 | 0.0028 |
| VecPPO@e2t_ic100 | 10 | 0 | 32.35 | 24.1 | 83.9 | 204.9 | 12.0 | 0.109 | 3.49 | 3.34 | 3.61 | 3.17 | 3.80 | 0.0028 |
| TWAP | — | — | 32.83 | 19.0 | 106.6 | 268.9 | 20.0 | 0.503 | 3.97 | 3.97 | 3.97 | 3.97 | 3.97 | 0.0028 |
| PPO@e2_ic100 | 10 | 0 | 33.07 | 24.3 | 86.7 | 211.4 | 11.9 | 0.130 | 4.21 | 3.90 | 4.50 | 3.79 | 4.64 | 0.0028 |

## Where the cost comes from

Mean per episode, bps: `timing_exo` is what the real path did to the schedule (no impact assumption); `perm_cost` and `market_impact` are the impact model's charges; `fee` the commission. They add up to the implementation shortfall.

| strategy | IS_bps | timing_exo_bps | perm_cost_bps | market_impact_bps | fee_bps | timing_vs_AlmgrenChriss | timing_ci_low | timing_ci_high |
|---|---|---|---|---|---|---|---|---|
| TWAP | 19.00 | 0.00 | 9.50 | 8.50 | 1.00 | 0.00 | 0.00 | 0.00 |
| AlmgrenChriss | 21.54 | 0.00 | 9.32 | 11.22 | 1.00 | — | — | — |
| SignalRule | 21.54 | 0.00 | 9.32 | 11.22 | 1.00 | 0.00 | 0.00 | 0.00 |
| VecPPO@e2t_ic050 | 22.20 | 0.09 | 9.28 | 11.83 | 1.00 | 0.09 | -0.10 | 0.28 |
| PPO@e2_ic050 | 22.26 | 0.09 | 9.28 | 11.90 | 1.00 | 0.09 | -0.08 | 0.25 |
| DoubleDQN@e2_ic050 | 23.44 | -0.03 | 9.18 | 13.29 | 1.00 | -0.03 | -0.24 | 0.15 |
| VecPPO@e2t_ic100 | 24.14 | 0.11 | 9.15 | 13.88 | 1.00 | 0.11 | -0.17 | 0.39 |
| PPO@e2_ic100 | 24.34 | 0.11 | 9.13 | 14.10 | 1.00 | 0.11 | -0.18 | 0.40 |

## Realised risk

- sd of IS: Almgren-Chriss 78.3, TWAP 106.6 bps; ratio 0.734 [0.724, 0.745] (simulator 0.73).
- TWAP's sd over the model's 99.4 bps: 1.072 [1.024, 1.121].
- Mean-variance objective of Almgren-Chriss minus TWAP's: -4.79 [-5.51, -4.10] bps.

## Value of the real signal (R3b)

`value` = J with the shuffled signal minus J with the real one, paired by window and direction against `r3b_shuffled` (positive = the real signal lowers the cost). Intervals resample days and training seeds.

| strategy | n_seeds | value | ci_low | ci_high | p_value |
|---|---|---|---|---|---|
| TWAP | — | 0.000 | 0.000 | 0.000 | 1.0 |
| AlmgrenChriss | — | 0.000 | -0.000 | 0.000 | 1.0 |
| SignalRule | — | 0.000 | -0.000 | 0.000 | 1.0 |
| DoubleDQN@e2_ic050 | 10 | 0.068 | -0.140 | 0.290 | 0.5 |
| PPO@e2_ic050 | 10 | -0.015 | -0.223 | 0.195 | 0.9 |
| PPO@e2_ic100 | 10 | -0.024 | -0.361 | 0.318 | 0.9 |
| VecPPO@e2t_ic050 | 10 | -0.048 | -0.247 | 0.155 | 0.6 |
| VecPPO@e2t_ic100 | 10 | -0.049 | -0.360 | 0.267 | 0.7 |

SignalRule coefficient fitted on validation windows: beta = 0.0.
