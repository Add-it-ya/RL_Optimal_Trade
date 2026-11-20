# Replay: `r3b`

- Data: binance_um (test split), 30,110 windows scored as sells and as their mirror image (60,220 episodes per strategy).
- Market: normalised prices, deep book, imbalance `flow`, path `real`, impact x1.0.
- Store fingerprint `a446caf65b4cb70c`, bins `40a10a86df4bd59a`.
- Windows in the split: 30,120; dropped by the data filters 10, for missing forecasts 0; kept 30,110.

`vs_AlmgrenChriss` is the mean paired gap in `objective_bps` (negative = cheaper). `ci_low`/`ci_high` is the across-seed 95% interval used for the simulator results (episode-level for baselines); `day_ci_low`/`day_ci_high` resamples calendar days and, for trained agents, training seeds too -- the interval to read on real data. `p_holm` is Holm-adjusted over the table.

| strategy | n_seeds | n_degenerate | J_bps | IS_bps | IS_std | IS_cvar95 | eff_steps | L1_vs_AC | vs_AlmgrenChriss | ci_low | ci_high | day_ci_low | day_ci_high | p_holm |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| SignalRule | — | — | 28.86 | 21.5 | 76.5 | 197.5 | 14.7 | 0.000 | -0.00 | -0.00 | -0.00 | -0.00 | -0.00 | 0.0028 |
| AlmgrenChriss | — | — | 28.86 | 21.5 | 76.5 | 197.5 | 14.7 | 0.000 | 0.00 | — | — | — | — | — |
| VecPPO@e2t_ic050 | 10 | 0 | 30.57 | 22.2 | 82.2 | 202.9 | 14.0 | 0.097 | 1.71 | 1.51 | 1.93 | 1.45 | 2.00 | 0.0028 |
| PPO@e2_ic050 | 10 | 0 | 30.69 | 22.3 | 82.3 | 205.7 | 14.0 | 0.104 | 1.83 | 1.48 | 2.19 | 1.45 | 2.23 | 0.0028 |
| DoubleDQN@e2_ic050 | 10 | 0 | 31.81 | 23.6 | 82.4 | 206.8 | 12.8 | 0.180 | 2.95 | 2.20 | 3.74 | 2.15 | 3.75 | 0.0028 |
| VecPPO@e2t_ic100 | 10 | 0 | 32.46 | 24.3 | 82.0 | 200.6 | 11.9 | 0.109 | 3.60 | 3.45 | 3.72 | 3.32 | 3.89 | 0.0028 |
| TWAP | — | — | 32.83 | 19.0 | 103.2 | 256.4 | 20.0 | 0.503 | 3.97 | 3.97 | 3.97 | 3.97 | 3.97 | 0.0028 |
| PPO@e2_ic100 | 10 | 0 | 33.20 | 24.5 | 84.7 | 206.7 | 11.8 | 0.129 | 4.34 | 4.03 | 4.64 | 3.94 | 4.76 | 0.0028 |

## Where the cost comes from

Mean per episode, bps: `timing_exo` is what the real path did to the schedule (no impact assumption); `perm_cost` and `market_impact` are the impact model's charges; `fee` the commission. They add up to the implementation shortfall.

| strategy | IS_bps | timing_exo_bps | perm_cost_bps | market_impact_bps | fee_bps | timing_vs_AlmgrenChriss | timing_ci_low | timing_ci_high |
|---|---|---|---|---|---|---|---|---|
| TWAP | 19.00 | 0.00 | 9.50 | 8.50 | 1.00 | 0.00 | 0.00 | 0.00 |
| AlmgrenChriss | 21.54 | 0.00 | 9.32 | 11.22 | 1.00 | — | — | — |
| SignalRule | 21.54 | 0.00 | 9.32 | 11.22 | 1.00 | -0.00 | -0.00 | 0.00 |
| VecPPO@e2t_ic050 | 22.25 | 0.11 | 9.28 | 11.86 | 1.00 | 0.11 | -0.06 | 0.29 |
| PPO@e2_ic050 | 22.32 | 0.11 | 9.28 | 11.93 | 1.00 | 0.11 | -0.03 | 0.26 |
| DoubleDQN@e2_ic050 | 23.56 | 0.08 | 9.18 | 13.30 | 1.00 | 0.08 | -0.09 | 0.25 |
| VecPPO@e2t_ic100 | 24.26 | 0.17 | 9.14 | 13.95 | 1.00 | 0.17 | -0.07 | 0.42 |
| PPO@e2_ic100 | 24.51 | 0.19 | 9.13 | 14.19 | 1.00 | 0.19 | -0.07 | 0.45 |

## Realised risk

- sd of IS: Almgren-Chriss 76.5, TWAP 103.2 bps; ratio 0.741 [0.732, 0.749] (simulator 0.73).
- TWAP's sd over the model's 99.4 bps: 1.038 [0.995, 1.084].
- Mean-variance objective of Almgren-Chriss minus TWAP's: -4.19 [-4.84, -3.60] bps.

## Value of the real signal (R3b)

`value` = J with the shuffled signal minus J with the real one, paired by window and direction against `r3b_shuffled` (positive = the real signal lowers the cost). Intervals resample days and training seeds.

| strategy | n_seeds | value | ci_low | ci_high | p_value |
|---|---|---|---|---|---|
| TWAP | — | 0.000 | 0.000 | 0.000 | 1.0 |
| AlmgrenChriss | — | -0.000 | -0.000 | 0.000 | 1.0 |
| SignalRule | — | 0.000 | -0.000 | 0.000 | 1.0 |
| DoubleDQN@e2_ic050 | 10 | 0.007 | -0.184 | 0.204 | 0.9 |
| PPO@e2_ic050 | 10 | -0.052 | -0.242 | 0.141 | 0.6 |
| PPO@e2_ic100 | 10 | -0.126 | -0.441 | 0.187 | 0.4 |
| VecPPO@e2t_ic050 | 10 | -0.083 | -0.265 | 0.104 | 0.4 |
| VecPPO@e2t_ic100 | 10 | -0.126 | -0.409 | 0.163 | 0.4 |

SignalRule coefficient fitted on validation windows: beta = 0.0.
