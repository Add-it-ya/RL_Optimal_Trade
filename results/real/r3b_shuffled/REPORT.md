# Replay: `r3b_shuffled`

- Data: binance_um (test split), 30,110 windows scored as sells and as their mirror image (60,220 episodes per strategy).
- Market: normalised prices, deep book, imbalance `shuffled`, path `real`, impact x1.0.
- Store fingerprint `4709200d2215a1b2`, bins `40a10a86df4bd59a`.
- Windows in the split: 30,120; dropped by the data filters 10, for missing forecasts 0; kept 30,110.

`vs_AlmgrenChriss` is the mean paired gap in `objective_bps` (negative = cheaper). `ci_low`/`ci_high` is the across-seed 95% interval used for the simulator results (episode-level for baselines); `day_ci_low`/`day_ci_high` resamples calendar days and, for trained agents, training seeds too -- the interval to read on real data. `p_holm` is Holm-adjusted over the table.

| strategy | n_seeds | n_degenerate | J_bps | IS_bps | IS_std | IS_cvar95 | eff_steps | L1_vs_AC | vs_AlmgrenChriss | ci_low | ci_high | day_ci_low | day_ci_high | p_holm |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| SignalRule | — | — | 28.86 | 21.5 | 76.5 | 197.5 | 14.7 | 0.000 | -0.00 | -0.00 | -0.00 | -0.00 | -0.00 | 0.0028 |
| AlmgrenChriss | — | — | 28.86 | 21.5 | 76.5 | 197.5 | 14.7 | 0.000 | 0.00 | — | — | — | — | — |
| VecPPO@e2t_ic050 | 10 | 0 | 30.49 | 22.2 | 81.9 | 209.2 | 14.0 | 0.102 | 1.63 | 1.45 | 1.83 | 1.42 | 1.85 | 0.0028 |
| PPO@e2_ic050 | 10 | 0 | 30.64 | 22.3 | 81.9 | 211.7 | 14.0 | 0.107 | 1.78 | 1.43 | 2.13 | 1.41 | 2.16 | 0.0028 |
| DoubleDQN@e2_ic050 | 10 | 0 | 31.82 | 23.6 | 82.2 | 212.4 | 12.8 | 0.181 | 2.96 | 2.21 | 3.75 | 2.16 | 3.75 | 0.0028 |
| VecPPO@e2t_ic100 | 10 | 0 | 32.33 | 24.1 | 81.4 | 210.2 | 11.9 | 0.111 | 3.47 | 3.32 | 3.60 | 3.28 | 3.66 | 0.0028 |
| TWAP | — | — | 32.83 | 19.0 | 103.2 | 256.4 | 20.0 | 0.503 | 3.97 | 3.97 | 3.97 | 3.97 | 3.97 | 0.0028 |
| PPO@e2_ic100 | 10 | 0 | 33.08 | 24.4 | 83.9 | 216.5 | 11.8 | 0.135 | 4.22 | 3.92 | 4.49 | 3.89 | 4.52 | 0.0028 |

## Where the cost comes from

Mean per episode, bps: `timing_exo` is what the real path did to the schedule (no impact assumption); `perm_cost` and `market_impact` are the impact model's charges; `fee` the commission. They add up to the implementation shortfall.

| strategy | IS_bps | timing_exo_bps | perm_cost_bps | market_impact_bps | fee_bps | timing_vs_AlmgrenChriss | timing_ci_low | timing_ci_high |
|---|---|---|---|---|---|---|---|---|
| TWAP | 19.00 | 0.00 | 9.50 | 8.50 | 1.00 | 0.00 | 0.00 | 0.00 |
| AlmgrenChriss | 21.54 | 0.00 | 9.32 | 11.22 | 1.00 | — | — | — |
| SignalRule | 21.54 | 0.00 | 9.32 | 11.22 | 1.00 | -0.00 | -0.00 | 0.00 |
| VecPPO@e2t_ic050 | 22.16 | 0.05 | 9.28 | 11.83 | 1.00 | 0.05 | -0.04 | 0.14 |
| PPO@e2_ic050 | 22.26 | 0.05 | 9.27 | 11.94 | 1.00 | 0.05 | -0.05 | 0.14 |
| DoubleDQN@e2_ic050 | 23.56 | 0.07 | 9.18 | 13.31 | 1.00 | 0.07 | -0.03 | 0.18 |
| VecPPO@e2t_ic100 | 24.12 | 0.07 | 9.15 | 13.90 | 1.00 | 0.07 | -0.06 | 0.21 |
| PPO@e2_ic100 | 24.35 | 0.08 | 9.13 | 14.14 | 1.00 | 0.08 | -0.06 | 0.23 |

## Realised risk

- sd of IS: Almgren-Chriss 76.5, TWAP 103.2 bps; ratio 0.741 [0.732, 0.749] (simulator 0.73).
- TWAP's sd over the model's 99.4 bps: 1.038 [0.995, 1.084].
- Mean-variance objective of Almgren-Chriss minus TWAP's: -4.19 [-4.84, -3.60] bps.

SignalRule coefficient fitted on validation windows: beta = 0.0.
