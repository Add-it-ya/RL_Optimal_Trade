# Replay: `r1`

- Data: binance_um (test split), 30,110 windows scored as sells and as their mirror image (60,220 episodes per strategy).
- Market: normalised prices, deep book, imbalance `flow`, path `real`, impact x1.0.
- Store fingerprint `a446caf65b4cb70c`, bins `40a10a86df4bd59a`.
- Windows in the split: 30,120; dropped by the data filters 10, for missing forecasts 0; kept 30,110.

`vs_AlmgrenChriss` is the mean paired gap in `objective_bps` (negative = cheaper). `ci_low`/`ci_high` is the across-seed 95% interval used for the simulator results (episode-level for baselines); `day_ci_low`/`day_ci_high` resamples calendar days and, for trained agents, training seeds too -- the interval to read on real data. `p_holm` is Holm-adjusted over the table.

| strategy | n_seeds | n_degenerate | J_bps | IS_bps | IS_std | IS_cvar95 | eff_steps | L1_vs_AC | vs_AlmgrenChriss | ci_low | ci_high | day_ci_low | day_ci_high | p_holm |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| SignalRule | — | — | 28.86 | 21.5 | 76.5 | 197.5 | 14.7 | 0.000 | -0.00 | -0.00 | -0.00 | -0.00 | -0.00 | 0.0032 |
| AlmgrenChriss | — | — | 28.86 | 21.5 | 76.5 | 197.5 | 14.7 | 0.000 | 0.00 | — | — | — | — | — |
| VecPPO@e1t_C | 10 | 0 | 28.92 | 21.4 | 78.1 | 202.5 | 14.9 | 0.036 | 0.06 | 0.04 | 0.09 | 0.03 | 0.10 | 0.0032 |
| PPO@e1b_5m | 10 | 0 | 29.08 | 21.2 | 79.7 | 207.9 | 15.2 | 0.061 | 0.22 | 0.12 | 0.34 | 0.10 | 0.35 | 0.0032 |
| PPO@e1 | 10 | 0 | 29.33 | 20.7 | 82.8 | 214.3 | 16.2 | 0.122 | 0.47 | 0.25 | 0.76 | 0.25 | 0.76 | 0.0032 |
| DoubleDQN@e1 | 10 | 0 | 30.50 | 22.7 | 79.9 | 208.6 | 13.6 | 0.205 | 1.64 | 1.47 | 1.81 | 1.45 | 1.82 | 0.0032 |
| TWAP | — | — | 32.83 | 19.0 | 103.2 | 256.4 | 20.0 | 0.503 | 3.97 | 3.97 | 3.97 | 3.97 | 3.97 | 0.0032 |
| DumpAtStart | — | — | 154.42 | 154.4 | 0.7 | 155.5 | 1.0 | 1.759 | 125.56 | 125.55 | 125.56 | 125.55 | 125.56 | 0.0032 |
| WaitThenDump | — | — | 196.97 | 154.4 | 179.2 | 565.2 | 1.0 | 1.959 | 168.11 | 168.11 | 168.11 | 168.11 | 168.11 | 0.0032 |

## Where the cost comes from

Mean per episode, bps: `timing_exo` is what the real path did to the schedule (no impact assumption); `perm_cost` and `market_impact` are the impact model's charges; `fee` the commission. They add up to the implementation shortfall.

| strategy | IS_bps | timing_exo_bps | perm_cost_bps | market_impact_bps | fee_bps | timing_vs_AlmgrenChriss | timing_ci_low | timing_ci_high |
|---|---|---|---|---|---|---|---|---|
| TWAP | 19.00 | 0.00 | 9.50 | 8.50 | 1.00 | 0.00 | 0.00 | 0.00 |
| PPO@e1 | 20.75 | -0.01 | 9.37 | 10.39 | 1.00 | -0.01 | -0.08 | 0.05 |
| PPO@e1b_5m | 21.22 | -0.01 | 9.34 | 10.89 | 1.00 | -0.01 | -0.08 | 0.05 |
| VecPPO@e1t_C | 21.41 | -0.00 | 9.33 | 11.09 | 1.00 | -0.00 | -0.03 | 0.02 |
| AlmgrenChriss | 21.54 | 0.00 | 9.32 | 11.22 | 1.00 | — | — | — |
| SignalRule | 21.54 | 0.00 | 9.32 | 11.22 | 1.00 | -0.00 | -0.00 | 0.00 |
| DoubleDQN@e1 | 22.65 | -0.01 | 9.24 | 12.43 | 1.00 | -0.01 | -0.10 | 0.06 |
| WaitThenDump | 154.41 | 0.00 | 0.00 | 153.43 | 0.98 | 0.00 | 0.00 | 0.00 |
| DumpAtStart | 154.42 | 0.00 | 0.00 | 153.43 | 0.98 | 0.00 | 0.00 | 0.00 |

## Realised risk

- sd of IS: Almgren-Chriss 76.5, TWAP 103.2 bps; ratio 0.741 [0.732, 0.749] (simulator 0.73).
- TWAP's sd over the model's 99.4 bps: 1.038 [0.995, 1.084].
- Mean-variance objective of Almgren-Chriss minus TWAP's: -4.19 [-4.84, -3.60] bps.

## Pre-registered reading rules

P1-P5 of `docs/prereg/real_data_replay.md`, evaluated mechanically. Intervals resample days and training seeds; `p_value` is the equivalence p-value for P1 and the two-sided p-value of 'no difference' otherwise; `p_holm` adjusts the headline policy's P1, P4 and P5 together (VecPPO@e1t_C).

| family | rule | statistic | value | ci_low | ci_high | p_value | verdict | p_holm |
|---|---|---|---|---|---|---|---|---|
| VecPPO@e1t_C | P1 | gap to AlmgrenChriss in J (bps) | 0.062 | 0.027 | 0.100 | 0.000 | transfers | 0.001 |
| VecPPO@e1t_C | P1b | shift: real gap - simulator gap (e1t_C) (bps) | -0.023 | -0.058 | 0.019 | 0.229 | not flagged | — |
| VecPPO@e1t_C | P2 | median-seed L1 to AlmgrenChriss (degenerate seeds: 0) | 0.036 | — | — | — | pass | — |
| VecPPO@e1t_C | P5 | timing cost minus AlmgrenChriss's (bps) | -0.004 | -0.034 | 0.022 | 0.776 | covers 0 | 0.776 |
| PPO@e1b_5m | P1 | gap to AlmgrenChriss in J (bps) | 0.223 | 0.102 | 0.349 | 0.000 | transfers | — |
| PPO@e1b_5m | P1b | shift: real gap - simulator gap (e1b_5m_10seed) (bps) | 0.022 | -0.049 | 0.118 | 0.630 | not flagged | — |
| PPO@e1b_5m | P2 | median-seed L1 to AlmgrenChriss (degenerate seeds: 0) | 0.061 | — | — | — | pass | — |
| PPO@e1b_5m | P5 | timing cost minus AlmgrenChriss's (bps) | -0.010 | -0.082 | 0.051 | 0.737 | covers 0 | — |
| PPO@e1 | P1 | gap to AlmgrenChriss in J (bps) | 0.472 | 0.247 | 0.762 | 0.805 | inconclusive | — |
| PPO@e1 | P1b | shift: real gap - simulator gap (e1) (bps) | 0.004 | -0.068 | 0.095 | 0.988 | not flagged | — |
| PPO@e1 | P2 | median-seed L1 to AlmgrenChriss (degenerate seeds: 0) | 0.122 | — | — | — | fail | — |
| PPO@e1 | P5 | timing cost minus AlmgrenChriss's (bps) | -0.011 | -0.083 | 0.049 | 0.682 | covers 0 | — |
| DoubleDQN@e1 | P1 | gap to AlmgrenChriss in J (bps) | 1.643 | 1.446 | 1.818 | 1.000 | does not transfer | — |
| DoubleDQN@e1 | P1b | shift: real gap - simulator gap (e1) (bps) | -0.091 | -0.252 | 0.064 | 0.256 | not flagged | — |
| DoubleDQN@e1 | P2 | median-seed L1 to AlmgrenChriss (degenerate seeds: 0) | 0.205 | — | — | — | fail | — |
| DoubleDQN@e1 | P5 | timing cost minus AlmgrenChriss's (bps) | -0.012 | -0.098 | 0.062 | 0.778 | covers 0 | — |
| baselines | P3a | sd(IS) AlmgrenChriss / TWAP | 0.741 | 0.732 | 0.749 | — | risk reduction holds | — |
| baselines | P3b | sd(IS of TWAP) / the model's 99.4 bps | 1.038 | 0.995 | 1.084 | — | risk scale stable | — |
| baselines | P4 | mean + lambda var of IS: AlmgrenChriss - TWAP (bps) | -4.188 | -4.844 | -3.601 | 0.000 | negative (AlmgrenChriss better, as expected) | 0.001 |

SignalRule coefficient fitted on validation windows: beta = 0.0.
