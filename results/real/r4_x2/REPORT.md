# Replay: `r4_x2`

- Data: binance_um (test split), 30,110 windows scored as sells and as their mirror image (60,220 episodes per strategy).
- Market: normalised prices, deep book, imbalance `flow`, path `real`, impact x2.0.
- Store fingerprint `79c49756b9fdd61c`, bins `40a10a86df4bd59a`.
- Windows in the split: 30,120; dropped by the data filters 10, for missing forecasts 0; kept 30,110.

`vs_AlmgrenChriss` is the mean paired gap in `objective_bps` (negative = cheaper). `ci_low`/`ci_high` is the across-seed 95% interval used for the simulator results (episode-level for baselines); `day_ci_low`/`day_ci_high` resamples calendar days and, for trained agents, training seeds too -- the interval to read on real data. `p_holm` is Holm-adjusted over the table.

| strategy | n_seeds | n_degenerate | J_bps | IS_bps | IS_std | IS_cvar95 | eff_steps | L1_vs_AC | vs_AlmgrenChriss | ci_low | ci_high | day_ci_low | day_ci_high | p_holm |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| AlmgrenChriss | — | — | 47.39 | 37.9 | 86.5 | 236.9 | 17.6 | 0.000 | 0.00 | — | — | — | — | — |
| SignalRule | — | — | 47.39 | 37.9 | 86.5 | 236.9 | 17.6 | 0.000 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.002 |
| VecPPO | 10 | 0 | 48.31 | 40.8 | 78.0 | 221.8 | 14.9 | 0.172 | 0.93 | 0.79 | 1.05 | 0.79 | 1.06 | 0.002 |
| TWAP | — | — | 49.83 | 36.0 | 103.2 | 273.4 | 20.0 | 0.311 | 2.44 | 2.44 | 2.44 | 2.44 | 2.44 | 0.002 |
| DumpAtStart | — | — | 304.40 | 304.4 | 0.7 | 305.5 | 1.0 | 1.819 | 257.01 | 257.01 | 257.01 | 257.01 | 257.01 | 0.002 |
| WaitThenDump | — | — | 346.96 | 304.4 | 179.2 | 715.2 | 1.0 | 1.938 | 299.57 | 299.57 | 299.57 | 299.57 | 299.57 | 0.002 |

## Where the cost comes from

Mean per episode, bps: `timing_exo` is what the real path did to the schedule (no impact assumption); `perm_cost` and `market_impact` are the impact model's charges; `fee` the commission. They add up to the implementation shortfall.

| strategy | IS_bps | timing_exo_bps | perm_cost_bps | market_impact_bps | fee_bps | timing_vs_AlmgrenChriss | timing_ci_low | timing_ci_high |
|---|---|---|---|---|---|---|---|---|
| TWAP | 36.00 | 0.00 | 19.00 | 16.00 | 1.00 | 0.00 | 0.00 | 0.00 |
| SignalRule | 37.88 | 0.00 | 18.87 | 18.02 | 1.00 | 0.00 | 0.00 | 0.00 |
| AlmgrenChriss | 37.88 | -0.00 | 18.87 | 18.02 | 1.00 | — | — | — |
| VecPPO | 40.79 | -0.01 | 18.66 | 21.14 | 1.00 | -0.01 | -0.04 | 0.02 |
| WaitThenDump | 304.40 | 0.00 | 0.00 | 303.43 | 0.97 | 0.00 | 0.00 | 0.00 |
| DumpAtStart | 304.40 | 0.00 | 0.00 | 303.43 | 0.97 | 0.00 | 0.00 | 0.00 |

## Realised risk

- sd of IS: Almgren-Chriss 86.5, TWAP 103.2 bps; ratio 0.838 [0.832, 0.843] (simulator 0.73).
- TWAP's sd over the model's 99.4 bps: 1.038 [0.995, 1.084].
- Mean-variance objective of Almgren-Chriss minus TWAP's: -2.56 [-3.00, -2.17] bps.

SignalRule coefficient fitted on validation windows: beta = 0.0.
