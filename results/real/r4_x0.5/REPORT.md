# Replay: `r4_x0.5`

- Data: binance_um (test split), 30,110 windows scored as sells and as their mirror image (60,220 episodes per strategy).
- Market: normalised prices, deep book, imbalance `flow`, path `real`, impact x0.5.
- Store fingerprint `319d693f65ae6958`, bins `40a10a86df4bd59a`.
- Windows in the split: 30,120; dropped by the data filters 10, for missing forecasts 0; kept 30,110.

`vs_AlmgrenChriss` is the mean paired gap in `objective_bps` (negative = cheaper). `ci_low`/`ci_high` is the across-seed 95% interval used for the simulator results (episode-level for baselines); `day_ci_low`/`day_ci_high` resamples calendar days and, for trained agents, training seeds too -- the interval to read on real data. `p_holm` is Holm-adjusted over the table.

| strategy | n_seeds | n_degenerate | J_bps | IS_bps | IS_std | IS_cvar95 | eff_steps | L1_vs_AC | vs_AlmgrenChriss | ci_low | ci_high | day_ci_low | day_ci_high | p_holm |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| AlmgrenChriss | — | — | 18.52 | 13.4 | 64.8 | 162.4 | 11.1 | 0.000 | 0.00 | — | — | — | — | — |
| SignalRule | — | — | 18.52 | 13.4 | 64.8 | 162.4 | 11.1 | 0.000 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.002 |
| VecPPO | 10 | 0 | 19.22 | 11.7 | 78.1 | 192.9 | 14.9 | 0.255 | 0.70 | 0.62 | 0.80 | 0.61 | 0.80 | 0.002 |
| TWAP | — | — | 24.33 | 10.5 | 103.2 | 247.9 | 20.0 | 0.732 | 5.82 | 5.82 | 5.82 | 5.82 | 5.82 | 0.002 |
| DumpAtStart | — | — | 79.42 | 79.4 | 0.7 | 80.6 | 1.0 | 1.672 | 60.91 | 60.91 | 60.91 | 60.91 | 60.91 | 0.002 |
| WaitThenDump | — | — | 121.98 | 79.4 | 179.2 | 490.2 | 1.0 | 1.980 | 103.46 | 103.46 | 103.47 | 103.46 | 103.47 | 0.002 |

## Where the cost comes from

Mean per episode, bps: `timing_exo` is what the real path did to the schedule (no impact assumption); `perm_cost` and `market_impact` are the impact model's charges; `fee` the commission. They add up to the implementation shortfall.

| strategy | IS_bps | timing_exo_bps | perm_cost_bps | market_impact_bps | fee_bps | timing_vs_AlmgrenChriss | timing_ci_low | timing_ci_high |
|---|---|---|---|---|---|---|---|---|
| TWAP | 10.50 | 0.00 | 4.75 | 4.75 | 1.00 | 0.00 | 0.00 | 0.00 |
| VecPPO | 11.71 | -0.00 | 4.66 | 6.05 | 1.00 | -0.00 | -0.03 | 0.02 |
| SignalRule | 13.36 | 0.00 | 4.55 | 7.81 | 1.00 | 0.00 | 0.00 | 0.00 |
| AlmgrenChriss | 13.36 | 0.00 | 4.55 | 7.81 | 1.00 | — | — | — |
| WaitThenDump | 79.42 | 0.00 | 0.00 | 78.43 | 0.99 | 0.00 | 0.00 | 0.00 |
| DumpAtStart | 79.42 | 0.00 | 0.00 | 78.43 | 0.99 | 0.00 | 0.00 | 0.00 |

## Realised risk

- sd of IS: Almgren-Chriss 64.8, TWAP 103.2 bps; ratio 0.628 [0.617, 0.639] (simulator 0.73).
- TWAP's sd over the model's 99.4 bps: 1.038 [0.995, 1.084].
- Mean-variance objective of Almgren-Chriss minus TWAP's: -6.17 [-7.05, -5.39] bps.

SignalRule coefficient fitted on validation windows: beta = 0.0.
