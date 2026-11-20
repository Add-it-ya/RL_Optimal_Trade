# Replay: `r4_x0.5`

- Data: binance_um (validation split), 21,838 windows scored as sells and as their mirror image (43,676 episodes per strategy).
- Market: normalised prices, deep book, imbalance `flow`, path `real`, impact x0.5.
- Store fingerprint `57a7c79573f7274a`, bins `5a3454c2edd2423b`.
- Windows in the split: 21,900; dropped by the data filters 62, for missing forecasts 0; kept 21,838.

`vs_AlmgrenChriss` is the mean paired gap in `objective_bps` (negative = cheaper). `ci_low`/`ci_high` is the across-seed 95% interval used for the simulator results (episode-level for baselines); `day_ci_low`/`day_ci_high` resamples calendar days and, for trained agents, training seeds too -- the interval to read on real data. `p_holm` is Holm-adjusted over the table.

| strategy | n_seeds | n_degenerate | J_bps | IS_bps | IS_std | IS_cvar95 | eff_steps | L1_vs_AC | vs_AlmgrenChriss | ci_low | ci_high | day_ci_low | day_ci_high | p_holm |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| AlmgrenChriss | — | — | 18.51 | 13.4 | 66.0 | 165.3 | 11.1 | 0.000 | 0.00 | — | — | — | — | — |
| SignalRule | — | — | 18.51 | 13.4 | 66.0 | 165.3 | 11.1 | 0.000 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.002 |
| VecPPO | 10 | 0 | 19.21 | 11.7 | 79.7 | 198.3 | 14.9 | 0.254 | 0.70 | 0.62 | 0.80 | 0.61 | 0.80 | 0.002 |
| TWAP | — | — | 24.33 | 10.5 | 106.6 | 260.4 | 20.0 | 0.732 | 5.82 | 5.82 | 5.82 | 5.82 | 5.82 | 0.002 |
| DumpAtStart | — | — | 79.42 | 79.4 | 0.7 | 80.6 | 1.0 | 1.672 | 60.90 | 60.90 | 60.91 | 60.90 | 60.91 | 0.002 |
| WaitThenDump | — | — | 121.98 | 79.4 | 183.7 | 511.9 | 1.0 | 1.980 | 103.46 | 103.46 | 103.47 | 103.46 | 103.47 | 0.002 |

## Where the cost comes from

Mean per episode, bps: `timing_exo` is what the real path did to the schedule (no impact assumption); `perm_cost` and `market_impact` are the impact model's charges; `fee` the commission. They add up to the implementation shortfall.

| strategy | IS_bps | timing_exo_bps | perm_cost_bps | market_impact_bps | fee_bps | timing_vs_AlmgrenChriss | timing_ci_low | timing_ci_high |
|---|---|---|---|---|---|---|---|---|
| TWAP | 10.50 | 0.00 | 4.75 | 4.75 | 1.00 | 0.00 | 0.00 | 0.00 |
| VecPPO | 11.71 | -0.00 | 4.66 | 6.05 | 1.00 | -0.00 | -0.03 | 0.02 |
| SignalRule | 13.36 | 0.00 | 4.55 | 7.81 | 1.00 | 0.00 | 0.00 | 0.00 |
| AlmgrenChriss | 13.36 | 0.00 | 4.55 | 7.81 | 1.00 | — | — | — |
| DumpAtStart | 79.42 | 0.00 | 0.00 | 78.43 | 0.99 | 0.00 | 0.00 | 0.00 |
| WaitThenDump | 79.42 | 0.00 | 0.00 | 78.43 | 0.99 | 0.00 | 0.00 | 0.00 |

## Realised risk

- sd of IS: Almgren-Chriss 66.0, TWAP 106.6 bps; ratio 0.619 [0.606, 0.633] (simulator 0.73).
- TWAP's sd over the model's 99.4 bps: 1.072 [1.024, 1.121].
- Mean-variance objective of Almgren-Chriss minus TWAP's: -6.95 [-7.89, -6.03] bps.

SignalRule coefficient fitted on validation windows: beta = 0.0.
