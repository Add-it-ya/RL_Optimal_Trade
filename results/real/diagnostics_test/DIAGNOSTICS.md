# Data diagnostics: binance_um, test split

- 30,110 windows; volatility forecast `ewma_1d`; store `a446caf65b4cb70c`.
- Moves are each window's holding-step moves in units of the forecast volatility (normalised to 0.004 of the price), so a perfectly forecast Gaussian path has excess kurtosis 0, no autocorrelation, variance ratio 1 and realised/forecast 1.

## Real windows vs the simulator's

| data | excess_kurtosis | lag1_autocorr | lag1_autocorr_abs | variance_ratio | realised_over_forecast_var | share_beyond_4sd |
|---|---|---|---|---|---|---|
| real | 760.553 | -0.037 | 0.291 | 0.861 | 1.226 | 0.006 |
| simulator | 0.037 | -0.010 | -0.001 | 0.991 | 0.992 | 0.000 |

## The order-flow signal (R3a)

Pearson correlation of the imbalance feature at each decision time with the next step's move (the IC), with a 95% interval that resamples days. The simulator's default IC is 0.075 and the E2 sweep spans 0.025-0.20; its feature's persistence is 0.85. `same_bin_corr` is the flow of a bin against that same bin's move (order flow moving the price as it trades, not a forecast). `prev_move_ic` (context only, no policy sees it) is the IC of the previous step's move.

| group | n_steps | ic | ic_ci_low | ic_ci_high | same_bin_corr | persistence | feature_sd | share_clipped | prev_move_ic | prev_move_ic_ci_low | prev_move_ic_ci_high |
|---|---|---|---|---|---|---|---|---|---|---|---|
| all | 572090 | -0.0072 | -0.0116 | -0.0028 | 0.5 | 0.0385 | 0.7191 | 0.3 | -0.0365 | -0.0647 | -0.0120 |
| symbol=ADAUSDT | 57209 | -0.0121 | -0.0207 | -0.0041 | 0.4 | 0.0482 | 0.7141 | 0.3 | -0.0469 | -0.0675 | -0.0212 |
| symbol=AVAXUSDT | 57209 | 0.0032 | -0.0041 | 0.0101 | 0.5 | 0.0584 | 0.7215 | 0.3 | -0.0680 | -0.1355 | 0.0020 |
| symbol=BNBUSDT | 57209 | -0.0075 | -0.0151 | 0.0001 | 0.5 | 0.0265 | 0.7199 | 0.3 | -0.0341 | -0.0643 | -0.0104 |
| symbol=BTCUSDT | 57209 | -0.0135 | -0.0211 | -0.0059 | 0.6 | 0.0203 | 0.7251 | 0.3 | -0.0221 | -0.0443 | -0.0023 |
| symbol=DOGEUSDT | 57209 | -0.0003 | -0.0075 | 0.0065 | 0.5 | 0.0446 | 0.7135 | 0.3 | -0.0456 | -0.0855 | -0.0097 |
| symbol=ETHUSDT | 57209 | -0.0083 | -0.0155 | -0.0002 | 0.6 | -0.0015 | 0.7257 | 0.3 | -0.0002 | -0.0138 | 0.0124 |
| symbol=LINKUSDT | 57209 | -0.0132 | -0.0210 | -0.0057 | 0.5 | 0.0655 | 0.7159 | 0.3 | -0.0278 | -0.0484 | -0.0061 |
| symbol=LTCUSDT | 57209 | -0.0065 | -0.0137 | 0.0008 | 0.4 | 0.0454 | 0.7151 | 0.3 | -0.0403 | -0.0553 | -0.0249 |
| symbol=SOLUSDT | 57209 | -0.0102 | -0.0182 | -0.0029 | 0.6 | 0.0372 | 0.7254 | 0.3 | -0.0270 | -0.0477 | -0.0077 |
| symbol=XRPUSDT | 57209 | -0.0049 | -0.0130 | 0.0024 | 0.4 | 0.0418 | 0.7145 | 0.3 | -0.0403 | -0.0589 | -0.0164 |
| year=2024 | 208430 | -0.0078 | -0.0155 | -0.0003 | 0.5 | 0.0154 | 0.7156 | 0.3 | -0.0143 | -0.0316 | 0.0016 |
| year=2025 | 208050 | -0.0018 | -0.0095 | 0.0049 | 0.5 | 0.0469 | 0.7207 | 0.3 | -0.0538 | -0.0957 | 0.0008 |
| year=2026 | 155610 | -0.0146 | -0.0233 | -0.0067 | 0.5 | 0.0577 | 0.7217 | 0.3 | -0.0379 | -0.0589 | -0.0171 |

## Volatility by time of day

Mean squared 20-minute return relative to the day's mean, averaged over each window's eight hours: 00:00-08:00 UTC 0.75, 08:00-16:00 0.89, 16:00-24:00 1.36.

## Volatility forecasts (QLIKE, lower is better)

| forecast | n_bins | qlike | vs_flat_7d | ci_low | ci_high | realised_over_forecast_var |
|---|---|---|---|---|---|---|
| flat_7d | 722880 | -9.7311 | 0.0000 | 0.0000 | 0.0000 | 0.9996 |
| ewma_1d | 722880 | -9.9184 | -0.1872 | -0.3994 | -0.0785 | 1.0001 |
| ewma_2d | 722880 | -9.8450 | -0.1139 | -0.2493 | -0.0440 | 0.9999 |
| ewma_4d | 722880 | -9.7625 | -0.0313 | -0.0835 | -0.0026 | 0.9992 |

## How big the simulated order is

By Almgren et al. (2005), a TWAP slice's temporary impact (7.5 bps at 179 bps of horizon volatility) implies a participation of 13% of volume, and the total permanent impact (20 bps) 9.5-11.3% (turnover 0.5-1% a day): roughly a tenth of the market's volume over the window. In money, per symbol:

| symbol | median_window_value_usd | order_usd_at_10pct | p10_order_usd | p90_order_usd |
|---|---|---|---|---|
| ADAUSDT | 69670281 | 6967028 | 2902980 | 23046651 |
| AVAXUSDT | 61129872 | 6112987 | 2295892 | 15733727 |
| BNBUSDT | 108387228 | 10838723 | 4864725 | 30792514 |
| BTCUSDT | 3469462149 | 346946215 | 138946041 | 795473844 |
| DOGEUSDT | 195779448 | 19577945 | 6269040 | 69980404 |
| ETHUSDT | 2444805000 | 244480500 | 101260056 | 598745597 |
| LINKUSDT | 56667745 | 5666774 | 2268246 | 16940726 |
| LTCUSDT | 38516623 | 3851662 | 1315255 | 14675436 |
| SOLUSDT | 694991304 | 69499130 | 31686265 | 158603512 |
| XRPUSDT | 237668556 | 23766856 | 7302743 | 84367817 |
