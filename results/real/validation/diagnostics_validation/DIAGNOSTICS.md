# Data diagnostics: binance_um, validation split

- 21,838 windows; volatility forecast `ewma_1d`; store `fe875e0e4c1b6a0d`.
- Moves are each window's holding-step moves in units of the forecast volatility (normalised to 0.004 of the price), so a perfectly forecast Gaussian path has excess kurtosis 0, no autocorrelation, variance ratio 1 and realised/forecast 1.

## Real windows vs the simulator's

| data | excess_kurtosis | lag1_autocorr | lag1_autocorr_abs | variance_ratio | realised_over_forecast_var | share_beyond_4sd |
|---|---|---|---|---|---|---|
| real | 39.040 | -0.007 | 0.224 | 0.982 | 1.130 | 0.008 |
| simulator | 0.037 | -0.010 | -0.001 | 0.991 | 0.992 | 0.000 |

## The order-flow signal (R3a)

Pearson correlation of the imbalance feature at each decision time with the next step's move (the IC), with a 95% interval that resamples days. The simulator's default IC is 0.075 and the E2 sweep spans 0.025-0.20; its feature's persistence is 0.85. `same_bin_corr` is the flow of a bin against that same bin's move (order flow moving the price as it trades, not a forecast). `prev_move_ic` (context only, no policy sees it) is the IC of the previous step's move.

| group | n_steps | ic | ic_ci_low | ic_ci_high | same_bin_corr | persistence | feature_sd | share_clipped | prev_move_ic | prev_move_ic_ci_low | prev_move_ic_ci_high |
|---|---|---|---|---|---|---|---|---|---|---|---|
| all | 414922 | -0.0094 | -0.0147 | -0.0038 | 0.5 | 0.0164 | 0.7129 | 0.3 | -0.0071 | -0.0212 | 0.0076 |
| symbol=ADAUSDT | 41591 | -0.0116 | -0.0205 | -0.0030 | 0.5 | 0.0435 | 0.7062 | 0.3 | -0.0164 | -0.0334 | 0.0007 |
| symbol=AVAXUSDT | 41591 | -0.0090 | -0.0183 | 0.0001 | 0.5 | 0.0512 | 0.7099 | 0.3 | 0.0022 | -0.0211 | 0.0263 |
| symbol=BNBUSDT | 41591 | -0.0156 | -0.0255 | -0.0060 | 0.5 | 0.0330 | 0.7136 | 0.3 | -0.0076 | -0.0282 | 0.0135 |
| symbol=BTCUSDT | 41572 | -0.0064 | -0.0157 | 0.0029 | 0.6 | -0.0383 | 0.7289 | 0.3 | -0.0000 | -0.0201 | 0.0186 |
| symbol=DOGEUSDT | 41591 | -0.0133 | -0.0234 | -0.0039 | 0.4 | 0.0051 | 0.7065 | 0.3 | -0.0119 | -0.0472 | 0.0298 |
| symbol=ETHUSDT | 41591 | -0.0064 | -0.0156 | 0.0028 | 0.6 | -0.0176 | 0.7231 | 0.3 | -0.0023 | -0.0210 | 0.0170 |
| symbol=LINKUSDT | 41591 | -0.0073 | -0.0173 | 0.0022 | 0.5 | 0.0076 | 0.7085 | 0.3 | -0.0023 | -0.0185 | 0.0132 |
| symbol=LTCUSDT | 41268 | -0.0079 | -0.0177 | 0.0015 | 0.5 | 0.0195 | 0.7107 | 0.3 | 0.0018 | -0.0204 | 0.0231 |
| symbol=SOLUSDT | 41268 | -0.0056 | -0.0153 | 0.0038 | 0.6 | 0.0328 | 0.7132 | 0.3 | -0.0124 | -0.0299 | 0.0047 |
| symbol=XRPUSDT | 41268 | -0.0109 | -0.0200 | -0.0019 | 0.5 | 0.0317 | 0.7084 | 0.3 | -0.0210 | -0.0402 | -0.0027 |
| year=2022 | 206891 | -0.0073 | -0.0144 | 0.0006 | 0.5 | 0.0056 | 0.7171 | 0.3 | -0.0031 | -0.0213 | 0.0149 |
| year=2023 | 208031 | -0.0113 | -0.0197 | -0.0032 | 0.5 | 0.0272 | 0.7087 | 0.3 | -0.0107 | -0.0330 | 0.0110 |

## Volatility by time of day

Mean squared 20-minute return relative to the day's mean, averaged over each window's eight hours: 00:00-08:00 UTC 0.89, 08:00-16:00 1.05, 16:00-24:00 1.06.

## Volatility forecasts (QLIKE, lower is better)

| forecast | n_bins | qlike | vs_flat_7d | ci_low | ci_high | realised_over_forecast_var |
|---|---|---|---|---|---|---|
| flat_7d | 524514 | -9.8093 | 0.0000 | 0.0000 | 0.0000 | 0.9997 |
| ewma_1d | 524514 | -9.9039 | -0.0946 | -0.1283 | -0.0690 | 0.9992 |
| ewma_2d | 524514 | -9.8755 | -0.0663 | -0.0896 | -0.0491 | 0.9992 |
| ewma_4d | 524514 | -9.8358 | -0.0266 | -0.0478 | -0.0107 | 0.9989 |

## How big the simulated order is

By Almgren et al. (2005), a TWAP slice's temporary impact (7.5 bps at 179 bps of horizon volatility) implies a participation of 13% of volume, and the total permanent impact (20 bps) 9.5-11.3% (turnover 0.5-1% a day): roughly a tenth of the market's volume over the window. In money, per symbol:

| symbol | median_window_value_usd | order_usd_at_10pct | p10_order_usd | p90_order_usd |
|---|---|---|---|---|
| ADAUSDT | 80265380 | 8026538 | 2916382 | 20611383 |
| AVAXUSDT | 67194513 | 6719451 | 1949293 | 22949154 |
| BNBUSDT | 102391510 | 10239151 | 4102351 | 23235345 |
| BTCUSDT | 2765560612 | 276556061 | 109466481 | 618502176 |
| DOGEUSDT | 89463180 | 8946318 | 3506960 | 31121317 |
| ETHUSDT | 1480049707 | 148004971 | 60450914 | 336567035 |
| LINKUSDT | 63059469 | 6305947 | 2900260 | 16324250 |
| LTCUSDT | 61761563 | 6176156 | 2931259 | 16904131 |
| SOLUSDT | 205792552 | 20579255 | 7724589 | 55170657 |
| XRPUSDT | 130772986 | 13077299 | 6036086 | 38635309 |
