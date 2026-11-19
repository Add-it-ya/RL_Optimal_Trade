"""Forecasts on the bin table: correct where hand-checkable, and never looking ahead (F2)."""

import numpy as np
import pandas as pd
import pytest

from rl_execution.replay import forecasts as fc


def synthetic_bins(n_days=40, symbols=("AAA", "BBB"), sigma=0.004, seed=0, pattern=None):
    """Bins with i.i.d. normal returns (optionally an intraday variance pattern) and flow."""
    rng = np.random.default_rng(seed)
    n = n_days * 72
    frames = []
    for k, symbol in enumerate(symbols):
        b = np.arange(n) % 72
        scale = sigma * (np.sqrt(pattern[b]) if pattern is not None else 1.0)
        ret = rng.normal(0.0, 1.0, n) * scale
        price = 100.0 * np.exp(np.concatenate([[0.0], np.cumsum(ret[:-1])]))
        volume = rng.uniform(50, 150, n)
        frames.append(
            pd.DataFrame(
                {
                    "symbol": symbol,
                    "ts": pd.date_range("2022-01-01", periods=n, freq="20min", tz="UTC"),
                    "price": price,
                    "ret": ret,
                    "volume": volume,
                    "taker_buy_volume": volume * rng.uniform(0.3, 0.7, n),
                    "quote_volume": volume * price,
                    "n_trades": 10,
                    "n_missing": 0,
                    "bin_of_day": b,
                }
            )
        )
    return pd.concat(frames, ignore_index=True)


def test_flat_forecast_is_the_rms_of_the_previous_bins():
    bins = synthetic_bins(n_days=10, symbols=("AAA",))
    s = fc.sigma_flat(bins, lookback=504, min_history=216)
    assert s.iloc[:216].isna().all()  # too little history
    j = 600
    expected = np.sqrt(np.mean(bins["ret"].iloc[j - 504 : j] ** 2))
    assert s.iloc[j] == pytest.approx(expected, rel=1e-12)


def test_ewma_of_a_constant_return_is_that_return():
    bins = synthetic_bins(n_days=5, symbols=("AAA",)).assign(ret=0.003)
    s = fc.sigma_ewma(bins, half_life_bins=72)
    assert s.dropna().to_numpy() == pytest.approx(0.003, rel=1e-12)


def test_flow_imbalance_is_the_previous_bins_taker_balance():
    bins = synthetic_bins(n_days=4, symbols=("AAA",))
    q = fc.flow_imbalance(bins)
    assert np.isnan(q.iloc[0])
    b, v = bins["taker_buy_volume"].iloc[9], bins["volume"].iloc[9]
    assert q.iloc[10] == pytest.approx((2 * b - v) / v)
    bins.loc[20, "volume"] = 0.0
    assert np.isnan(fc.flow_imbalance(bins).iloc[21])  # nothing traded -> undefined


def test_standardise_uses_the_trailing_window():
    bins = synthetic_bins(n_days=10, symbols=("AAA",))
    q = fc.flow_imbalance(bins)
    z = fc.standardise(bins, q, lookback=300, min_history=100)
    j = 500
    window = q.iloc[j - 299 : j + 1]
    assert z.iloc[j] == pytest.approx((q.iloc[j] - window.mean()) / window.std(), rel=1e-10)


def test_the_seasonal_multiplier_recovers_an_intraday_pattern():
    pattern = 1.0 + 0.6 * np.cos(2 * np.pi * np.arange(72) / 72)  # mean exactly 1
    bins = synthetic_bins(n_days=40, symbols=("AAA",))
    sign = np.sign(bins["ret"].to_numpy())
    bins["ret"] = sign * 0.004 * np.sqrt(pattern[bins["bin_of_day"].to_numpy()])  # r^2 exact
    m = fc.seasonal_multiplier(bins, lookback_days=28)
    assert m.iloc[: 3 * 72].isna().all()  # under three days of history
    for day in (3, 10, 39):
        np.testing.assert_allclose(m.iloc[day * 72 : (day + 1) * 72], pattern, rtol=1e-12)
    clipped = fc.seasonal_multiplier(bins.assign(ret=bins["ret"] * 0 + 0.004), floor=0.25)
    assert clipped.dropna().to_numpy() == pytest.approx(1.0)
    spike = bins.copy()
    spike.loc[spike["bin_of_day"] == 0, "ret"] = 1.0  # one bin of the day is enormous
    assert fc.seasonal_multiplier(spike).dropna().max() == 4.0  # capped


def test_qlike_and_the_comparison_prefer_the_right_forecast():
    assert fc.qlike(np.array([0.1, 0.2]), np.array([0.1, 0.2])) == pytest.approx(
        1.0 + np.mean(np.log([0.01, 0.04]))
    )
    bins = synthetic_bins(n_days=30)
    right = pd.Series(0.004, index=bins.index)
    table = fc.qlike_comparison(
        bins, {"flat_7d": right, "too_high": right * 2.0}, n_boot=500
    ).set_index("forecast")
    assert table.loc["flat_7d", "vs_flat_7d"] == 0.0
    assert table.loc["too_high", "ci_low"] > 0  # clearly worse
    assert table.loc["flat_7d", "realised_over_forecast_var"] == pytest.approx(1.0, abs=0.05)
    ratios = fc.variance_ratio_by_symbol(bins, right)
    assert ratios["mean_r2_over_mean_s2"].to_numpy() == pytest.approx(1.0, abs=0.06)


def _all_forecasts(bins):
    q = fc.flow_imbalance(bins)
    out = {name: s for name, s in fc.volatility_candidates(bins).items()}
    out["seasonal"] = fc.seasonal_multiplier(bins)
    out["flow"] = q
    out["flow_z"] = fc.standardise(bins, q)
    return out


@pytest.mark.parametrize("j", [3 * 72 + 5, 20 * 72, 20 * 72 + 71, 35 * 72 + 30])
def test_f2_no_forecast_looks_ahead(j):
    """Changing every bin from j on must leave every value at bins <= j unchanged."""
    bins = synthetic_bins(n_days=40)
    base = _all_forecasts(bins)
    rng = np.random.default_rng(j)
    later = bins.index[(bins.index % (40 * 72)) >= j]  # bin j onward, in both symbols
    bins.loc[later, "ret"] = rng.normal(0, 0.05, len(later))
    bins.loc[later, "volume"] = rng.uniform(1, 1000, len(later))
    bins.loc[later, "taker_buy_volume"] = bins.loc[later, "volume"] * rng.uniform(0, 1, len(later))
    moved = _all_forecasts(bins)
    upto = bins.index[(bins.index % (40 * 72)) <= j]
    for name in base:
        np.testing.assert_array_equal(base[name][upto].to_numpy(), moved[name][upto].to_numpy())
    # and the change does show up after j (the test can fail)
    after = bins.index[(bins.index % (40 * 72)) == j + 1]
    assert not np.allclose(base["flat_7d"][after], moved["flat_7d"][after])
    assert not np.allclose(base["flow"][after], moved["flow"][after])


def test_symbols_do_not_leak_into_each_other():
    bins = synthetic_bins(n_days=12)
    base = _all_forecasts(bins)
    bins.loc[bins["symbol"] == "BBB", "ret"] *= 10
    moved = _all_forecasts(bins)
    a = bins["symbol"] == "AAA"
    for name in base:
        np.testing.assert_array_equal(base[name][a].to_numpy(), moved[name][a].to_numpy())
