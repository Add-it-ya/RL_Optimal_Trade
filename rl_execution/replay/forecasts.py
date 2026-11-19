"""Ex-ante forecasts on the bin table: volatility, its intraday pattern, and order flow.

Every function takes the bin table of :mod:`rl_execution.replay.schema` (several symbols
allowed) and returns a series aligned with it, computed per symbol, in which **the value at
bin j uses only bins that ended at or before the start of bin j** -- what a decision at
``ts_j`` could know.  Rolling statistics are shifted by one bin after they are taken, and
:func:`flow_imbalance` is the flow of the bin that has just ended.

Volatility forecasts are of the standard deviation of one bin's log return:

* :func:`sigma_flat` -- root mean square of the last ``lookback`` returns (7 days = 504 bins);
* :func:`sigma_ewma` -- exponentially weighted mean of squared returns, half-life in bins.

They are compared by the QLIKE loss ``mean(r^2 / s^2 + ln s^2)`` of next-bin forecasts
(:func:`qlike`), which is robust to noise in the realised proxy ``r^2`` (Patton, 2011).
"""

from __future__ import annotations

from typing import Callable, Dict, Optional, Tuple

import numpy as np
import pandas as pd

from rl_execution.replay.schema import BIN_MINUTES, BINS_PER_DAY

#: Bins of history a forecast needs before it is reported (three days); fewer -> NaN.
MIN_HISTORY_BINS = 3 * BINS_PER_DAY
#: The flat estimator's window: seven days of bins.
FLAT_LOOKBACK = 7 * BINS_PER_DAY
#: Candidate EWMA half-lives, in days.
EWMA_HALF_LIVES_DAYS = (1.0, 2.0, 4.0)
#: Trailing window of the flow standardisation: 28 days of bins.
FLOW_LOOKBACK = 28 * BINS_PER_DAY


def _per_symbol(bins: pd.DataFrame, values: pd.Series, fn: Callable) -> pd.Series:
    """Apply ``fn`` to ``values`` within each symbol, keeping the table's row order."""
    out = values.groupby(bins["symbol"], sort=False).transform(fn)
    return out.astype(float)


def sigma_flat(
    bins: pd.DataFrame, lookback: int = FLAT_LOOKBACK, min_history: int = MIN_HISTORY_BINS
) -> pd.Series:
    """RMS of the last ``lookback`` bin returns before each bin (NaN with too little history)."""
    r2 = bins["ret"] ** 2

    def rms(x: pd.Series) -> pd.Series:
        return np.sqrt(x.rolling(lookback, min_periods=min_history).mean().shift(1))

    return _per_symbol(bins, r2, rms).rename("sigma_flat")


def sigma_ewma(
    bins: pd.DataFrame, half_life_bins: float, min_history: int = MIN_HISTORY_BINS
) -> pd.Series:
    """Square root of an EWMA of squared bin returns (missing returns are skipped)."""
    r2 = bins["ret"] ** 2

    def ewma(x: pd.Series) -> pd.Series:
        smooth = x.ewm(halflife=half_life_bins, ignore_na=True, min_periods=min_history).mean()
        return np.sqrt(smooth.shift(1))

    return _per_symbol(bins, r2, ewma).rename(f"sigma_ewma_{half_life_bins:g}")


def volatility_candidates(bins: pd.DataFrame) -> Dict[str, pd.Series]:
    """The four volatility forecasts compared on the validation split."""
    out = {"flat_7d": sigma_flat(bins)}
    for days in EWMA_HALF_LIVES_DAYS:
        out[f"ewma_{days:g}d"] = sigma_ewma(bins, days * BINS_PER_DAY)
    return out


def seasonal_multiplier(
    bins: pd.DataFrame,
    lookback_days: int = 28,
    floor: float = 0.25,
    cap: float = 4.0,
    min_days: int = 3,
) -> pd.Series:
    """Intraday volatility pattern: ``mean(r^2 | bin of day) / mean(r^2)``.

    Both means are taken over the ``lookback_days`` calendar days strictly before the bin's
    own day, so the multiplier is fixed for a whole day and uses no data from it.  Clipped
    to ``[floor, cap]``; NaN with fewer than ``min_days`` days of history.
    """
    out = pd.Series(np.nan, index=bins.index, name="seasonal")
    for _, grp in bins.groupby("symbol", sort=False):
        day = grp["ts"].dt.tz_convert(None).dt.floor("D")
        d_of = ((day - day.min()) // pd.Timedelta(days=1)).to_numpy().astype(np.int64)
        b_of = grp["bin_of_day"].to_numpy().astype(np.int64)
        r2 = (grp["ret"].to_numpy(dtype=float)) ** 2
        n_days, n_b = int(d_of.max()) + 1, int(b_of.max()) + 1
        ok = np.isfinite(r2)
        sums, counts = np.zeros((n_days, n_b)), np.zeros((n_days, n_b))
        np.add.at(sums, (d_of[ok], b_of[ok]), r2[ok])
        np.add.at(counts, (d_of[ok], b_of[ok]), 1.0)
        # cumulative sums with a leading zero row: cum[d] covers days strictly before d
        cum_s = np.vstack([np.zeros((1, n_b)), np.cumsum(sums, axis=0)])
        cum_c = np.vstack([np.zeros((1, n_b)), np.cumsum(counts, axis=0)])
        cum_days = np.concatenate([[0.0], np.cumsum(counts.sum(axis=1) > 0)])
        d = np.arange(n_days)
        lo = np.maximum(d - lookback_days, 0)
        win_s, win_c = cum_s[d] - cum_s[lo], cum_c[d] - cum_c[lo]
        with np.errstate(invalid="ignore", divide="ignore"):
            by_bin = np.where(win_c > 0, win_s / win_c, np.nan)
            total_c = win_c.sum(axis=1)
            overall = np.where(total_c > 0, win_s.sum(axis=1) / total_c, np.nan)
            mult = np.clip(by_bin / overall[:, None], floor, cap)
        mult[(cum_days[d] - cum_days[lo]) < min_days] = np.nan
        out.loc[grp.index] = mult[d_of, b_of]
    return out


def flow_imbalance(bins: pd.DataFrame) -> pd.Series:
    """Taker-flow imbalance ``(2B - V) / V`` of the bin that ended at each bin's start.

    ``B`` is the taker-buy volume and ``V`` the total, so +1 means every trade was an
    aggressive buy.  NaN when that bin traded nothing (or is the first one).
    """
    v = bins["volume"].astype(float)
    flow = (2.0 * bins["taker_buy_volume"] - v) / v.where(v > 0)
    return _per_symbol(bins, flow, lambda x: x.shift(1)).rename("flow")


def trailing_stats(
    bins: pd.DataFrame,
    series: pd.Series,
    lookback: int = FLOW_LOOKBACK,
    min_history: int = MIN_HISTORY_BINS,
) -> Tuple[pd.Series, pd.Series]:
    """Mean and sd of ``series`` over its last ``lookback`` values up to each bin.

    Meant for a series already known at each bin's start (such as :func:`flow_imbalance`),
    so the statistics at bin j still use only bins that ended by ``ts_j``.
    """
    mean = _per_symbol(bins, series, lambda x: x.rolling(lookback, min_periods=min_history).mean())
    sd = _per_symbol(bins, series, lambda x: x.rolling(lookback, min_periods=min_history).std())
    return mean.rename("flow_mean"), sd.rename("flow_sd")


def standardise(
    bins: pd.DataFrame,
    series: pd.Series,
    lookback: int = FLOW_LOOKBACK,
    min_history: int = MIN_HISTORY_BINS,
) -> pd.Series:
    """``(x_j - mean_j) / sd_j`` with the trailing statistics of :func:`trailing_stats`."""
    mean, sd = trailing_stats(bins, series, lookback, min_history)
    return ((series - mean) / sd.where(sd > 0)).rename("z")


def qlike(ret: np.ndarray, sigma: np.ndarray) -> float:
    """QLIKE loss ``mean(r^2 / s^2 + ln s^2)`` over bins where both are finite."""
    r, s = np.asarray(ret, dtype=float), np.asarray(sigma, dtype=float)
    ok = np.isfinite(r) & np.isfinite(s) & (s > 0)
    return float(np.mean(r[ok] ** 2 / s[ok] ** 2 + np.log(s[ok] ** 2)))


def qlike_comparison(
    bins: pd.DataFrame,
    candidates: Dict[str, pd.Series],
    mask: Optional[pd.Series] = None,
    reference: str = "flat_7d",
    n_boot: int = 2_000,
    rng: int = 0,
) -> pd.DataFrame:
    """QLIKE of each candidate on the rows of ``mask``, and its gap to ``reference``.

    The gap's 95% interval resamples calendar days (all symbols of a day together), since
    forecast errors are correlated across symbols and within a day.  Rows are compared on
    the bins where every candidate is defined.
    """
    mask = pd.Series(True, index=bins.index) if mask is None else mask
    ok = mask & np.isfinite(bins["ret"])
    for s in candidates.values():
        ok &= np.isfinite(s) & (s > 0)
    r2 = bins.loc[ok, "ret"].to_numpy() ** 2
    day = bins.loc[ok, "ts"].dt.floor("D")
    codes, uniques = pd.factorize(day)
    losses = {
        name: r2 / s[ok].to_numpy() ** 2 + np.log(s[ok].to_numpy() ** 2)
        for name, s in candidates.items()
    }
    counts = np.bincount(codes, minlength=len(uniques)).astype(float)
    gen = np.random.default_rng(rng)
    draws = gen.integers(0, len(uniques), size=(n_boot, len(uniques)))
    rows = []
    for name, loss in losses.items():
        gap = loss - losses[reference]
        day_sums = np.bincount(codes, weights=gap, minlength=len(uniques))
        boot = day_sums[draws].sum(axis=1) / counts[draws].sum(axis=1)
        realised = float(np.mean(r2))
        forecast = float(np.mean(candidates[name][ok].to_numpy() ** 2))
        rows.append(
            {
                "forecast": name,
                "n_bins": int(ok.sum()),
                "qlike": float(np.mean(loss)),
                f"vs_{reference}": float(np.mean(gap)),
                "ci_low": float(np.quantile(boot, 0.025)) if name != reference else 0.0,
                "ci_high": float(np.quantile(boot, 0.975)) if name != reference else 0.0,
                "realised_over_forecast_var": realised / forecast,
            }
        )
    return pd.DataFrame(rows)


def variance_ratio_by_symbol(
    bins: pd.DataFrame, sigma: pd.Series, mask: Optional[pd.Series] = None
) -> pd.DataFrame:
    """Per symbol: mean realised r^2 over mean forecast variance, and the mean of the ratio.

    The first should be close to 1 for a calibrated forecast; the second runs higher (by
    Jensen's inequality, a noisy forecast's ``E[r^2 / s^2]`` exceeds ``E[r^2] / E[s^2]``).
    """
    mask = pd.Series(True, index=bins.index) if mask is None else mask
    ok = mask & np.isfinite(bins["ret"]) & np.isfinite(sigma) & (sigma > 0)
    frame = pd.DataFrame(
        {"symbol": bins.loc[ok, "symbol"], "r2": bins.loc[ok, "ret"] ** 2, "s2": sigma[ok] ** 2}
    )
    rows = []
    for symbol, grp in frame.groupby("symbol", sort=False):
        rows.append(
            {
                "symbol": symbol,
                "n_bins": len(grp),
                "mean_r2_over_mean_s2": float(grp["r2"].mean() / grp["s2"].mean()),
                "mean_of_r2_over_s2": float((grp["r2"] / grp["s2"]).mean()),
            }
        )
    return pd.DataFrame(rows)


__all__ = [
    "BIN_MINUTES",
    "FLAT_LOOKBACK",
    "FLOW_LOOKBACK",
    "MIN_HISTORY_BINS",
    "sigma_flat",
    "sigma_ewma",
    "volatility_candidates",
    "seasonal_multiplier",
    "flow_imbalance",
    "trailing_stats",
    "standardise",
    "qlike",
    "qlike_comparison",
    "variance_ratio_by_symbol",
]
