"""How the real windows differ from the simulator's, and whether its signal exists (R3a).

Everything here describes the data as the policies see it -- the normalised windows of an
:class:`~rl_execution.replay.episodes.EpisodeStore` -- next to the same statistics on the
simulator's own windows, so each number has a reference:

* :func:`stylised_facts` -- tails, autocorrelation of moves and of their size, the variance
  ratio over a window, and realised over forecast variance;
* :func:`signal_ic` -- the information coefficient of the imbalance feature for the next
  step's move, pooled and by symbol and year, with day-clustered intervals; and the
  feature's own persistence (the simulator's is 0.85);
* :func:`intraday_profile` -- volatility by time of day;
* :func:`order_size` -- what the simulated order is in real money, per symbol (§3.8).
"""

from __future__ import annotations

from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from rl_execution.replay import stats as rs
from rl_execution.replay.episodes import EpisodeStore
from rl_execution.replay.impact import TRAINING_VOLATILITY


def step_moves(store: EpisodeStore, split: str, horizon: int = 20) -> np.ndarray:
    """``(windows, horizon - 1)`` moves of the holding steps, in units of 0.004 of 100."""
    mid = store.arrays(split)["mid"]
    return np.diff(mid[:, :horizon], axis=1) / 100.0 / TRAINING_VOLATILITY


def _lag1(x: np.ndarray) -> float:
    """Lag-1 autocorrelation within rows, pooled over rows (rows demeaned by the pool)."""
    a, b = x[:, :-1].ravel(), x[:, 1:].ravel()
    return float(np.corrcoef(a, b)[0, 1])


def stylised_facts(moves: np.ndarray) -> Dict[str, float]:
    """Summary statistics of normalised step moves (Gaussian i.i.d.: 0, 0, 0, 1, 1)."""
    flat = moves.ravel()
    sums = moves.sum(axis=1)
    k = moves.shape[1]
    centred = flat - flat.mean()
    return {
        "excess_kurtosis": float(np.mean(centred**4) / np.mean(centred**2) ** 2 - 3.0),
        "lag1_autocorr": _lag1(moves),
        "lag1_autocorr_abs": _lag1(np.abs(moves)),
        "variance_ratio": float(np.var(sums) / (k * np.var(flat))),
        "realised_over_forecast_var": float(np.mean(flat**2)),
        "share_beyond_4sd": float(np.mean(np.abs(flat) > 4.0)),
    }


def _corr_by_day(x: np.ndarray, y: np.ndarray, days: np.ndarray, n_boot: int, rng: int):
    """Pearson correlation and its day-bootstrap interval, from per-day sums."""
    codes, k = rs._codes(days)
    sums = [np.bincount(codes, weights=v, minlength=k) for v in (x, y, x * x, y * y, x * y)]
    n = np.bincount(codes, minlength=k).astype(float)

    def corr(w):
        tot = w @ n
        mx, my = (w @ sums[0]) / tot, (w @ sums[1]) / tot
        vx = (w @ sums[2]) / tot - mx**2
        vy = (w @ sums[3]) / tot - my**2
        cxy = (w @ sums[4]) / tot - mx * my
        return cxy / np.sqrt(vx * vy)

    point = float(corr(np.ones((1, k)))[0])
    draws = corr(rs._weights(np.random.default_rng(rng), k, n_boot))
    lo, hi = rs.percentile_ci(draws)
    return point, lo, hi


def signal_ic(
    store: EpisodeStore, split: str, horizon: int = 20, n_boot: int = 2_000
) -> pd.DataFrame:
    """R3a: IC of the imbalance feature at ``t_k`` for the move over ``[t_k, t_{k+1})``.

    Pooled, by symbol and by year, over the holding steps of every window (sell side; the
    mirror only flips both signs).  ``persistence`` is the feature's lag-1 autocorrelation
    from one decision time to the next.  ``same_bin_corr`` is the correlation of a bin's flow
    with that same bin's move (the flow seen at ``t_{k+1}`` with the move over
    ``[t_k, t_{k+1})``): order flow moves the price as it happens, which is not a forecast.
    Also, for context only (no policy sees it), the IC of the previous step's move.
    """
    frame = store.frame(split)
    full = store.arrays(split)["imbalance"]
    imb = full[:, : horizon - 1]
    own = full[:, 1:horizon]  # the flow of the bin each move happened in
    moves = step_moves(store, split, horizon)
    prev = np.concatenate([np.full((moves.shape[0], 1), np.nan), moves[:, :-1]], axis=1)
    rows_days = np.repeat(frame["date"].to_numpy(), horizon - 1)
    groups = [("all", np.ones(len(frame), dtype=bool))]
    groups += [
        (f"symbol={s}", (frame["symbol"] == s).to_numpy()) for s in sorted(frame["symbol"].unique())
    ]
    if "t0" in frame:  # real data: also by calendar year
        years = frame["t0"].dt.year
        groups += [(f"year={y}", (years == y).to_numpy()) for y in sorted(years.unique())]
    out = []
    for label, mask in groups:
        sel = np.repeat(mask, horizon - 1)
        x, y = imb.ravel()[sel], moves.ravel()[sel]
        ic, lo, hi = _corr_by_day(x, y, rows_days[sel], n_boot, 0)
        p = prev.ravel()[sel]
        ok = np.isfinite(p)
        pic, plo, phi = _corr_by_day(p[ok], y[ok], rows_days[sel][ok], n_boot, 1)
        same = float(np.corrcoef(own.ravel()[sel], y)[0, 1])
        out.append(
            {
                "group": label,
                "n_steps": int(sel.sum()),
                "ic": ic,
                "ic_ci_low": lo,
                "ic_ci_high": hi,
                "same_bin_corr": same,
                "persistence": _lag1(imb[mask]),
                "feature_sd": float(np.std(x)),
                "share_clipped": float(np.mean(np.abs(x) >= 1.0)),
                "prev_move_ic": pic,
                "prev_move_ic_ci_low": plo,
                "prev_move_ic_ci_high": phi,
            }
        )
    return pd.DataFrame(out)


def intraday_profile(bins: pd.DataFrame, mask: Optional[pd.Series] = None) -> pd.DataFrame:
    """Mean squared bin return by bin of day, relative to the overall mean (all symbols)."""
    sel = bins if mask is None else bins[mask]
    r2 = sel["ret"] ** 2
    by_bin = r2.groupby(sel["bin_of_day"]).mean() / r2.mean()
    return pd.DataFrame(
        {
            "bin_of_day": by_bin.index,
            "utc": [f"{(b * 20) // 60:02d}:{(b * 20) % 60:02d}" for b in by_bin.index],
            "relative_variance": by_bin.to_numpy(),
        }
    )


def order_size(store: EpisodeStore, split: str, share: float = 0.10) -> pd.DataFrame:
    """The simulated order in money: ``share`` of each symbol's median traded value over a
    window (the 20 bins it trades in), from the order's estimated participation (§3.8)."""
    frame = store.frame(split)
    rows = []
    for symbol, grp in frame.groupby("symbol", sort=True):
        value = grp["window_value"].to_numpy(dtype=float)
        rows.append(
            {
                "symbol": symbol,
                "median_window_value_usd": float(np.median(value)),
                "order_usd_at_10pct": float(share * np.median(value)),
                "p10_order_usd": float(share * np.quantile(value, 0.10)),
                "p90_order_usd": float(share * np.quantile(value, 0.90)),
            }
        )
    return pd.DataFrame(rows)


def simulator_reference(n_windows: int = 4_000, seed0: int = 7_000_000) -> EpisodeStore:
    """The simulator's own windows on the ground-truth market (``abm_ac_optimal``):
    Gaussian moves at exactly the training volatility, the reference for the facts."""
    seeds = [seed0 + k for k in range(n_windows)]
    return EpisodeStore.from_simulator("abm_ac_optimal", seeds, depth_noise=False)


def facts_table(real: EpisodeStore, split: str, sim: EpisodeStore) -> pd.DataFrame:
    """Stylised facts of the real windows next to the simulator's."""
    rows: List[Dict[str, object]] = []
    for label, store, sp in (("real", real, split), ("simulator", sim, sim.splits[0])):
        rows.append({"data": label, **stylised_facts(step_moves(store, sp))})
    return pd.DataFrame(rows)
