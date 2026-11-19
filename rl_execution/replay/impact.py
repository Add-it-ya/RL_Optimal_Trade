"""The replay's market: the simulator's own book and impact model, around a real path.

A replay keeps the simulator's microstructure: linear temporary and permanent impact and
the depth ladder, at the values the policies were trained on (``deep`` for the
signal-free and signal-sweep policies, ``default`` for the domain-randomised one).  Every
noise source of the simulator is switched off -- all randomness in a replayed episode is the
real market's -- and the price process is arithmetic Brownian motion on a reference price of
100, so the simulator's absolute tick, spread and impact keep their meaning in basis points.

:func:`almgren2005_participation` translates the impact parameters into how large the
simulated order is relative to the market, using the empirical impact model of Almgren,
Thum, Hauptmann and Li (2005).  It is interpretation only and never enters a score.
"""

from __future__ import annotations

from dataclasses import replace
from typing import Callable, Dict

import numpy as np

from rl_execution.config import ExecutionConfig, MarketConfig
from rl_execution.experiments.regimes import get_regime

#: Per-step volatility the policies were trained at (relative, per 20-minute step).
TRAINING_VOLATILITY = 0.004

#: The two replay markets, matching where each policy family was trained.
LIQUIDITY: Dict[str, Callable[[], MarketConfig]] = {
    "deep": lambda: get_regime("abm_ac_optimal"),
    "default": MarketConfig,
}


def replay_base_config(liquidity: str = "deep") -> MarketConfig:
    """The base market of a replay: the training book, with every noise source off."""
    if liquidity not in LIQUIDITY:
        raise KeyError(f"Unknown liquidity '{liquidity}'. Expected one of {sorted(LIQUIDITY)}.")
    return replace(
        LIQUIDITY[liquidity](),
        initial_price=100.0,
        dt=1.0,
        price_process="abm",
        drift=0.0,
        mean_reversion=0.0,
        vol_process="none",
        vol_of_vol=0.0,
        vol_persistence=0.0,
        leverage_corr=0.0,
        spread_vol=0.0,
        depth_vol=0.0,
        volume_vol=0.0,
        volume_u_shape=0.0,
        imbalance_alpha=0.0,  # the real path carries whatever signal there is
        volatility=TRAINING_VOLATILITY,
    )


def window_config(base: MarketConfig, *, volatility: float, impact_scale: float) -> MarketConfig:
    """A window's market: its volatility, and both impact coefficients scaled together."""
    return replace(
        base,
        volatility=float(volatility),
        temporary_impact=float(base.temporary_impact) * float(impact_scale),
        permanent_impact=float(base.permanent_impact) * float(impact_scale),
    )


def almgren2005_participation(
    market: MarketConfig, execution: ExecutionConfig, turnover=(0.005, 0.01)
) -> Dict[str, float]:
    """How big the simulated order is in real terms, by Almgren et al. (2005).

    Their fitted model charges a temporary cost of ``0.142 sigma (participation)^0.6`` and a
    permanent one of ``0.314 sigma (X / V) (shares outstanding / V)^0.25``, with ``sigma``
    the volatility over the trading period and ``V`` its volume.  Solving each for the
    participation that reproduces the simulator's cost of a TWAP slice and its total
    permanent impact gives two estimates of the order's share of market volume; the
    permanent one depends on turnover (``V`` / shares outstanding per period), here a range.
    """
    horizon = int(execution.horizon)
    s0, x = float(market.initial_price), float(execution.total_inventory)
    sigma = float(market.volatility) * np.sqrt(horizon * float(market.dt))
    temp = float(market.temporary_impact) * (x / horizon) / s0  # per share, as a fraction
    perm = float(market.permanent_impact) * x / s0
    p_temp = (temp / (0.142 * sigma)) ** (1.0 / 0.6)
    out = {
        "sigma_horizon_bps": sigma * 1e4,
        "temp_bps_twap_slice": temp * 1e4,
        "perm_bps_total": perm * 1e4,
        "participation_temp": float(p_temp),
    }
    for t in turnover:
        out[f"participation_perm_turnover_{t:g}"] = float(perm / (0.314 * sigma * (1 / t) ** 0.25))
    return out
