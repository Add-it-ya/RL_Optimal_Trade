"""Where an episode's implementation shortfall comes from.

For an order of ``X`` shares worked as trades ``n_t`` against the exogenous (impact-free)
path ``mid_t`` with arrival price ``mid_0``, the shortfall splits exactly into::

    IS = timing_exo + perm_cost + impact_cost + commission        (all in bps of mid_0 * X)

    timing_exo  = 1e4 * sign * sum_t n_t (mid_0 - mid_t) / (mid_0 X)
    perm_cost   = 1e4 * gamma * sum_t n_t (sum_{s<t} n_s) / (mid_0 X)
    impact_cost = the existing ``market_impact_bps`` (spread, book walk, temporary impact)

``timing_exo`` is what the market's own path did to this schedule.  In a replay that path is
real, so it is the one part of the cost that depends on the data and on no impact parameter
beyond the schedule actually traded; ``perm_cost`` is the price the order pushed against
itself under the permanent-impact model.  The identity holds whenever there is no latency
and the mid stays above one tick.
"""

from __future__ import annotations

from typing import Tuple

import numpy as np


def cost_decomposition(
    shares: np.ndarray,
    exogenous_mid: np.ndarray,
    permanent_impact: float,
    total_inventory: float,
    sign: int = 1,
) -> Tuple[float, float]:
    """``(timing_exo_bps, perm_cost_bps)`` of one episode.

    ``shares`` are the shares filled at each step (``history["shares"]``),
    ``exogenous_mid`` the episode's exogenous mid path (``env.market.paths.mid``), whose
    first value is the arrival price, and ``sign`` +1 for a sell, -1 for a buy.
    """
    n = np.asarray(shares, dtype=float)
    mid = np.asarray(exogenous_mid, dtype=float)
    if n.size > mid.size:
        raise ValueError(f"{n.size} trades but only {mid.size} path points")
    mid0 = float(mid[0])
    scale = 1e4 / (mid0 * float(total_inventory))
    timing = sign * float(np.sum(n * (mid0 - mid[: n.size]))) * scale
    held_before = np.concatenate([[0.0], np.cumsum(n)[:-1]]) if n.size else n
    perm = float(permanent_impact) * float(np.sum(n * held_before)) * scale
    return timing, perm
