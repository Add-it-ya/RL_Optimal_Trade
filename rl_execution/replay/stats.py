"""Statistics for replayed results: calendar days are the unit of resampling.

On a given day every symbol, all three windows and both directions of a window move
together, so episodes of one day are far from independent.  The intervals here resample
whole days (:func:`cluster_bootstrap_ci`), and, for an agent trained on several seeds,
days and training seeds independently (:func:`two_way_bootstrap_ci`): the headline
interval, which carries both the market's and the training run's luck.

All estimators are ratio means (total over the drawn days divided by their episode
count), so a day with more surviving windows weighs more, exactly as in the point estimate.
"""

from __future__ import annotations

from typing import Callable, Tuple

import numpy as np

#: Equivalence margin of the study (bps): the E1 tolerance.
EQUIVALENCE_MARGIN = 0.5


def _codes(clusters: np.ndarray) -> Tuple[np.ndarray, int]:
    _, codes = np.unique(np.asarray(clusters), return_inverse=True)
    return codes.astype(np.int64), int(codes.max()) + 1 if codes.size else 0


def _weights(gen: np.random.Generator, n: int, n_boot: int) -> np.ndarray:
    """``(n_boot, n)`` multiplicities of a with-replacement draw of ``n`` items."""
    draws = gen.integers(0, n, size=(n_boot, n)) + n * np.arange(n_boot)[:, None]
    return np.bincount(draws.ravel(), minlength=n_boot * n).reshape(n_boot, n).astype(float)


def cluster_bootstrap_ci(
    values: np.ndarray,
    clusters: np.ndarray,
    n_boot: int = 5_000,
    rng: int = 0,
    alpha: float = 0.05,
    stat: Callable = np.mean,
) -> Tuple[float, float]:
    """Percentile interval for the mean of ``values``, resampling whole clusters.

    ``stat`` must be ``np.mean`` (the ratio mean is computed from per-cluster sums); other
    statistics would need the raw draws and are not supported.
    """
    if stat is not np.mean:
        raise ValueError("cluster_bootstrap_ci supports the mean only")
    v = np.asarray(values, dtype=float)
    codes, k = _codes(clusters)
    if v.size == 0 or k == 0:
        return (float("nan"), float("nan"))
    sums = np.bincount(codes, weights=v, minlength=k)
    counts = np.bincount(codes, minlength=k).astype(float)
    if k == 1:
        return (float(v.mean()), float(v.mean()))
    w = _weights(np.random.default_rng(rng), k, n_boot)
    boot = (w @ sums) / (w @ counts)
    return float(np.quantile(boot, alpha / 2)), float(np.quantile(boot, 1 - alpha / 2))


def cluster_bootstrap_draws(
    values: np.ndarray, clusters: np.ndarray, n_boot: int = 5_000, rng: int = 0
) -> np.ndarray:
    """Bootstrap draws of the ratio mean of ``values``, resampling whole clusters."""
    v = np.asarray(values, dtype=float)
    codes, k = _codes(clusters)
    if v.size == 0 or k == 0:
        return np.full(n_boot, np.nan)
    sums = np.bincount(codes, weights=v, minlength=k)
    counts = np.bincount(codes, minlength=k).astype(float)
    w = _weights(np.random.default_rng(rng), k, n_boot)
    return (w @ sums) / (w @ counts)


def two_way_bootstrap_draws(
    per_seed_values: np.ndarray, clusters: np.ndarray, n_boot: int = 5_000, rng: int = 0
) -> np.ndarray:
    """Bootstrap draws of a multi-seed mean, resampling days and seeds independently.

    ``per_seed_values`` is ``(n_seeds, n_episodes)`` (one row per training seed, episodes
    aligned), ``clusters`` the day of each episode.  The estimate is the mean over seeds of
    each seed's ratio mean; a draw takes days and seeds with replacement and recomputes it.
    Implemented on a ``seeds x days`` matrix of per-day sums, so a draw is two matrix
    products.
    """
    x = np.asarray(per_seed_values, dtype=float)
    if x.ndim != 2:
        raise ValueError("per_seed_values must be (n_seeds, n_episodes)")
    n_seeds = x.shape[0]
    codes, k = _codes(clusters)
    if x.size == 0 or k == 0:
        return np.full(n_boot, np.nan)
    sums = np.stack([np.bincount(codes, weights=row, minlength=k) for row in x])  # (S, D)
    counts = np.bincount(codes, minlength=k).astype(float)
    gen = np.random.default_rng(rng)
    day_w = _weights(gen, k, n_boot)  # (B, D)
    seed_w = _weights(gen, n_seeds, n_boot) if n_seeds > 1 else np.ones((n_boot, 1))
    per_seed = (sums @ day_w.T) / (counts @ day_w.T)  # (S, B): each seed's mean in each draw
    return np.einsum("bs,sb->b", seed_w, per_seed) / seed_w.sum(axis=1)


def two_way_bootstrap_ci(
    per_seed_values: np.ndarray,
    clusters: np.ndarray,
    n_boot: int = 5_000,
    rng: int = 0,
    alpha: float = 0.05,
) -> Tuple[float, float]:
    """Percentile interval of :func:`two_way_bootstrap_draws` (days and seeds resampled)."""
    boot = two_way_bootstrap_draws(per_seed_values, clusters, n_boot, rng)
    return percentile_ci(boot, alpha)


def percentile_ci(draws: np.ndarray, alpha: float = 0.05) -> Tuple[float, float]:
    d = np.asarray(draws, dtype=float)
    d = d[np.isfinite(d)]
    if d.size == 0:
        return (float("nan"), float("nan"))
    return float(np.quantile(d, alpha / 2)), float(np.quantile(d, 1 - alpha / 2))


def tost_pvalue(draws: np.ndarray, margin: float = EQUIVALENCE_MARGIN) -> float:
    """Equivalence p-value from bootstrap draws: twice the larger tail mass beyond
    ``+-margin`` (floored at ``2/B``).  It is below 0.05 exactly when the 95% percentile
    interval lies inside ``[-margin, margin]`` -- the study's equivalence rule."""
    d = np.asarray(draws, dtype=float)
    d = d[np.isfinite(d)]
    if d.size == 0:
        return float("nan")
    tail = max(float(np.mean(d <= -margin)), float(np.mean(d >= margin)))
    return float(min(1.0, 2.0 * max(tail, 1.0 / d.size)))


def bootstrap_pvalue(draws: np.ndarray) -> float:
    """Two-sided p-value that the estimate is zero: twice the smaller tail mass at zero."""
    d = np.asarray(draws, dtype=float)
    d = d[np.isfinite(d)]
    if d.size == 0:
        return float("nan")
    tail = min(float(np.mean(d <= 0.0)), float(np.mean(d >= 0.0)))
    return float(min(1.0, 2.0 * max(tail, 1.0 / d.size)))


def cluster_pvalue(values: np.ndarray, clusters: np.ndarray) -> float:
    """Two-sided p-value that the mean is zero, from the per-cluster means (a cluster t-test).

    Each cluster contributes its total; the statistic is the ratio mean over its
    cluster-robust standard error, referred to a t distribution with ``k - 1`` degrees of
    freedom.
    """
    from scipy import stats

    v = np.asarray(values, dtype=float)
    codes, k = _codes(clusters)
    if k < 2:
        return float("nan")
    sums = np.bincount(codes, weights=v, minlength=k)
    counts = np.bincount(codes, minlength=k).astype(float)
    mean = sums.sum() / counts.sum()
    resid = sums - mean * counts
    se = np.sqrt(k / (k - 1) * np.sum(resid**2)) / counts.sum()
    if se == 0:
        return 1.0 if mean == 0 else 0.0
    return float(2 * stats.t.sf(abs(mean / se), df=k - 1))


def inside(ci: Tuple[float, float], margin: float = EQUIVALENCE_MARGIN) -> str:
    """``"inside"`` if the interval lies within ``+-margin``, ``"outside"`` if it lies wholly
    beyond it on one side, else ``"inconclusive"``."""
    lo, hi = float(ci[0]), float(ci[1])
    if not (np.isfinite(lo) and np.isfinite(hi)):
        return "inconclusive"
    if -margin <= lo and hi <= margin:
        return "inside"
    if lo > margin or hi < -margin:
        return "outside"
    return "inconclusive"
