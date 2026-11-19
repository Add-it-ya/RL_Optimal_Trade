"""Tables and the report of a replay run (``rlx replay-report``).

The comparison starts from :func:`rl_execution.cli.comparison_table` -- the table every
simulator result in this repo uses, with its across-seed interval -- and adds the intervals
that suit real data: calendar days resampled (baselines) and days and training seeds
resampled independently (agents).  It also splits each strategy's cost into what the real
path did to its schedule (``timing_exo``) and what the impact model charged.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from rl_execution.replay import stats as rs

#: Volatility bands of R2: the forecast relative to the training volatility.
SIGMA_BANDS: Tuple[Tuple[str, float, float], ...] = (
    ("below 0.75", 0.0, 0.75),
    ("0.75-1.25 (training)", 0.75, 1.25),
    ("above 1.25", 1.25, np.inf),
)


def _aligned(frame: pd.DataFrame, column: str) -> pd.DataFrame:
    """``strategy x episode`` matrix of ``column`` (one row per strategy)."""
    return frame.pivot(index="strategy", columns="episode", values=column)


def paired_gap_stats(
    episodes: pd.DataFrame,
    agent: str,
    benchmark: str,
    column: str,
    n_boot: int = 5_000,
) -> Dict[str, float]:
    """Mean paired gap of ``agent`` to ``benchmark`` in ``column``, with real-data intervals.

    A multi-seed agent gets the two-way (days x seeds) bootstrap; a baseline the
    day-cluster bootstrap.  Episodes are paired by their ``episode`` index.
    """
    bench = episodes[episodes["strategy"] == benchmark].set_index("episode")[column]
    grp = episodes[episodes["agent"] == agent]
    matrix = _aligned(grp, column)
    matrix = matrix.reindex(columns=bench.index)
    gaps = matrix.to_numpy(dtype=float) - bench.to_numpy(dtype=float)[None, :]
    days = (
        episodes[episodes["strategy"] == benchmark]
        .set_index("episode")
        .loc[bench.index, "date"]
        .to_numpy()
    )
    trained = bool(grp["seed"].notna().any())
    if trained and gaps.shape[0] > 1:
        draws = rs.two_way_bootstrap_draws(gaps, days, n_boot=n_boot, rng=0)
    else:
        draws = rs.cluster_bootstrap_draws(gaps.mean(axis=0), days, n_boot=n_boot, rng=0)
    lo, hi = rs.percentile_ci(draws)
    return {
        "gap": float(np.mean(gaps.mean(axis=1))),
        "ci_low": lo,
        "ci_high": hi,
        "p_value": rs.bootstrap_pvalue(draws) if np.any(gaps != 0) else 1.0,
        "n_episodes": int(gaps.shape[1]),
    }


def replay_comparison(
    episodes: pd.DataFrame,
    schedules: Optional[pd.DataFrame] = None,
    benchmark: str = "AlmgrenChriss",
    metric: str = "objective_bps",
    n_boot: int = 5_000,
) -> pd.DataFrame:
    """One row per agent: the simulator-style comparison plus real-data intervals.

    Columns from :func:`rl_execution.cli.comparison_table` (``J_bps``, IS level, spread and
    tail, ``eff_steps``, ``L1_vs_AC``, ``vs_<benchmark>`` with its across-seed ``ci_low`` /
    ``ci_high``), then ``day_ci_low`` / ``day_ci_high`` (two-way days x seeds for agents,
    days for baselines) and their bootstrap ``p_day``, Holm-adjusted over the table
    (``p_holm``); ``timing_vs_<benchmark>`` with its interval; and the mean cost parts.
    """
    from rl_execution.cli import comparison_table

    table = comparison_table(
        episodes, benchmark=benchmark, metric=metric, block=2, n_boot=n_boot, schedules=schedules
    )
    table = table.drop(columns=["p_holm"])
    extra: List[Dict[str, float]] = []
    for _, row in table.iterrows():
        agent = row["strategy"]
        if agent == benchmark:
            extra.append({})
            continue
        sub = episodes[episodes["regime"] == row["regime"]]
        gap = paired_gap_stats(sub, agent, benchmark, metric, n_boot)
        timing = paired_gap_stats(sub, agent, benchmark, "timing_exo_bps", n_boot)
        extra.append(
            {
                "day_ci_low": gap["ci_low"],
                "day_ci_high": gap["ci_high"],
                "p_day": gap["p_value"],
                f"timing_vs_{benchmark}": timing["gap"],
                "timing_ci_low": timing["ci_low"],
                "timing_ci_high": timing["ci_high"],
            }
        )
    table = pd.concat([table.reset_index(drop=True), pd.DataFrame(extra)], axis=1)
    parts = (
        episodes.groupby(["regime", "agent"], sort=False)[
            ["timing_exo_bps", "perm_cost_bps", "market_impact_bps", "fee_bps"]
        ]
        .mean()
        .reset_index()
        .rename(columns={"agent": "strategy"})
    )
    table = table.merge(parts, on=["regime", "strategy"], how="left")
    table["p_holm"] = holm(table["p_day"].to_numpy(dtype=float))
    return table


def holm(pvalues: np.ndarray) -> np.ndarray:
    """Holm-adjusted p-values over the finite entries (NaN stays NaN)."""
    from rl_execution.metrics.stats import adjust_pvalues

    p = np.asarray(pvalues, dtype=float)
    out = np.full(p.shape, np.nan)
    tested = np.isfinite(p)
    if tested.any():
        out[tested] = adjust_pvalues(p[tested], method="holm")[1]
    return out


def per_seed_gaps(
    episodes: pd.DataFrame, benchmark: str = "AlmgrenChriss", metric: str = "objective_bps"
) -> pd.DataFrame:
    """One row per trained run: its mean paired gap, timing gap and effective steps."""
    from rl_execution.cli import per_seed_table

    table = per_seed_table(episodes, benchmark, metric)
    bench = episodes[episodes["strategy"] == benchmark].set_index("episode")["timing_exo_bps"]
    timing = []
    for name in table["strategy"]:
        run = episodes[episodes["strategy"] == name].set_index("episode")["timing_exo_bps"]
        timing.append(float((run - bench.reindex(run.index)).mean()))
    table[f"timing_vs_{benchmark}"] = timing
    return table


def band_comparison(
    episodes: pd.DataFrame,
    benchmarks: Sequence[str] = ("AlmgrenChrissTV", "TWAP"),
    metric: str = "objective_bps",
    n_boot: int = 2_000,
) -> pd.DataFrame:
    """R2: each agent's gap to each benchmark within each volatility band."""
    rows = []
    for label, lo, hi in SIGMA_BANDS:
        sub = episodes[(episodes["sigma_ratio"] >= lo) & (episodes["sigma_ratio"] < hi)]
        if sub.empty:
            continue
        for bench in benchmarks:
            if bench not in set(sub["strategy"]):
                continue
            for agent in dict.fromkeys(sub["agent"]):
                if agent == bench:
                    continue
                g = paired_gap_stats(sub, agent, bench, metric, n_boot)
                rows.append(
                    {
                        "band": label,
                        "benchmark": bench,
                        "strategy": agent,
                        "n_episodes": g["n_episodes"],
                        "gap": g["gap"],
                        "ci_low": g["ci_low"],
                        "ci_high": g["ci_high"],
                    }
                )
    return pd.DataFrame(rows)


def _moments_by_day(values: np.ndarray, days: np.ndarray) -> Tuple[np.ndarray, ...]:
    codes, k = rs._codes(days)
    s1 = np.bincount(codes, weights=values, minlength=k)
    s2 = np.bincount(codes, weights=values**2, minlength=k)
    n = np.bincount(codes, minlength=k).astype(float)
    return s1, s2, n


def risk_statistics(
    episodes: pd.DataFrame,
    risk_aversion: float,
    model_sd_twap: float,
    n_boot: int = 5_000,
    rng: int = 0,
) -> Dict[str, float]:
    """P3 / P4 for Almgren-Chriss and TWAP, with day-bootstrap intervals.

    * ``sd_ratio`` = sd(IS of Almgren-Chriss) / sd(IS of TWAP);
    * ``twap_sd_vs_model`` = sd(IS of TWAP) / the model's value for it;
    * ``mv_gap`` = [mean(IS) + lambda var(IS)] of Almgren-Chriss minus TWAP's.
    """
    ac = episodes[episodes["strategy"] == "AlmgrenChriss"].set_index("episode")
    tw = episodes[episodes["strategy"] == "TWAP"].set_index("episode").loc[ac.index]
    days = ac["date"].to_numpy()
    a = ac["implementation_shortfall_bps"].to_numpy(dtype=float)
    t = tw["implementation_shortfall_bps"].to_numpy(dtype=float)
    a1, a2, n = _moments_by_day(a, days)
    t1, t2, _ = _moments_by_day(t, days)
    w = rs._weights(np.random.default_rng(rng), n.size, n_boot)

    def sd(s1, s2, weights):
        m = weights @ s1 / (weights @ n)
        return np.sqrt(np.maximum(weights @ s2 / (weights @ n) - m**2, 0.0)), m

    def statistics(weights):
        sd_a, m_a = sd(a1, a2, weights)
        sd_t, m_t = sd(t1, t2, weights)
        mv_a = m_a + risk_aversion * sd_a**2
        mv_t = m_t + risk_aversion * sd_t**2
        return {
            "sd_ratio": sd_a / sd_t,
            "twap_sd_vs_model": sd_t / model_sd_twap,
            "mv_gap": mv_a - mv_t,
            "sd_ac": sd_a,
            "sd_twap": sd_t,
        }

    point = statistics(np.ones((1, n.size)))
    draws = statistics(w)
    out: Dict[str, float] = {}
    for key in ("sd_ratio", "twap_sd_vs_model", "mv_gap"):
        lo, hi = rs.percentile_ci(draws[key])
        out[key], out[f"{key}_ci_low"], out[f"{key}_ci_high"] = float(point[key][0]), lo, hi
    out["sd_ac"], out["sd_twap"] = float(point["sd_ac"][0]), float(point["sd_twap"][0])
    return out


def model_twap_sd_bps(volatility: float = 0.004, horizon: int = 20) -> float:
    """The model's sd of TWAP's implementation shortfall (bps) under arithmetic BM."""
    held = 1.0 - np.arange(1, horizon) / horizon
    return float(1e4 * volatility * np.sqrt(np.sum(held**2)))


def markdown_table(df: pd.DataFrame, decimals: Optional[Dict[str, int]] = None) -> str:
    from rl_execution.cli import _markdown_table

    return _markdown_table(df, decimals=decimals)


def summary_lines(meta: dict) -> List[str]:
    """The header of a replay report: what was scored, on what."""
    counts = meta.get("store", {}).get("counts", {}).get(meta.get("split", ""), {})
    lines = [
        f"- Data: {meta.get('dataset')} ({meta.get('split')} split), "
        f"{meta.get('windows', 0):,} windows scored as sells and as their mirror image "
        f"({2 * meta.get('windows', 0):,} episodes per strategy).",
        f"- Market: {meta.get('mode')} prices, {meta.get('liquidity')} book, imbalance "
        f"`{meta.get('imbalance')}`, path `{meta.get('path')}`, impact x{meta.get('impact_mult')}"
        f"{', seasonal volatility' if meta.get('seasonal') else ''}.",
        f"- Store fingerprint `{str(meta.get('store_fingerprint', ''))[:16]}`, bins "
        f"`{str(meta.get('bins_sha256', ''))[:16]}`.",
    ]
    if counts:
        lines.append(
            f"- Windows in the split: {counts.get('candidates', 0):,}; dropped by the data "
            f"filters {counts.get('dropped_data', 0):,}, for missing forecasts "
            f"{counts.get('no_forecast', 0):,}; kept {counts.get('kept', 0):,}."
        )
    return lines
