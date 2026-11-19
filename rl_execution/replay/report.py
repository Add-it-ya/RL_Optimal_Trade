"""Tables and the report of a replay run (``rlx replay-report``).

The comparison starts from :func:`rl_execution.cli.comparison_table` -- the table every
simulator result in this repo uses, with its across-seed interval -- and adds the intervals
that suit real data: calendar days resampled (baselines) and days and training seeds
resampled independently (agents).  It also splits each strategy's cost into what the real
path did to its schedule (``timing_exo``) and what the impact model charged.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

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


def paired_gap_draws(
    episodes: pd.DataFrame,
    agent: str,
    benchmark: str,
    column: str,
    n_boot: int = 5_000,
    offsets: Optional[Mapping[int, float]] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """``(per-seed gap matrix, bootstrap draws of its mean)`` of ``agent`` to ``benchmark``.

    A multi-seed agent gets the two-way (days x seeds) bootstrap; a baseline the
    day-cluster bootstrap.  Episodes are paired by their ``episode`` index.  ``offsets``
    (``{seed: value}``) is subtracted from each seed's gaps first -- e.g. that seed's gap on
    the simulator, which turns the gap into the shift between the two (P1b).
    """
    bench_rows = episodes[episodes["strategy"] == benchmark].set_index("episode")
    bench = bench_rows[column]
    grp = episodes[episodes["agent"] == agent]
    matrix = _aligned(grp, column).reindex(columns=bench.index)
    gaps = matrix.to_numpy(dtype=float) - bench.to_numpy(dtype=float)[None, :]
    if offsets is not None:
        seeds = grp.groupby("strategy")["seed"].first().reindex(matrix.index)
        gaps = gaps - np.array([offsets[int(s)] for s in seeds])[:, None]
    days = bench_rows.loc[bench.index, "date"].to_numpy()
    trained = bool(grp["seed"].notna().any())
    if trained and gaps.shape[0] > 1:
        draws = rs.two_way_bootstrap_draws(gaps, days, n_boot=n_boot, rng=0)
    else:
        draws = rs.cluster_bootstrap_draws(gaps.mean(axis=0), days, n_boot=n_boot, rng=0)
    return gaps, draws


def paired_gap_stats(
    episodes: pd.DataFrame,
    agent: str,
    benchmark: str,
    column: str,
    n_boot: int = 5_000,
    offsets: Optional[Mapping[int, float]] = None,
    margin: float = rs.EQUIVALENCE_MARGIN,
) -> Dict[str, float]:
    """Mean paired gap with its real-data interval, a two-sided p-value for "no gap" and
    the equivalence p-value ``tost_p`` (below 0.05 exactly when the 95% interval lies
    inside ``+-margin``)."""
    gaps, draws = paired_gap_draws(episodes, agent, benchmark, column, n_boot, offsets)
    lo, hi = rs.percentile_ci(draws)
    return {
        "gap": float(np.mean(gaps.mean(axis=1))),
        "ci_low": lo,
        "ci_high": hi,
        "p_value": rs.bootstrap_pvalue(draws) if np.any(gaps != 0) else 1.0,
        "tost_p": rs.tost_pvalue(draws, margin),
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


def quick_table(
    episodes: pd.DataFrame,
    max_window: int,
    benchmark: str = "AlmgrenChriss",
    metric: str = "objective_bps",
) -> pd.DataFrame:
    """Every strategy on the first ``max_window`` windows: mean J, IS and paired gap.

    Written next to a committed test-split run so ``scripts/reproduce_real.py --quick`` can
    re-score that prefix (a random sample, given the store's window order) and compare.
    """
    sub = episodes[episodes["window"] < max_window]
    bench = sub[sub["strategy"] == benchmark].set_index("episode")[metric]
    rows = []
    for name, run in sub.groupby("strategy", sort=False):
        r = run.set_index("episode")
        rows.append(
            {
                "strategy": name,
                "agent": r["agent"].iloc[0],
                "seed": r["seed"].iloc[0],
                "n_episodes": len(r),
                "J_bps": float(r[metric].mean()),
                "IS_bps": float(r["implementation_shortfall_bps"].mean()),
                f"vs_{benchmark}": float((r[metric] - bench.reindex(r.index)).mean()),
            }
        )
    return pd.DataFrame(rows)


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
    out["mv_gap_p"] = rs.bootstrap_pvalue(draws["mv_gap"])
    out["sd_ac"], out["sd_twap"] = float(point["sd_ac"][0]), float(point["sd_twap"][0])
    return out


# --------------------------------------------------------------------------- reading rules
#: R1's policy families, the committed simulator result each is compared with (P1b) and its
#: agent name there.  The tuned VecPPO is the headline.
SIM_REFERENCES: Dict[str, Tuple[str, str]] = {
    "VecPPO@e1t_C": ("e1t_C", "VecPPO"),
    "PPO@e1b_5m": ("e1b_5m_10seed", "PPO"),
    "PPO@e1": ("e1", "PPO"),
    "DoubleDQN@e1": ("e1", "DoubleDQN"),
}
HEADLINE = "VecPPO@e1t_C"
SHIFT_FLAG = 0.25  # P1b: |shift| above this many bps is flagged
SD_RATIO_BAND = (0.66, 0.80)  # P3a: "risk reduction holds"
RISK_SCALE_TOLERANCE = 0.10  # P3b: within +-10% of the validation value
L1_BAR = 0.10  # P2


def sim_seed_gaps(
    sim_root: Path, experiment: str, agent: str, benchmark: str = "AlmgrenChriss"
) -> Dict[int, float]:
    """``{seed: gap to benchmark}`` of a committed simulator result (its ``per_seed.csv``)."""
    table = pd.read_csv(Path(sim_root) / experiment / "per_seed.csv")
    sub = table[table["agent"] == agent]
    return {int(s): float(v) for s, v in zip(sub["seed"], sub[f"vs_{benchmark}"])}


def _as_count(value) -> int:
    """A count cell of a comparison table: an int, a float such as 2.0 (pandas upcasts a
    numeric row), or "—" for a baseline, which has no seeds (0)."""
    try:
        return int(float(value))
    except (TypeError, ValueError):
        return 0


def _sign_verdict(lo: float, hi: float, below: str, covers: str, above: str) -> str:
    if hi < 0:
        return below
    if lo > 0:
        return above
    return covers


def reading_rules(
    episodes: pd.DataFrame,
    comparison: pd.DataFrame,
    risk: Optional[Dict[str, float]],
    sim_root: Optional[Path] = None,
    p3b_reference: Optional[float] = None,
    benchmark: str = "AlmgrenChriss",
    n_boot: int = 5_000,
) -> pd.DataFrame:
    """P1-P5 of the pre-registration, evaluated mechanically on an R1-type run.

    One row per (family, rule).  ``p_holm`` adjusts the headline family's three tested
    statements (P1 equivalence, P4, P5) together, as pre-registered.
    """
    rows: List[Dict[str, object]] = []
    comp = comparison.set_index("strategy")
    for agent, (experiment, sim_agent) in SIM_REFERENCES.items():
        if agent not in comp.index:
            continue
        gap = paired_gap_stats(episodes, agent, benchmark, "objective_bps", n_boot)
        verdict = {"inside": "transfers", "outside": "does not transfer"}.get(
            rs.inside((gap["ci_low"], gap["ci_high"])), "inconclusive"
        )
        rows.append(
            {
                "family": agent,
                "rule": "P1",
                "statistic": f"gap to {benchmark} in J (bps)",
                "value": gap["gap"],
                "ci_low": gap["ci_low"],
                "ci_high": gap["ci_high"],
                "p_value": gap["tost_p"],
                "verdict": verdict,
            }
        )
        if sim_root is not None and (Path(sim_root) / experiment / "per_seed.csv").exists():
            offsets = sim_seed_gaps(Path(sim_root), experiment, sim_agent, benchmark)
            shift = paired_gap_stats(
                episodes, agent, benchmark, "objective_bps", n_boot, offsets=offsets
            )
            rows.append(
                {
                    "family": agent,
                    "rule": "P1b",
                    "statistic": f"shift: real gap - simulator gap ({experiment}) (bps)",
                    "value": shift["gap"],
                    "ci_low": shift["ci_low"],
                    "ci_high": shift["ci_high"],
                    "p_value": shift["p_value"],
                    "verdict": "flagged" if abs(shift["gap"]) > SHIFT_FLAG else "not flagged",
                }
            )
        row = comp.loc[agent]
        n_deg = _as_count(row["n_degenerate"])
        l1 = float(row["L1_vs_AC"])
        rows.append(
            {
                "family": agent,
                "rule": "P2",
                "statistic": f"median-seed L1 to {benchmark} (degenerate seeds: {n_deg})",
                "value": l1,
                "verdict": "pass" if n_deg == 0 and l1 < L1_BAR else "fail",
            }
        )
        timing = paired_gap_stats(episodes, agent, benchmark, "timing_exo_bps", n_boot)
        rows.append(
            {
                "family": agent,
                "rule": "P5",
                "statistic": f"timing cost minus {benchmark}'s (bps)",
                "value": timing["gap"],
                "ci_low": timing["ci_low"],
                "ci_high": timing["ci_high"],
                "p_value": timing["p_value"],
                "verdict": _sign_verdict(
                    timing["ci_low"],
                    timing["ci_high"],
                    "below 0: times real prices profitably (check placebo F3)",
                    "covers 0",
                    "above 0: times real prices at a cost",
                ),
            }
        )
    if risk is not None:
        ratio = risk["sd_ratio"]
        lo_band, hi_band = SD_RATIO_BAND
        rows.append(
            {
                "family": "baselines",
                "rule": "P3a",
                "statistic": "sd(IS) AlmgrenChriss / TWAP",
                "value": ratio,
                "ci_low": risk["sd_ratio_ci_low"],
                "ci_high": risk["sd_ratio_ci_high"],
                "verdict": (
                    "risk reduction holds"
                    if lo_band <= ratio <= hi_band
                    else "risk reduction does not hold"
                ),
            }
        )
        scale = risk["twap_sd_vs_model"]
        if p3b_reference is None:
            verdict = "reference value (validation)"
        elif abs(scale / p3b_reference - 1.0) <= RISK_SCALE_TOLERANCE:
            verdict = "risk scale stable"
        else:
            verdict = "risk scale not stable"
        rows.append(
            {
                "family": "baselines",
                "rule": "P3b",
                "statistic": "sd(IS of TWAP) / the model's 99.4 bps",
                "value": scale,
                "ci_low": risk["twap_sd_vs_model_ci_low"],
                "ci_high": risk["twap_sd_vs_model_ci_high"],
                "verdict": verdict,
            }
        )
        rows.append(
            {
                "family": "baselines",
                "rule": "P4",
                "statistic": "mean + lambda var of IS: AlmgrenChriss - TWAP (bps)",
                "value": risk["mv_gap"],
                "ci_low": risk["mv_gap_ci_low"],
                "ci_high": risk["mv_gap_ci_high"],
                "p_value": risk["mv_gap_p"],
                "verdict": _sign_verdict(
                    risk["mv_gap_ci_low"],
                    risk["mv_gap_ci_high"],
                    "negative (AlmgrenChriss better, as expected)",
                    "covers 0",
                    "positive (TWAP better)",
                ),
            }
        )
    table = pd.DataFrame(rows)
    if table.empty:
        return table
    table["p_holm"] = np.nan
    family = (table["family"] == HEADLINE) & table["rule"].isin(["P1", "P5"])
    family |= (table["rule"] == "P4") & (HEADLINE in set(table["family"]))
    if family.any():
        table.loc[family, "p_holm"] = holm(table.loc[family, "p_value"].to_numpy(dtype=float))
    return table


def signal_value(
    real: pd.DataFrame,
    shuffled: pd.DataFrame,
    metric: str = "objective_bps",
    n_boot: int = 5_000,
) -> pd.DataFrame:
    """R3b: what the real signal is worth to each strategy, ``J(shuffled) - J(real)``.

    Episodes are paired by strategy and episode (the same window and direction, the
    imbalance feature the only difference).  Positive = the real signal lowers the cost.
    Multi-seed agents get the two-way interval, baselines the day interval.
    """
    keys = ["strategy", "episode"]
    merged = real[keys + ["agent", "seed", "date", metric]].merge(
        shuffled[keys + [metric]], on=keys, suffixes=("_real", "_shuffled")
    )
    merged["value"] = merged[f"{metric}_shuffled"] - merged[f"{metric}_real"]
    rows = []
    for agent, grp in merged.groupby("agent", sort=False):
        matrix = grp.pivot(index="strategy", columns="episode", values="value")
        days = grp.drop_duplicates("episode").set_index("episode").loc[matrix.columns, "date"]
        values = matrix.to_numpy(dtype=float)
        if grp["seed"].notna().any() and values.shape[0] > 1:
            draws = rs.two_way_bootstrap_draws(values, days.to_numpy(), n_boot=n_boot, rng=0)
        else:
            draws = rs.cluster_bootstrap_draws(values.mean(axis=0), days.to_numpy(), n_boot, 0)
        lo, hi = rs.percentile_ci(draws)
        rows.append(
            {
                "strategy": agent,
                "n_seeds": int(values.shape[0]) if grp["seed"].notna().any() else "—",
                "value": float(values.mean()),
                "ci_low": lo,
                "ci_high": hi,
                "p_value": rs.bootstrap_pvalue(draws) if np.any(values != 0) else 1.0,
            }
        )
    return pd.DataFrame(rows)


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
