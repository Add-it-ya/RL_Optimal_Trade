"""Real-data statistics: day-clustered intervals, their coverage, and the cost identity."""

import numpy as np
import pandas as pd
import pytest

from rl_execution.replay import stats as rs


def clustered(rng, n_days=120, per_day=(10, 30), mu=0.3, day_sd=0.6, noise_sd=2.0):
    sizes = rng.integers(per_day[0], per_day[1] + 1, n_days)
    days = np.repeat(np.arange(n_days), sizes)
    values = mu + rng.normal(0, day_sd, n_days)[days] + rng.normal(0, noise_sd, days.size)
    return values, days


def test_cluster_bootstrap_covers_the_mean_at_its_nominal_rate():
    """Nominal 95% intervals on clustered data with a known mean cover 93-97% of the time."""
    rng = np.random.default_rng(0)
    hits = 0
    for rep in range(1000):
        values, days = clustered(rng)
        lo, hi = rs.cluster_bootstrap_ci(values, days, n_boot=1000, rng=rep)
        hits += lo <= 0.3 <= hi
    assert 930 <= hits <= 970


def test_ignoring_the_clusters_would_undercover():
    """The reason for clustering: an episode-level interval is far too narrow here."""
    from rl_execution.metrics.stats import bootstrap_ci

    rng = np.random.default_rng(1)
    hits = 0
    for rep in range(200):
        values, _ = clustered(rng)
        lo, hi = bootstrap_ci(values, n_boot=500, rng=rep)
        hits += lo <= 0.3 <= hi
    assert hits < 0.8 * 200


def two_way_data(rng, n_seeds=10, n_days=120, seed_sd=0.05, day_sd=0.5, noise_sd=2.0):
    sizes = rng.integers(10, 31, n_days)
    days = np.repeat(np.arange(n_days), sizes)
    day_effect = rng.normal(0, day_sd, n_days)[days]
    seed_effect = rng.normal(0, seed_sd, n_seeds)[:, None]
    values = 0.3 + seed_effect + day_effect + rng.normal(0, noise_sd, (n_seeds, days.size))
    return values, days


def test_two_way_bootstrap_covers_the_mean_at_its_nominal_rate():
    """Days and seeds resampled independently: 93-97% coverage when days dominate."""
    rng = np.random.default_rng(2)
    hits = 0
    for rep in range(1000):
        values, days = two_way_data(rng)
        lo, hi = rs.two_way_bootstrap_ci(values, days, n_boot=1000, rng=rep)
        hits += lo <= 0.3 <= hi
    assert 930 <= hits <= 970


def test_two_way_bootstrap_with_ten_seeds_undercovers_when_seeds_dominate():
    """With 10 training seeds and seed-to-seed spread dominating, a percentile interval
    covers about 90% (a t-interval on 9 degrees of freedom read with normal quantiles):
    a property of having ten seeds, reported next to the results, not a coding error."""
    rng = np.random.default_rng(3)
    hits = 0
    for rep in range(1000):
        values, days = two_way_data(rng, seed_sd=0.3, day_sd=0.05, noise_sd=0.5)
        lo, hi = rs.two_way_bootstrap_ci(values, days, n_boot=1000, rng=rep)
        hits += lo <= 0.3 <= hi
    assert 860 <= hits <= 940


def test_two_way_point_and_interval_follow_the_seeds():
    rng = np.random.default_rng(4)
    values, days = two_way_data(rng)
    values = values - values.mean() + 1.0  # mean exactly 1 over seeds and episodes
    lo, hi = rs.two_way_bootstrap_ci(values, days, n_boot=2000)
    assert lo < 1.0 < hi
    one_seed = rs.two_way_bootstrap_ci(values[:1], days, n_boot=2000)
    clustered_only = rs.cluster_bootstrap_ci(values[0], days, n_boot=2000)
    assert one_seed == pytest.approx(clustered_only)  # one seed: only days are resampled


def test_inside_and_pvalues():
    assert rs.inside((-0.2, 0.3)) == "inside"
    assert rs.inside((0.6, 0.9)) == "outside" and rs.inside((-1.2, -0.7)) == "outside"
    assert rs.inside((0.1, 0.7)) == "inconclusive"
    assert rs.inside((float("nan"), 0.1)) == "inconclusive"
    assert rs.bootstrap_pvalue(np.full(100, 2.0)) == pytest.approx(0.02)  # floor at 2/B
    assert rs.bootstrap_pvalue(np.linspace(-1, 1, 101)) == pytest.approx(1.0)
    rng = np.random.default_rng(5)
    values, days = clustered(rng, mu=1.0)
    assert rs.cluster_pvalue(values, days) < 1e-3
    values, days = clustered(rng, mu=0.0)
    assert rs.cluster_pvalue(values, days) > 1e-3


def test_risk_statistics_match_their_definitions():
    from rl_execution.replay.report import model_twap_sd_bps, risk_statistics

    rng = np.random.default_rng(6)
    n = 4000
    twap = rng.normal(20, 100, n)
    rows = []
    for name, values in (("TWAP", twap), ("AlmgrenChriss", 25 + 0.7 * (twap - 20))):
        rows.append(
            pd.DataFrame(
                {
                    "strategy": name,
                    "episode": np.arange(n),
                    "date": np.arange(n) // 40,
                    "implementation_shortfall_bps": values,
                }
            )
        )
    out = risk_statistics(pd.concat(rows), risk_aversion=1.4e-3, model_sd_twap=99.4)
    ac = 25 + 0.7 * (twap - 20)
    assert out["sd_ratio"] == pytest.approx(ac.std() / twap.std())
    assert out["sd_ratio_ci_low"] <= out["sd_ratio"] <= out["sd_ratio_ci_high"]
    assert out["twap_sd_vs_model"] == pytest.approx(twap.std() / 99.4)
    expected = (ac.mean() + 1.4e-3 * ac.var()) - (twap.mean() + 1.4e-3 * twap.var())
    assert out["mv_gap"] == pytest.approx(expected, rel=1e-9)
    assert out["mv_gap_ci_low"] <= out["mv_gap"] <= out["mv_gap_ci_high"]
    assert model_twap_sd_bps() == pytest.approx(99.40, abs=0.01)  # 1e4 * 0.004 * sqrt(6.175)


def test_replay_episodes_carry_an_exact_cost_decomposition():
    """§6.3 through the runner: IS = timing_exo + perm_cost + impact + fee, per episode."""
    from replay_synthetic import synthetic_bins

    from rl_execution.baselines import TWAP, AlmgrenChriss, SignalRule
    from rl_execution.replay import EpisodeStore
    from rl_execution.replay.runner import evaluate_block, replay_exec_config

    store = EpisodeStore.build(synthetic_bins(days=70))
    strategies = {"TWAP": TWAP(), "AlmgrenChriss": AlmgrenChriss(), "SignalRule": SignalRule(2.0)}
    out = evaluate_block(strategies, store, "validation", replay_exec_config(), {}, (0, 30))
    e = out["episodes"]
    total = e["timing_exo_bps"] + e["perm_cost_bps"] + e["market_impact_bps"] + e["fee_bps"]
    assert np.max(np.abs(e["implementation_shortfall_bps"] - total)) <= 1e-6
    assert len(e) == 3 * 60 and set(e["mirror"]) == {False, True}
    assert list(e[e["strategy"] == "TWAP"]["window"].head(4)) == [0, 0, 1, 1]
    twap = e[e["strategy"] == "TWAP"]
    pair = twap["timing_exo_bps"].to_numpy().reshape(-1, 2).sum(axis=1)
    assert np.max(np.abs(pair)) <= 1e-9  # a fixed schedule: the mirror cancels the timing
