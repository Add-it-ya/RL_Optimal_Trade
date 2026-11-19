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


def test_the_equivalence_pvalue_matches_the_interval_rule():
    tight = np.random.default_rng(0).normal(0.1, 0.1, 5000)  # 95% interval ~[-0.1, 0.3]
    assert rs.inside(rs.percentile_ci(tight)) == "inside" and rs.tost_pvalue(tight) < 0.05
    wide = np.random.default_rng(1).normal(0.3, 0.2, 5000)  # ~[-0.1, 0.7]
    assert rs.inside(rs.percentile_ci(wide)) == "inconclusive" and rs.tost_pvalue(wide) > 0.05


def _rule_episodes(gap=0.1, timing=0.0, n=3000, seeds=(0, 1, 2)):
    rng = np.random.default_rng(0)
    base, timing_base, dates = rng.normal(30, 50, n), rng.normal(0, 40, n), np.arange(n) // 30
    rows = []

    def add(name, agent, seed, j, t):
        rows.append(
            pd.DataFrame(
                {
                    "regime": "real",
                    "strategy": name,
                    "agent": agent,
                    "seed": seed,
                    "episode": np.arange(n),
                    "date": dates,
                    "objective_bps": j,
                    "timing_exo_bps": t,
                }
            )
        )

    add("AlmgrenChriss", "AlmgrenChriss", np.nan, base, timing_base)
    for s in seeds:
        add(
            f"VecPPO@e1t_C/s{s}",
            "VecPPO@e1t_C",
            float(s),
            base + gap + rng.normal(0, 0.5, n),
            timing_base + timing + rng.normal(0, 0.5, n),
        )
    return pd.concat(rows, ignore_index=True)


RISK = {
    "sd_ratio": 0.73,
    "sd_ratio_ci_low": 0.70,
    "sd_ratio_ci_high": 0.76,
    "twap_sd_vs_model": 1.10,
    "twap_sd_vs_model_ci_low": 1.05,
    "twap_sd_vs_model_ci_high": 1.15,
    "mv_gap": -3.0,
    "mv_gap_ci_low": -4.0,
    "mv_gap_ci_high": -2.0,
    "mv_gap_p": 0.001,
}


def test_reading_rules_apply_the_preregistered_bars(tmp_path):
    from rl_execution.replay.report import reading_rules

    (tmp_path / "e1t_C").mkdir()
    pd.DataFrame(
        {"agent": "VecPPO", "seed": [0, 1, 2], "vs_AlmgrenChriss": [0.05, 0.10, 0.15]}
    ).to_csv(tmp_path / "e1t_C" / "per_seed.csv", index=False)
    comparison = pd.DataFrame(
        {"strategy": ["VecPPO@e1t_C"], "n_degenerate": [0], "L1_vs_AC": [0.04]}
    )
    rules = reading_rules(
        _rule_episodes(gap=0.1), comparison, RISK, sim_root=tmp_path, p3b_reference=1.05
    ).set_index("rule")
    assert rules.loc["P1", "verdict"] == "transfers"
    assert rules.loc["P1", "value"] == pytest.approx(0.1, abs=0.03)
    assert rules.loc["P1b", "value"] == pytest.approx(0.0, abs=0.03)
    assert rules.loc["P1b", "verdict"] == "not flagged"
    assert rules.loc["P2", "verdict"] == "pass"
    assert rules.loc["P3a", "verdict"] == "risk reduction holds"
    assert rules.loc["P3b", "verdict"] == "risk scale stable"  # 1.10 / 1.05 = 1.048
    assert rules.loc["P4", "verdict"].startswith("negative")
    assert rules.loc["P5", "verdict"] == "covers 0"
    assert rules["p_holm"].notna().sum() == 3  # P1, P4, P5 of the headline policy

    far = reading_rules(_rule_episodes(gap=1.5, timing=-2.0), comparison, RISK, tmp_path)
    far = far.set_index("rule")
    assert far.loc["P1", "verdict"] == "does not transfer"
    assert far.loc["P1b", "verdict"] == "flagged"
    assert far.loc["P5", "verdict"].startswith("below 0")
    assert far.loc["P3b", "verdict"] == "reference value (validation)"
    degenerate = comparison.assign(n_degenerate=[2])
    assert (
        reading_rules(_rule_episodes(), degenerate, None).set_index("rule").loc["P2", "verdict"]
        == "fail"
    )


def test_signal_value_pairs_real_and_shuffled_runs():
    from rl_execution.replay.report import signal_value

    real = _rule_episodes(gap=0.0)
    shuffled = real.copy()
    worse = shuffled["agent"] == "VecPPO@e1t_C"
    shuffled.loc[worse, "objective_bps"] += 0.3  # the real signal saves 0.3 bps
    table = signal_value(real, shuffled).set_index("strategy")
    assert table.loc["VecPPO@e1t_C", "value"] == pytest.approx(0.3)
    assert table.loc["VecPPO@e1t_C", "ci_low"] > 0
    assert (
        table.loc["AlmgrenChriss", "value"] == 0.0 and table.loc["AlmgrenChriss", "p_value"] == 1.0
    )
