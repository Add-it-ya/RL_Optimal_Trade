import numpy as np
import pytest

from rl_execution.backtest import compare_strategies, evaluate, run_episode
from rl_execution.baselines import (
    TWAP,
    VWAP,
    AlmgrenChriss,
    DumpAtStart,
    SignalRule,
    WaitThenDump,
    make_baseline,
)
from rl_execution.config import (
    ActionType,
    ExecutionConfig,
    MarketConfig,
    RewardConfig,
    ac_risk_aversion,
)
from rl_execution.envs import ExecutionEnv
from rl_execution.experiments.regimes import get_regime
from rl_execution.metrics.stats import paired_bootstrap_ci

ALL = [TWAP, VWAP, AlmgrenChriss, DumpAtStart, WaitThenDump, SignalRule]


def make_env(action_type=ActionType.CONTINUOUS, market=None):
    return ExecutionEnv(market or MarketConfig(), ExecutionConfig(action_type=action_type))


def _schedule(strategy, seed=0, **kwargs):
    _, hist, _, _ = run_episode(make_env(**kwargs), strategy, seed=seed)
    return hist["shares"].to_numpy() / 10_000.0


@pytest.mark.parametrize("cls", ALL)
@pytest.mark.parametrize("action_type", [ActionType.CONTINUOUS, ActionType.DISCRETE])
def test_baseline_executes_full_inventory(cls, action_type):
    summary, _, _, _ = run_episode(make_env(action_type), cls(), seed=0)
    assert summary["unexecuted_shares"] == pytest.approx(0.0, abs=1e-6)
    assert np.isfinite(summary["objective_bps"])


def test_twap_is_uniform():
    assert np.allclose(_schedule(TWAP()), 1.0 / 20, rtol=1e-6)


def test_dump_at_start_is_one_block():
    assert _schedule(DumpAtStart()) == pytest.approx([1.0])


def test_wait_then_dump_trades_only_on_the_last_step():
    sched = _schedule(WaitThenDump())
    assert len(sched) == 20
    assert np.allclose(sched[:-1], 0.0) and sched[-1] == pytest.approx(1.0)


# =============================================================== Almgren-Chriss
def test_almgren_chriss_matches_the_reward_risk_aversion():
    env = make_env()
    env.reset(seed=0)
    matched, explicit = AlmgrenChriss(), AlmgrenChriss(
        ac_risk_aversion(env.market_config, env.exec_config)
    )
    matched.reset(env)
    explicit.reset(env)
    assert np.allclose(matched.trades, explicit.trades)
    assert matched.trades.sum() == pytest.approx(env.total_inventory, rel=1e-9)
    assert np.all(np.diff(matched.trades) <= 1e-9)  # risk-averse => front-loaded
    assert matched.trades[0] > 2.0 * env.total_inventory / env.horizon


def test_almgren_chriss_schedule_is_followed_exactly():
    env = make_env()
    ac = AlmgrenChriss()
    _, hist, _, _ = run_episode(env, ac, seed=1)
    assert np.allclose(hist["shares"].to_numpy(), ac.trades, rtol=1e-4)


def test_almgren_chriss_reduces_to_twap_without_risk():
    ac = AlmgrenChriss(risk_aversion=0.0)
    env = make_env()
    env.reset(seed=0)
    ac.reset(env)
    assert np.allclose(ac.trades, ac.trades[0], rtol=1e-6)


def test_almgren_chriss_is_best_on_the_objective_in_its_own_world():
    """E1 sanity check: with no signal and linear impact, AC beats every null on J.

    Antithetic pairs make the paired differences nearly deterministic for fixed schedules,
    so a modest number of episodes gives intervals well clear of zero.
    """
    market = get_regime("abm_ac_optimal")
    strategies = {
        "AlmgrenChriss": AlmgrenChriss(),
        "TWAP": TWAP(),
        "DumpAtStart": DumpAtStart(),
        "WaitThenDump": WaitThenDump(),
    }
    results = compare_strategies(
        lambda: ExecutionEnv(market), strategies, n_episodes=100, progress=False, antithetic=True
    )

    def objective(name):
        return np.array([m["objective_bps"] for m in results[name].episode_metrics])

    ac = objective("AlmgrenChriss")
    for rival in ("TWAP", "DumpAtStart", "WaitThenDump"):
        lo, hi = paired_bootstrap_ci(objective(rival), ac, n_boot=2_000, rng=0, block=2)
        assert lo > 0, f"AC should beat {rival} on the objective, CI ({lo:.2f}, {hi:.2f})"


# =============================================================== SignalRule
def test_signal_rule_slows_down_when_waiting_pays():
    env = make_env()
    obs, _ = env.reset(seed=0)
    rule = SignalRule(beta=2.0)
    rule.reset(env)
    calm, favourable, adverse = obs.copy(), obs.copy(), obs.copy()
    calm[3], favourable[3], adverse[3] = 0.0, 0.3, -0.3
    pace = rule._decide_fraction(calm, {})
    assert rule._decide_fraction(favourable, {}) < pace < rule._decide_fraction(adverse, {})


def test_signal_rule_with_zero_beta_is_almgren_chriss():
    assert np.allclose(_schedule(SignalRule(beta=0.0)), _schedule(AlmgrenChriss()), rtol=1e-4)


def test_signal_rule_fit_picks_the_best_beta_on_validation_seeds():
    factory = lambda: ExecutionEnv(MarketConfig())  # noqa: E731
    rule = SignalRule()
    rule.fit(factory, n_episodes=40, base_seed=500, betas=(0.0, 2.0))
    assert rule.beta in (0.0, 2.0)
    scores = {
        b: evaluate(factory, SignalRule(beta=b), 40, 500).aggregate["objective_bps_mean"]
        for b in (0.0, 2.0)
    }
    assert rule.beta == min(scores, key=scores.get)
    assert rule.params()["beta"] == rule.beta


def test_signal_rule_is_ac_without_a_signal():
    """With no alpha the fitted rule cannot do better than AC by timing; beta=0 must win
    or tie on the validation objective (up to noise from the book's imbalance)."""
    market = MarketConfig(imbalance_alpha=0.0)
    factory = lambda: ExecutionEnv(market)  # noqa: E731
    rule = SignalRule()
    rule.fit(factory, n_episodes=60, base_seed=700, betas=(0.0, 5.0))
    assert rule.beta == 0.0


# =============================================================== factory
def test_factory():
    assert isinstance(make_baseline("twap"), TWAP)
    assert isinstance(make_baseline("AC", risk_aversion=1e-7), AlmgrenChriss)
    assert isinstance(make_baseline("wait-then-dump"), WaitThenDump)
    assert isinstance(make_baseline("DumpAtStart"), DumpAtStart)
    with pytest.raises(KeyError):
        make_baseline("nonexistent")


def test_reward_config_round_trip_ignores_retired_fields():
    """Old configs carried temp_impact_penalty / unexecuted_penalty; they are ignored."""
    rc = RewardConfig.from_dict({"risk_aversion": 2e-3, "temp_impact_penalty": 1.0})
    assert rc.risk_aversion == 2e-3


# --------------------------------------------------------------------------- time-varying AC
from rl_execution.baselines import AlmgrenChrissTV  # noqa: E402
from rl_execution.baselines.almgren_chriss import (  # noqa: E402
    optimal_holdings,
    time_varying_holdings,
)


@pytest.mark.parametrize("regime", ["abm_ac_optimal", "low_vol", "deep", "normal_liquidity"])
def test_almgren_chriss_tv_is_almgren_chriss_at_constant_volatility(regime):
    market, ec = get_regime(regime), ExecutionConfig()
    lam = ac_risk_aversion(market, ec)
    closed, kappa = optimal_holdings(market, 20, 10_000.0, lam)
    solved = time_varying_holdings(market, 20, 10_000.0, lam, np.full(19, market.volatility))
    assert kappa > 0
    assert np.max(np.abs(solved - closed)) <= 1e-10 * 10_000.0
    env = ExecutionEnv(market, ec)
    for seed in range(3):
        _, h1, _, _ = run_episode(env, AlmgrenChriss(), seed=seed)
        _, h2, _, _ = run_episode(env, AlmgrenChrissTV(), seed=seed)
        assert np.max(np.abs(h1["shares"].to_numpy() - h2["shares"].to_numpy())) <= 1e-6


def test_almgren_chriss_tv_falls_back_to_twap_like_the_closed_form():
    market = get_regime("abm_ac_optimal")
    twap = 10_000.0 * (1 - np.arange(21) / 20)
    np.testing.assert_array_equal(time_varying_holdings(market, 20, 1e4, 0.0, np.ones(19)), twap)
    no_temp = MarketConfig(temporary_impact=0.0)
    np.testing.assert_array_equal(time_varying_holdings(no_temp, 20, 1e4, 1e-3, np.ones(19)), twap)


def _stormy(profile_steps=(8, 14), factor=3.0):
    sigma = np.full(21, 0.004)
    sigma[profile_steps[0] : profile_steps[1]] *= factor
    return sigma


def test_almgren_chriss_tv_sells_ahead_of_a_volatile_stretch():
    market = get_regime("abm_ac_optimal")
    lam = ac_risk_aversion(market, ExecutionConfig())
    calm = time_varying_holdings(market, 20, 1e4, lam, np.full(19, 0.004))
    stormy = time_varying_holdings(market, 20, 1e4, lam, _stormy()[:19])
    assert stormy[0] == 1e4 and stormy[-1] == 0.0
    assert np.all(np.diff(stormy) <= 1e-9)  # still a steady sell-down
    assert stormy[9] < calm[9]  # x_9 is what is carried through step 8, the first stormy one
    assert (calm[1] - calm[9]) < (stormy[1] - stormy[9])  # more sold before the storm


def test_almgren_chriss_tv_beats_almgren_chriss_when_the_volatility_profile_is_known():
    """A deterministic volatility profile, injected through a replay store."""
    from rl_execution.replay import EpisodeStore, ReplayExecutionEnv

    sim = EpisodeStore.from_simulator(
        "abm_ac_optimal", 7_000_000 + np.arange(150), depth_noise=False
    )
    arrays = {k: np.array(v) for k, v in sim.arrays("test").items()}
    profile = _stormy(factor=2.5)
    moves = np.diff(arrays["mid"], axis=1) * (profile / 0.004)  # each step at its own volatility
    arrays["mid"] = np.concatenate(
        [arrays["mid"][:, :1], arrays["mid"][:, :1] + np.cumsum(moves, axis=1)], axis=1
    )
    arrays["sigma"] = np.tile(profile, (arrays["mid"].shape[0], 1))
    store = EpisodeStore(sim.base_config, {"test": (sim.frame("test"), arrays)})
    j = {}
    for strategy in (AlmgrenChriss(), AlmgrenChrissTV()):
        res = evaluate(lambda: ReplayExecutionEnv(store), strategy, 300, 2_000_000, antithetic=True)
        j[strategy.name] = np.array([m["objective_bps"] for m in res.episode_metrics])
    gap = j["AlmgrenChrissTV"] - j["AlmgrenChriss"]
    assert gap.mean() < -1.0
    lo, hi = paired_bootstrap_ci(j["AlmgrenChrissTV"], j["AlmgrenChriss"], block=2, rng=0)
    assert hi < 0
    assert isinstance(make_baseline("actv"), AlmgrenChrissTV)
