"""The replay environment: simulator paths replayed through it reproduce the simulator.

F1 (parity) and F4 (mirror symmetry) of the real-data replay, plus the seed -> window
mapping, the mirror, the cost decomposition and the action-type guard.
"""

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from rl_execution.agents import AgentStrategy
from rl_execution.agents.base import BaseAgent
from rl_execution.backtest import evaluate, run_episode
from rl_execution.baselines import TWAP, AlmgrenChriss, SignalRule, WaitThenDump
from rl_execution.baselines.base import BaseStrategy
from rl_execution.config import ActionType, ExecutionConfig
from rl_execution.envs import ExecutionEnv
from rl_execution.envs.market import MarketSimulator
from rl_execution.experiments import get_regime
from rl_execution.replay import (
    EpisodeStore,
    ReplayExecutionEnv,
    ReplayMarketSimulator,
    cost_decomposition,
    mirror_paths,
)

TEST_BASE = 2_000_000
VALIDATION_BASE = 1_000_000


class LinearActor(BaseStrategy):
    """A small untrained policy whose action depends on every observation feature."""

    name = "LinearActor"

    def __init__(self, discrete: bool = False, seed: int = 0):
        rng = np.random.default_rng(seed)
        self.discrete = discrete
        self.w = rng.normal(size=7)
        self.W = rng.normal(size=(10, 7))

    def act(self, obs, info):
        x = np.asarray(obs, dtype=float)
        if self.discrete:
            return int(np.argmax(self.W @ x))
        return np.array([np.tanh(self.w @ x)], dtype=np.float32)


def _assert_same_episode(native_env, replay_env, make_strategy, native_seed, replay_seed):
    """Step both environments in lockstep, each with its own copy of the strategy: every
    observation, action and reward must agree."""
    a, b = make_strategy(), make_strategy()
    obs1, info1 = native_env.reset(seed=native_seed)
    obs2, info2 = replay_env.reset(seed=replay_seed)
    a.reset(native_env)
    b.reset(replay_env)
    assert np.array_equal(obs1, obs2)
    done = False
    while not done:
        act1, act2 = a.act(obs1, info1), b.act(obs2, info2)
        assert np.array_equal(act1, act2)
        obs1, r1, done, _, info1 = native_env.step(act1)
        obs2, r2, done2, _, info2 = replay_env.step(act2)
        assert abs(r1 - r2) <= 1e-12 and done == done2
        assert np.array_equal(obs1, obs2)
    s1, s2 = info1["episode_summary"], info2["episode_summary"]
    for key in ("objective_bps", "implementation_shortfall_bps", "risk_penalty_bps", "cum_reward"):
        assert abs(s1[key] - s2[key]) <= 1e-12, key


@pytest.mark.parametrize("regime", ["abm_ac_optimal", "signal_ic050", "high_vol"])
def test_f1_simulator_paths_replay_exactly(regime):
    """F1: the simulator's own markets, stored and replayed, reproduce it to 1e-12."""
    native_seeds = 7_000_000 + np.arange(200)  # any seeds: the replay only reads the store
    store = EpisodeStore.from_simulator(regime, native_seeds)
    ec = ExecutionConfig()
    native, replay = ExecutionEnv(get_regime(regime), ec), ReplayExecutionEnv(store, ec)
    strategies = [TWAP, AlmgrenChriss, lambda: SignalRule(beta=1.0), LinearActor]
    for make in strategies:
        for w, seed in enumerate(native_seeds):
            _assert_same_episode(native, replay, make, int(seed), TEST_BASE + w)


def test_f1_discrete_actions_replay_exactly():
    native_seeds = 7_000_000 + np.arange(50)
    store = EpisodeStore.from_simulator("signal_ic050", native_seeds)
    ec = ExecutionConfig(action_type=ActionType.DISCRETE)
    native, replay = ExecutionEnv(get_regime("signal_ic050"), ec), ReplayExecutionEnv(store, ec)
    assert replay.discrete
    for w, seed in enumerate(native_seeds):
        _assert_same_episode(
            native, replay, lambda: LinearActor(discrete=True), int(seed), TEST_BASE + w
        )


def test_whole_episodes_agree_through_the_backtest_engine():
    native_seeds = 7_000_000 + np.arange(20)
    store = EpisodeStore.from_simulator("signal_ic050", native_seeds)
    native, replay = ExecutionEnv(get_regime("signal_ic050")), ReplayExecutionEnv(store)
    for w, seed in enumerate(native_seeds):
        s1, h1, r1, p1 = run_episode(native, SignalRule(beta=1.0), seed=int(seed))
        s2, h2, r2, p2 = run_episode(replay, SignalRule(beta=1.0), seed=TEST_BASE + w)
        assert s1["objective_bps"] == s2["objective_bps"]
        np.testing.assert_array_equal(r1, r2)
        np.testing.assert_array_equal(p1, p2)
        pd.testing.assert_frame_equal(h1, h2)


def test_replay_is_independent_of_how_the_store_was_saved(tmp_path):
    store = EpisodeStore.from_simulator("high_vol", 7_000_000 + np.arange(20))
    store.save(tmp_path / "store")
    loaded = EpisodeStore.load(tmp_path / "store")
    assert loaded.fingerprint() == store.fingerprint()
    a = evaluate(lambda: ReplayExecutionEnv(store), AlmgrenChriss(), 40, TEST_BASE, antithetic=True)
    b = evaluate(
        lambda: ReplayExecutionEnv(loaded), AlmgrenChriss(), 40, TEST_BASE, antithetic=True
    )
    assert [m["objective_bps"] for m in a.episode_metrics] == [
        m["objective_bps"] for m in b.episode_metrics
    ]


def test_fingerprint_changes_with_any_path_value():
    store = EpisodeStore.from_simulator("abm_ac_optimal", 7_000_000 + np.arange(5))
    arrays = {k: np.array(v) for k, v in store.arrays("test").items()}
    arrays["mid"][3, 7] += 1e-9
    other = EpisodeStore(store.base_config, {"test": (store.frame("test"), arrays)})
    same = EpisodeStore(store.base_config, {"test": (store.frame("test"), store.arrays("test"))})
    assert other.fingerprint() != same.fingerprint()
    assert same.fingerprint() != store.fingerprint()  # the build arguments are hashed too


def test_seeds_name_windows_and_never_wrap():
    store = EpisodeStore.from_simulator("abm_ac_optimal", 7_000_000 + np.arange(3))
    assert store.locate(TEST_BASE) == ("test", 0)
    assert store.locate(TEST_BASE + 2) == ("test", 2)
    with pytest.raises(IndexError):
        store.locate(TEST_BASE + 3)  # past the end of the split
    with pytest.raises(IndexError):
        store.locate(VALIDATION_BASE)  # no validation split in this store
    with pytest.raises(IndexError):
        store.locate(5)  # in no block
    env = ReplayExecutionEnv(store)
    with pytest.raises(IndexError):
        env.reset(seed=TEST_BASE + 3)
    with pytest.raises(ValueError):
        env.reset()  # the seed names the window, so it is required


def test_both_splits_are_addressed_by_their_own_seed_blocks():
    sim = EpisodeStore.from_simulator("abm_ac_optimal", 7_000_000 + np.arange(4))
    arrays = sim.arrays("test")
    first = {k: v[:1] for k, v in arrays.items()}
    rest = {k: v[1:] for k, v in arrays.items()}
    frame = sim.frame("test")
    store = EpisodeStore(
        sim.base_config,
        {"validation": (frame.iloc[:1], first), "test": (frame.iloc[1:], rest)},
    )
    assert (store.n("validation"), store.n("test")) == (1, 3)
    assert store.locate(VALIDATION_BASE) == ("validation", 0)
    with pytest.raises(IndexError):
        store.locate(VALIDATION_BASE + 1)
    _, val0 = store.episode("validation", 0)
    _, test0 = store.episode("test", 0)
    np.testing.assert_array_equal(val0.mid, arrays["mid"][0])
    np.testing.assert_array_equal(test0.mid, arrays["mid"][1])


def test_mirror_reflects_the_path_and_swaps_the_book():
    store = EpisodeStore.from_simulator("signal_ic050", 7_000_000 + np.arange(2))
    _, p = store.episode("test", 1)
    _, m = store.episode("test", 1, mirror=True)
    np.testing.assert_allclose(m.mid, 2 * p.mid[0] - p.mid, rtol=0, atol=1e-12)
    assert m.mid[0] == p.mid[0]
    np.testing.assert_array_equal(m.imbalance, -p.imbalance)
    np.testing.assert_array_equal(m.depth_bid, p.depth_ask)
    np.testing.assert_array_equal(m.depth_ask, p.depth_bid)
    np.testing.assert_array_equal(m.sigma, p.sigma)
    np.testing.assert_array_equal(mirror_paths(m).mid, p.mid)

    env = ReplayExecutionEnv(store)
    env.reset(seed=TEST_BASE + 1, options={"antithetic": True})
    assert env.episode_info == {"split": "test", "window": 1, "mirror": True}
    np.testing.assert_array_equal(env.market.paths.mid, m.mid)


def test_a_noiseless_store_quotes_a_flat_symmetric_book():
    store = EpisodeStore.from_simulator(
        "abm_ac_optimal", 7_000_000 + np.arange(2), depth_noise=False
    )
    cfg, paths = store.episode("test", 0)
    assert paths.depth_bid.shape == (22, cfg.n_levels)
    assert np.all(paths.depth_bid == 1.0) and np.all(paths.depth_ask == 1.0)


def _decomposed(results, store, sign=1):
    """Per-episode (IS, timing, perm, impact, fee) of an antithetic evaluation on ``store``."""
    rows = []
    for i, (summary, schedule, metrics) in enumerate(
        zip(results.summaries, results.schedules, results.episode_metrics)
    ):
        cfg, paths = store.episode("test", i // 2, mirror=bool(i % 2))
        timing, perm = cost_decomposition(
            schedule, paths.mid, cfg.permanent_impact, summary["total_inventory"], sign
        )
        notional = summary["arrival_price"] * summary["total_inventory"]
        fee = summary["total_commission"] * 1e4 / notional
        rows.append(
            {
                "IS": metrics["implementation_shortfall_bps"],
                "timing": timing,
                "perm": perm,
                "impact": metrics["market_impact_bps"],
                "fee": fee,
            }
        )
    return pd.DataFrame(rows)


@pytest.mark.parametrize("strategy", [TWAP(), AlmgrenChriss(), SignalRule(beta=2.0), LinearActor()])
def test_shortfall_splits_into_timing_permanent_impact_and_fees(strategy):
    """§6.3: IS = timing_exo + perm_cost + impact_cost + commission, per episode."""
    store = EpisodeStore.from_simulator("signal_ic050", 7_000_000 + np.arange(40))
    res = evaluate(lambda: ReplayExecutionEnv(store), strategy, 80, TEST_BASE, antithetic=True)
    d = _decomposed(res, store)
    total = d["timing"] + d["perm"] + d["impact"] + d["fee"]
    assert np.max(np.abs(d["IS"] - total)) <= 1e-6


@pytest.mark.parametrize("strategy", [TWAP(), AlmgrenChriss(), WaitThenDump()])
def test_f4_a_mirror_pair_cancels_the_timing_cost_of_a_fixed_schedule(strategy):
    """F4: on a symmetric book, mirroring a window negates what the path did to a schedule."""
    cfg = replace(get_regime("abm_ac_optimal"), imbalance_strength=0.0)
    store = EpisodeStore.from_simulator(cfg, 7_000_000 + np.arange(60), depth_noise=False)
    res = evaluate(lambda: ReplayExecutionEnv(store), strategy, 120, TEST_BASE, antithetic=True)
    d = _decomposed(res, store)
    a, b = d.iloc[0::2].reset_index(drop=True), d.iloc[1::2].reset_index(drop=True)
    assert np.max(np.abs(a["timing"] + b["timing"])) <= 1e-9
    assert np.max(np.abs(a["perm"] - b["perm"])) <= 1e-9
    assert np.max(np.abs(a["impact"] - b["impact"])) <= 1e-9
    costs = a[["perm", "impact", "fee"]].sum(axis=1) + b[["perm", "impact", "fee"]].sum(axis=1)
    assert np.max(np.abs(a["IS"] + b["IS"] - costs)) <= 1e-9
    assert d["timing"].abs().max() > 1.0  # the path itself moved the cost


def test_a_mirrored_sell_is_a_buy_on_the_original_window():
    store = EpisodeStore.from_simulator("signal_ic050", 7_000_000 + np.arange(30))
    # (a proportional fee is charged on different notionals, so it is left out here)
    sell = ReplayExecutionEnv(store, ExecutionConfig(commission_bps=0.0))
    buy = ReplayExecutionEnv(store, ExecutionConfig(side="buy", commission_bps=0.0))
    for w in range(30):
        s, *_ = run_episode(sell, TWAP(), seed=TEST_BASE + w, options={"antithetic": True})
        b, *_ = run_episode(buy, TWAP(), seed=TEST_BASE + w)
        assert s["implementation_shortfall_bps"] == pytest.approx(
            b["implementation_shortfall_bps"], abs=1e-9
        )


class _DiscreteAgent(BaseAgent):
    action_type = ActionType.DISCRETE

    def predict(self, obs, deterministic=True):
        return 4


def test_the_action_type_guard_still_fires_in_a_replay():
    store = EpisodeStore.from_simulator("abm_ac_optimal", 7_000_000 + np.arange(2))
    env = ReplayExecutionEnv(store)  # continuous
    env.reset(seed=TEST_BASE)
    with pytest.raises(ValueError, match="discrete action space"):
        AgentStrategy(_DiscreteAgent(), "DQN/s0").reset(env)


def test_the_hook_builds_the_usual_market_in_the_native_env():
    env = ExecutionEnv()
    env.reset(seed=3)
    assert type(env.market) is MarketSimulator
    store = EpisodeStore.from_simulator("abm_ac_optimal", [3])
    replay = ReplayExecutionEnv(store)
    replay.reset(seed=TEST_BASE)
    assert isinstance(replay.market, ReplayMarketSimulator)
    with pytest.raises(ValueError, match="horizon"):
        short = replace(store.episode("test", 0)[1])
        short.mid, short.sigma = short.mid[:5], short.sigma[:4]
        ReplayMarketSimulator(store.base_config, short).reset(horizon=20)
