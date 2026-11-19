"""The batched replay engine reproduces the numpy replay, episode by episode.

GPU checks run only when asked for (``RLX_TEST_CUDA=1``, set by the lab scripts), so the
suite never claims a GPU it was not meant to use.
"""

import json
import os

import numpy as np
import pandas as pd
import pytest
import torch
from replay_synthetic import synthetic_bins, write_dataset

from rl_execution.agents import AgentStrategy
from rl_execution.agents.dqn import DQNAgent
from rl_execution.agents.ppo import PPOAgent
from rl_execution.cli import main
from rl_execution.config import ActionType, ExecutionConfig
from rl_execution.envs import ExecutionEnv
from rl_execution.replay import EpisodeStore
from rl_execution.replay.batched import (
    evaluate_batched,
    fit_signal_rule_batched,
    fraction_to_action,
    resolve_device,
)
from rl_execution.replay.runner import (
    METRICS,
    evaluate_block,
    fit_signal_rule,
    replay_baselines,
    replay_exec_config,
    window_blocks,
)
from rl_execution.vec.ppo import ActorCritic, TorchPolicyAgent

COLUMNS = list(METRICS) + ["timing_exo_bps", "perm_cost_bps", "fee_bps"]
DEVICES = ["cpu"] + (
    ["cuda"] if os.environ.get("RLX_TEST_CUDA") == "1" and torch.cuda.is_available() else []
)


@pytest.fixture(scope="module")
def bins():
    return synthetic_bins(days=70)


def _compare(strategies, store, types, device, tol_rules=1e-9, tol_policies=1e-5, block=20):
    """Max per-episode difference of every column, per strategy, numpy vs batched."""
    ec = replay_exec_config()
    blocks = window_blocks(store.n("validation"), block)
    numpy_blocks = [evaluate_block(strategies, store, "validation", ec, types, b) for b in blocks]
    batched_blocks = evaluate_batched(
        strategies, store, "validation", ec, types, blocks, device=device, chunk_windows=30
    )
    assert len(numpy_blocks) == len(batched_blocks)
    for nb, bb in zip(numpy_blocks, batched_blocks):
        a, b = nb["episodes"], bb["episodes"]
        assert list(a.columns) == list(b.columns)
        keys = ["regime", "strategy", "agent", "episode", "window", "mirror", "symbol", "date"]
        pd.testing.assert_frame_equal(a[keys], b[keys])
        for name in strategies:
            tol = tol_policies if name.endswith("/s0") and "DQN" not in name else tol_rules
            x, y = a[a["strategy"] == name], b[b["strategy"] == name]
            for col in COLUMNS:
                diff = np.max(np.abs(x[col].to_numpy() - y[col].to_numpy()))
                assert diff <= tol, (name, col, diff)
            sched = np.max(np.abs(nb["schedule_sums"][name] - bb["schedule_sums"][name]))
            assert sched <= max(tol, 1e-9) * 1e4, (name, "schedule", sched)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("mode", ["normalised", "raw_seasonal"])
def test_batched_baselines_match_numpy_episode_by_episode(bins, mode, device):
    if mode == "normalised":
        store = EpisodeStore.build(bins)
    else:
        store = EpisodeStore.build(bins, mode="raw", seasonal=True, liquidity="default")
    strategies = replay_baselines(seasonal=True)
    strategies["SignalRule"].beta = 2.0
    _compare(strategies, store, {}, device)


@pytest.mark.parametrize("device", DEVICES)
def test_batched_policies_match_numpy(bins, device):
    """Trained-policy inference runs on the whole batch: float32 rounding apart, the same."""
    store = EpisodeStore.build(bins)
    torch.manual_seed(0)
    discrete = ExecutionEnv(exec_config=ExecutionConfig(action_type=ActionType.DISCRETE))
    strategies = {
        "VecPPO/s0": AgentStrategy(TorchPolicyAgent(ActorCritic()), "VecPPO/s0"),
        "DoubleDQN/s0": AgentStrategy(DQNAgent(discrete, double=True, seed=0), "DoubleDQN/s0"),
        "PPO/s0": AgentStrategy(PPOAgent(ExecutionEnv(), seed=0), "PPO/s0"),
    }
    _compare(strategies, store, {"DoubleDQN/s0": ActionType.DISCRETE}, device)


def test_batched_engine_on_simulator_paths_with_book_noise():
    """With the simulator's own (noisy) books the engines still agree: depth and spread
    noise, swapped book sides in the mirror and per-step volatility all carried over."""
    store = EpisodeStore.from_simulator("high_vol", 7_000_000 + np.arange(40), split="validation")
    strategies = replay_baselines(seasonal=True)
    strategies["SignalRule"].beta = 1.0
    _compare(strategies, store, {}, "cpu")


def test_fraction_to_action_matches_the_environment():
    env = ExecutionEnv()
    env.reset(seed=0)
    for t, steps in ((0, 20), (7, 13), (18, 2), (19, 1)):
        env.t = t
        fractions = np.array([0.0, 0.01, 1 / steps, 0.37, 0.9999, 1.0])
        expected = np.array([env.fraction_to_action(f)[0] for f in fractions], dtype=np.float64)
        got = fraction_to_action(torch.as_tensor(fractions, dtype=torch.float64), steps)
        np.testing.assert_allclose(got.numpy(), expected, rtol=0, atol=1e-7)


def test_the_batched_signal_rule_fit_picks_the_same_coefficient(bins):
    store = EpisodeStore.build(bins)
    ec = replay_exec_config()
    a, b = replay_baselines()["SignalRule"], replay_baselines()["SignalRule"]
    scores_numpy = fit_signal_rule(a, store, ec, n_windows=20)
    scores_batched = fit_signal_rule_batched(b, store, ec, n_windows=20)
    assert a.beta == b.beta
    for beta, value in scores_numpy.items():
        assert scores_batched[beta] == pytest.approx(value, abs=1e-9)


def test_auto_device_and_unknown_strategies():
    assert resolve_device("cpu").type == "cpu"
    assert resolve_device("auto").type in ("cpu", "cuda")
    from rl_execution.baselines import VWAP
    from rl_execution.replay.batched import batched

    with pytest.raises(TypeError):
        batched(VWAP())


def test_rlx_replay_engines_write_the_same_tables(tmp_path, bins):
    write_dataset(tmp_path / "data", bins)
    common = ["replay", "--data-dir", str(tmp_path / "data"), "--fit-windows", "10"]
    main(common + ["--out", str(tmp_path / "numpy")])
    main(common + ["--engine", "batched", "--out", str(tmp_path / "batched")])
    a = pd.read_parquet(tmp_path / "numpy" / "episodes.parquet")
    b = pd.read_parquet(tmp_path / "batched" / "episodes.parquet")
    pd.testing.assert_frame_equal(a, b, check_exact=False, rtol=0, atol=1e-9)
    s1 = pd.read_csv(tmp_path / "numpy" / "schedules.csv")
    s2 = pd.read_csv(tmp_path / "batched" / "schedules.csv")
    pd.testing.assert_frame_equal(s1, s2, check_exact=False, rtol=0, atol=1e-12)
    m1 = json.loads((tmp_path / "numpy" / "meta.json").read_text())
    m2 = json.loads((tmp_path / "batched" / "meta.json").read_text())
    assert m1["params"] == m2["params"] and m1["store_fingerprint"] == m2["store_fingerprint"]
    assert (m1["engine"], m2["engine"], m2["device"]) == ("numpy", "batched", "cpu")
