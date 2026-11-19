"""Batched replay: every window of a split at once, on a CPU or a GPU.

The numpy replay (:func:`rl_execution.replay.runner.evaluate_block`) runs one episode at a
time through the reference environment.  Its cost is Python overhead per step, not
arithmetic: on a laptop, scoring 45 strategies on 60,000 episodes takes most of a day.  This
engine replays the same windows through
:class:`~rl_execution.vec.torch_env.BatchedExecutionEnv` -- the reference environment's
book, fills, impact, reward and observation written as tensor operations and checked
against it step by step in ``tests/test_vec_env.py`` -- in float64, with

* the baselines restated as batched rules that make the same decisions and send the
  environment the same float32 actions as their numpy versions; and
* the trained policies (VecPPO actors, Stable-Baselines3 PPO, DQN / Double DQN) evaluated on
  the whole batch at once.

Episodes are laid out as :func:`~rl_execution.backtest.evaluate` lays them out with
``antithetic=True``: window ``w`` is episode ``2w`` and its mirror image ``2w + 1``.  The
output has exactly the shape of the numpy engine's, so every table, statistic and report is
shared.  ``tests/test_replay_batched.py`` checks the two engines episode by episode: rule
based strategies agree to rounding (1e-9 bps), trained policies to the last bits of float32
inference.
"""

from __future__ import annotations

import copy
import math
from dataclasses import replace
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np
import torch

from rl_execution.agents.base import AgentStrategy
from rl_execution.baselines import (
    TWAP,
    AlmgrenChriss,
    AlmgrenChrissTV,
    DumpAtStart,
    SignalRule,
    WaitThenDump,
)
from rl_execution.baselines.almgren_chriss import optimal_holdings, time_varying_holdings
from rl_execution.config import ActionType, ExecutionConfig, ac_risk_aversion
from rl_execution.replay.costs import cost_decomposition
from rl_execution.replay.episodes import OVERRIDES, EpisodeStore
from rl_execution.vec.torch_env import BatchedExecutionEnv, BatchPaths

DTYPE = torch.float64


def resolve_device(device: Union[str, torch.device] = "cpu") -> torch.device:
    """``"auto"`` -> a CUDA device when one is visible, else the CPU."""
    if str(device) == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device)


# --------------------------------------------------------------------------- inputs
class BatchInputs:
    """The paths and per-episode markets of windows ``start..stop`` of a split.

    Episode ``2(w - start)`` is window ``w`` and ``2(w - start) + 1`` its mirror image (with
    ``mirror``); the arithmetic of the mirror is :func:`~rl_execution.replay.episodes.
    mirror_paths`'s, element by element.
    """

    def __init__(
        self,
        store: EpisodeStore,
        split: str,
        window_range: Tuple[int, int],
        mirror: bool = True,
        device: Union[str, torch.device] = "cpu",
    ) -> None:
        start, stop = (int(v) for v in window_range)
        self.store, self.split, self.start, self.stop = store, split, start, stop
        self.device = resolve_device(device)
        per = 2 if mirror else 1
        self.per_window = per
        self.windows = np.repeat(np.arange(start, stop), per)
        self.mirrored = np.tile(np.array([False, True][:per]), stop - start)
        a = store.arrays(split)
        m = self.mirrored
        mid = a["mid"][self.windows].copy()
        mid[m] = 2.0 * mid[m, :1] - mid[m]
        imbalance = a["imbalance"][self.windows].copy()
        imbalance[m] = -imbalance[m]
        levels = int(store.base_config.n_levels)
        if "depth_bid" in a:
            bid, ask = a["depth_bid"][self.windows].copy(), a["depth_ask"][self.windows].copy()
            bid[m], ask[m] = ask[m].copy(), bid[m].copy()
        else:
            bid = np.ones((mid.shape[0], mid.shape[1], levels))
            ask = bid.copy()
        self.exogenous_mid = mid  # numpy, for the cost decomposition
        self.sigma = a["sigma"][self.windows]
        self.configs = [store.window_config(split, w) for w in range(start, stop)]
        frame = store.frame(split).iloc[start:stop]
        self.overrides = {
            k: frame[k].to_numpy(dtype=float)[self.windows - start] for k in OVERRIDES
        }

        def t(x: np.ndarray) -> torch.Tensor:
            return torch.as_tensor(np.ascontiguousarray(x), dtype=DTYPE, device=self.device)

        self.paths = BatchPaths(
            mid=t(mid),
            sigma=t(self.sigma),
            imbalance=t(imbalance),
            spread=t(a["spread"][self.windows]),
            depth_bid=t(bid),
            depth_ask=t(ask),
        )

    @property
    def n(self) -> int:
        return int(self.windows.size)

    def config_of(self, episode: int):
        """The market configuration of an episode (its window's)."""
        return self.configs[int(self.windows[episode]) - self.start]

    def make_env(self, exec_config: ExecutionConfig) -> BatchedExecutionEnv:
        env = BatchedExecutionEnv(
            self.n, self.store.base_config, exec_config, device=self.device, dtype=DTYPE
        )
        for name, values in self.overrides.items():
            env.market.p[name] = torch.as_tensor(values, dtype=DTYPE, device=self.device)
        return env


# --------------------------------------------------------------------------- actions
def fraction_to_action(fraction: torch.Tensor, steps_left: int) -> torch.Tensor:
    """:meth:`ExecutionEnv.fraction_to_action` (continuous) over a batch.

    Rounds to float32 as the numpy environment's actions are, then back to float64 for the
    batched environment, so both see the same action.
    """
    n = int(steps_left)
    multiplier = fraction.clamp(0.0, 1.0) * float(n)
    if n <= 1:
        a = multiplier - 1.0
    else:
        a = torch.where(multiplier <= 1.0, multiplier - 1.0, torch.log(multiplier) / math.log(n))
    return a.clamp(-1.0, 1.0).to(torch.float32).to(fraction.dtype)


def shares_to_fraction(target: torch.Tensor, remaining: torch.Tensor) -> torch.Tensor:
    """:meth:`BaseStrategy._shares_to_fraction` over a batch (0 once nothing is left)."""
    safe = torch.where(remaining > 0, remaining, torch.ones_like(remaining))
    return torch.where(remaining > 0, (target / safe).clamp(0.0, 1.0), torch.zeros_like(target))


class BatchedStrategy:
    """A strategy acting on a whole batch of episodes: ``reset`` then ``act`` per step."""

    def reset(self, env: BatchedExecutionEnv, inputs: BatchInputs) -> None:
        self.env = env

    def act(self, obs: torch.Tensor) -> torch.Tensor:
        """Actions for the float32 observations ``obs`` (float64 values, or indices)."""
        raise NotImplementedError


class _Rule(BatchedStrategy):
    """A rule deciding the fraction of the remaining inventory to trade."""

    def fraction(self, obs: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError

    def act(self, obs: torch.Tensor) -> torch.Tensor:
        env = self.env
        return fraction_to_action(self.fraction(obs), max(env.horizon - env.t, 1))


class BatchedTWAP(_Rule):
    def reset(self, env, inputs):
        super().reset(env, inputs)
        self.per_step = env.total / env.horizon

    def fraction(self, obs):
        target = torch.full_like(self.env.remaining, self.per_step)
        return shares_to_fraction(target, self.env.remaining)


class BatchedDumpAtStart(_Rule):
    def fraction(self, obs):
        return torch.ones_like(self.env.remaining)


class BatchedWaitThenDump(_Rule):
    def fraction(self, obs):
        return torch.zeros_like(self.env.remaining)


class BatchedAlmgrenChriss(_Rule):
    """Each episode's closed-form schedule, computed exactly as the numpy baseline does."""

    def __init__(self, risk_aversion: Optional[float] = None) -> None:
        self.risk_aversion = risk_aversion

    def _holdings(self, inputs: BatchInputs, episode: int, lam: float) -> np.ndarray:
        cfg = inputs.config_of(episode)
        arrival = float(inputs.exogenous_mid[episode, 0])
        holdings, _ = optimal_holdings(
            cfg, self.env.horizon, self.env.total, lam, reference_price=arrival
        )
        return holdings

    def reset(self, env, inputs):
        super().reset(env, inputs)
        rows, cache = [], {}
        for e in range(inputs.n):
            cfg = inputs.config_of(e)
            lam = self.risk_aversion
            if lam is None:
                lam = ac_risk_aversion(cfg, env.exec_config)
            key = (inputs.windows[e], round(float(inputs.exogenous_mid[e, 0]), 12))
            if key not in cache:
                cache[key] = self._holdings(inputs, e, lam)
            rows.append(cache[key])
        holdings = np.stack(rows)
        self.holdings = torch.as_tensor(holdings, dtype=DTYPE, device=env.device)
        trades = np.maximum(holdings[:, :-1] - holdings[:, 1:], 0.0)
        self.trades = torch.as_tensor(trades, dtype=DTYPE, device=env.device)

    def fraction(self, obs):
        t = self.env.t
        target = self.trades[:, t] if t < self.trades.shape[1] else self.env.remaining
        return shares_to_fraction(target, self.env.remaining)


class BatchedAlmgrenChrissTV(BatchedAlmgrenChriss):
    """Per-episode schedule for the episode's known volatility profile."""

    def _holdings(self, inputs, episode, lam):
        cfg = inputs.config_of(episode)
        arrival = float(inputs.exogenous_mid[episode, 0])
        sigma = inputs.sigma[episode, : self.env.horizon - 1]
        return time_varying_holdings(
            cfg, self.env.horizon, self.env.total, lam, sigma, reference_price=arrival
        )


class BatchedSignalRule(BatchedAlmgrenChriss):
    """Almgren-Chriss pace scaled by ``max(0, 1 - beta * imbalance)`` (see ``SignalRule``)."""

    def __init__(self, beta: Optional[float], risk_aversion: Optional[float] = None) -> None:
        super().__init__(risk_aversion)
        self.beta = float(beta or 0.0)

    def fraction(self, obs):
        t = self.env.t
        if t >= self.trades.shape[1]:
            return torch.ones_like(self.env.remaining)
        planned = self.holdings[:, t]
        safe = torch.where(planned > 0, planned, torch.ones_like(planned))
        pace = torch.where(planned > 0, self.trades[:, t] / safe, torch.ones_like(planned))
        tilt = (1.0 - self.beta * obs[:, 3].to(DTYPE)).clamp(min=0.0)
        return (pace * tilt).clamp(0.0, 1.0)


class BatchedActor(BatchedStrategy):
    """A VecPPO actor: the Gaussian mean, clipped to [-1, 1] in float32."""

    def __init__(self, agent, device):
        self.net = copy.deepcopy(agent.model.actor).to(device).eval()

    @torch.no_grad()
    def act(self, obs):
        mean = self.net(obs).squeeze(-1)
        return mean.clamp(-1.0, 1.0).to(DTYPE)


class BatchedSB3(BatchedStrategy):
    """A Stable-Baselines3 policy, through its own ``predict`` on the whole batch."""

    def __init__(self, agent, device):
        self.policy = copy.deepcopy(agent.model.policy).to(device)
        self.policy.set_training_mode(False)

    def act(self, obs):
        actions, _ = self.policy.predict(obs.cpu().numpy(), deterministic=True)
        return (
            torch.as_tensor(np.asarray(actions, dtype=np.float32).reshape(-1))
            .to(DTYPE)
            .to(obs.device)
        )


class BatchedQ(BatchedStrategy):
    """A DQN / Double DQN: the greedy action of its online network."""

    def __init__(self, agent, device):
        self.net = copy.deepcopy(agent.q.net).to(device).eval()

    @torch.no_grad()
    def act(self, obs):
        return torch.argmax(self.net(obs), dim=1)


def batched(strategy: Any, device: Union[str, torch.device] = "cpu") -> BatchedStrategy:
    """The batched equivalent of a numpy strategy (a baseline or a trained run)."""
    device = resolve_device(device)
    if isinstance(strategy, AgentStrategy):
        from rl_execution.agents.dqn import DQNAgent
        from rl_execution.agents.ppo import PPOAgent
        from rl_execution.vec.ppo import TorchPolicyAgent

        agent = strategy.agent
        if isinstance(agent, TorchPolicyAgent):
            return BatchedActor(agent, device)
        if isinstance(agent, PPOAgent):
            return BatchedSB3(agent, device)
        if isinstance(agent, DQNAgent):
            return BatchedQ(agent, device)
        raise TypeError(f"no batched form for the agent {type(agent).__name__}")
    # subclasses before their base class
    if isinstance(strategy, SignalRule):
        return BatchedSignalRule(strategy.beta, strategy.risk_aversion)
    if isinstance(strategy, AlmgrenChrissTV):
        return BatchedAlmgrenChrissTV(strategy.risk_aversion)
    if isinstance(strategy, AlmgrenChriss):
        return BatchedAlmgrenChriss(strategy.risk_aversion)
    for numpy_cls, batched_cls in (
        (TWAP, BatchedTWAP),
        (DumpAtStart, BatchedDumpAtStart),
        (WaitThenDump, BatchedWaitThenDump),
    ):
        if type(strategy) is numpy_cls:
            return batched_cls()
    raise TypeError(f"no batched form for the strategy {type(strategy).__name__}")


# --------------------------------------------------------------------------- rollouts
def rollout(
    strategy: BatchedStrategy, inputs: BatchInputs, exec_config: ExecutionConfig
) -> Dict[str, np.ndarray]:
    """Every episode of ``inputs`` under ``strategy``: the numpy engine's per-episode metrics,
    the shares traded at each step and the cost decomposition."""
    env = inputs.make_env(exec_config)
    obs = env.reset(inputs.paths)
    strategy.reset(env, inputs)
    sign = float(exec_config.side.sign)
    shares = torch.zeros(inputs.n, env.horizon, dtype=DTYPE, device=env.device)
    impact_cash = torch.zeros(inputs.n, dtype=DTYPE, device=env.device)
    with torch.no_grad():
        for t in range(env.horizon):
            decision_mid = env._market_view()["mid"]
            action = strategy.act(obs.to(torch.float32))
            obs, _, _, info = env.step(action)
            filled = info["filled"]
            shares[:, t] = filled
            impact_cash = impact_cash + sign * filled * (decision_mid - info["exec_price"])
    s = {k: v.cpu().numpy() for k, v in env.episode_summary().items()}
    arrival = env.arrival.cpu().numpy()
    executed = env.executed_shares.cpu().numpy()
    notional_done = env.executed_notional.cpu().numpy()
    commission = env.commission.cpu().numpy()
    norm = arrival * env.total
    avg_fill = np.where(
        executed > 0, notional_done / np.where(executed > 0, executed, 1.0), arrival
    )
    out = {
        "objective_bps": s["objective_bps"],
        "implementation_shortfall_bps": s["implementation_shortfall_bps"],
        "risk_penalty_bps": s["risk_penalty_bps"],
        "effective_steps": s["effective_steps"],
        "execution_cost_bps": sign * (arrival - avg_fill) / arrival * 1e4,
        "market_impact_bps": impact_cash.cpu().numpy() / norm * 1e4,
        "cum_reward": s["cum_reward"],
        "fee_bps": commission * 1e4 / norm,
    }
    shares_np = shares.cpu().numpy()
    timing = np.empty(inputs.n)
    perm = np.empty(inputs.n)
    for e in range(inputs.n):
        gamma = float(inputs.overrides["permanent_impact"][e])
        timing[e], perm[e] = cost_decomposition(
            shares_np[e], inputs.exogenous_mid[e], gamma, env.total, int(sign)
        )
    out["timing_exo_bps"], out["perm_cost_bps"] = timing, perm
    out["shares"] = shares_np
    return out


def evaluate_batched(
    strategies: Mapping[str, Any],
    store: EpisodeStore,
    split: str,
    exec_config: ExecutionConfig,
    action_types: Mapping[str, ActionType],
    blocks: Sequence[Tuple[int, int]],
    mirror: bool = True,
    label: str = "real",
    device: Union[str, torch.device] = "cpu",
    chunk_windows: int = 16_000,
    log=None,
) -> List[Dict[str, Any]]:
    """Score every strategy on the windows of ``blocks``, in batches of up to
    ``chunk_windows`` windows; returns one result per block, as
    :func:`~rl_execution.replay.runner.evaluate_block` does, so the same tables follow."""
    from rl_execution.replay.runner import block_result

    out: List[Dict[str, Any]] = []
    chunk: List[Tuple[int, int]] = []

    def flush() -> None:
        if not chunk:
            return
        inputs = BatchInputs(store, split, (chunk[0][0], chunk[-1][1]), mirror, device)
        per_strategy = {}
        for name, strategy in strategies.items():
            ec = replace(exec_config, action_type=action_types.get(name, ActionType.CONTINUOUS))
            per_strategy[name] = rollout(batched(strategy, inputs.device), inputs, ec)
        for b0, b1 in chunk:
            lo, hi = inputs.per_window * (b0 - inputs.start), inputs.per_window * (
                b1 - inputs.start
            )
            out.append(
                block_result(
                    store,
                    split,
                    (b0, b1),
                    mirror,
                    label,
                    exec_config,
                    {name: {k: v[lo:hi] for k, v in r.items()} for name, r in per_strategy.items()},
                )
            )
        if log:
            log(f"  windows {chunk[0][0]:,}-{chunk[-1][1]:,} done")
        chunk.clear()

    for b in blocks:
        if chunk and (b[1] - chunk[0][0]) > chunk_windows:
            flush()
        chunk.append(b)
    flush()
    return out


def fit_signal_rule_batched(
    rule: SignalRule,
    store: EpisodeStore,
    exec_config: ExecutionConfig,
    n_windows: int,
    device: Union[str, torch.device] = "cpu",
    betas: Optional[Sequence[float]] = None,
) -> Dict[float, float]:
    """:func:`~rl_execution.replay.runner.fit_signal_rule` on the batched engine (same
    windows, mirror pairs, coefficients and choice of the first minimum)."""
    n = min(int(n_windows), store.n("validation"))
    if n == 0:
        raise ValueError("the store has no validation windows to fit SignalRule on")
    inputs = BatchInputs(store, "validation", (0, n), True, device)
    scores: Dict[float, float] = {}
    for beta in betas if betas is not None else SignalRule.BETAS:
        result = rollout(BatchedSignalRule(beta, rule.risk_aversion), inputs, exec_config)
        scores[float(beta)] = float(np.mean(result["objective_bps"]))
    rule.beta = min(scores, key=lambda b: scores[b])
    return scores
