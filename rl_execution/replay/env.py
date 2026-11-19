"""Replay: the unchanged execution environment, driven by stored market windows.

The simulator already separates the market into an exogenous path drawn before the agent
acts and the agent's own impact applied on top of it.  A replay keeps that structure and
only swaps where the exogenous path comes from: :class:`ReplayMarketSimulator` is a
:class:`~rl_execution.envs.market.MarketSimulator` whose paths are *given* (a real window,
or the simulator's own paths for a parity check), and :class:`ReplayExecutionEnv` is the
:class:`~rl_execution.envs.execution_env.ExecutionEnv` with that market plugged in through
its ``_make_market`` hook.  Rewards, costs, observations, actions and the impact model are
the environment's own code, untouched.

The seed passed to ``reset`` names the window (see
:meth:`~rl_execution.replay.episodes.EpisodeStore.locate`), and ``options={"antithetic":
True}`` replays the window's mirror image, so :func:`~rl_execution.backtest.evaluate` with
``antithetic=True`` scores every window as a sell and as a buy.
"""

from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

import numpy as np

from rl_execution.config import ExecutionConfig, MarketConfig
from rl_execution.envs.brownian import NoiseStreams
from rl_execution.envs.execution_env import ExecutionEnv
from rl_execution.envs.lob import LOBSnapshot
from rl_execution.envs.market import MarketSimulator
from rl_execution.envs.processes import MarketPaths
from rl_execution.replay.episodes import EpisodeStore


class ReplayMarketSimulator(MarketSimulator):
    """A :class:`MarketSimulator` whose exogenous paths are given instead of drawn."""

    def __init__(
        self,
        config: MarketConfig,
        paths: MarketPaths,
        rng: Optional[np.random.Generator] = None,
        streams: Optional[NoiseStreams] = None,
    ) -> None:
        self._given = paths  # must exist before the base constructor calls reset()
        super().__init__(config, rng=rng, streams=streams)

    def reset(self, horizon: int = 1) -> LOBSnapshot:
        self.horizon = max(int(horizon), 1)
        if self._given.n_points < self.horizon + 1:
            raise ValueError(
                f"a replayed window needs at least horizon + 1 = {self.horizon + 1} points; "
                f"this one has {self._given.n_points}"
            )
        self.t = 0
        self.shift = 0.0
        self._intrastep_dev = 0.0
        self.paths = self._given
        self._sync()
        return self.snapshot


class ReplayExecutionEnv(ExecutionEnv):
    """The execution environment replaying the windows of an :class:`EpisodeStore`.

    ``reset(seed=s)`` replays the window that seed ``s`` names (a seed is required);
    ``reset(seed=s, options={"antithetic": True})`` replays its mirror image.  Each reset
    also swaps in the window's own :class:`MarketConfig` (its volatility and impact).
    ``episode_info`` describes the window being replayed.
    """

    def __init__(self, store: EpisodeStore, exec_config: Optional[ExecutionConfig] = None):
        self.store = store
        self._paths: Optional[MarketPaths] = None
        self.episode_info: Dict[str, Any] = {}
        super().__init__(store.base_config, exec_config)

    def reset(
        self, *, seed: Optional[int] = None, options: Optional[Dict[str, Any]] = None
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        if seed is None:
            raise ValueError("ReplayExecutionEnv.reset needs a seed: it names the window")
        split, window = self.store.locate(int(seed))
        mirror = bool((options or {}).get("antithetic", False))
        self.market_config, self._paths = self.store.episode(split, window, mirror=mirror)
        self.episode_info = {"split": split, "window": window, "mirror": mirror}
        # the mirror is already in the paths, so the base reset must not mirror the draws
        return super().reset(seed=seed, options=None)

    def _make_market(self, rng: np.random.Generator, streams: NoiseStreams) -> MarketSimulator:
        if self._paths is None:
            raise RuntimeError("reset() chooses the window before the market is built")
        return ReplayMarketSimulator(self.market_config, self._paths, rng=rng, streams=streams)
