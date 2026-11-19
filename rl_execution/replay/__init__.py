"""Real-data replay: score the trained policies on real market windows.

The real market supplies the exogenous price path (and the order-flow signal); the
simulator's own impact model adds the cost of our trades on top, exactly as in training.
Everything downstream -- the environment, the agents, the baselines, the objective and the
metrics -- is the unchanged code.

* :mod:`rl_execution.replay.episodes` -- :class:`EpisodeStore`: windows in the shape the
  environment replays, addressed by seed, with mirror pairs.
* :mod:`rl_execution.replay.env` -- :class:`ReplayExecutionEnv` /
  :class:`ReplayMarketSimulator`.
* :mod:`rl_execution.replay.costs` -- the timing / impact decomposition of an episode's cost.
"""

from rl_execution.replay.costs import cost_decomposition
from rl_execution.replay.env import ReplayExecutionEnv, ReplayMarketSimulator
from rl_execution.replay.episodes import (
    OVERRIDES,
    SPLIT_BASE_SEEDS,
    SPLIT_NAMES,
    EpisodeStore,
    mirror_paths,
    split_base_seed,
)

__all__ = [
    "EpisodeStore",
    "ReplayExecutionEnv",
    "ReplayMarketSimulator",
    "cost_decomposition",
    "mirror_paths",
    "split_base_seed",
    "OVERRIDES",
    "SPLIT_BASE_SEEDS",
    "SPLIT_NAMES",
]
