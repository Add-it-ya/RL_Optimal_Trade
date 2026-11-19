"""Score strategies on a replay store: the replay counterpart of ``rlx evaluate``.

Every strategy is run through :func:`~rl_execution.backtest.evaluate` on a
:class:`~rl_execution.replay.env.ReplayExecutionEnv`, in mirror pairs, so the episodes,
the metrics and the paired statistics are those of the simulator studies.  On top of the
usual metrics each episode gets the cost decomposition of :mod:`rl_execution.replay.costs`
and the metadata of its window (symbol, day, volatility forecast).

Windows are scored in fixed blocks of :data:`BLOCK_WINDOWS`, in the store's order.  Running
blocks in parallel (``jobs > 1``) therefore produces exactly the same files as running them
one after the other: every sum is formed block by block in the same order either way.
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from rl_execution.backtest import evaluate
from rl_execution.baselines import (
    TWAP,
    AlmgrenChriss,
    AlmgrenChrissTV,
    DumpAtStart,
    SignalRule,
    WaitThenDump,
)
from rl_execution.baselines.base import BaseStrategy
from rl_execution.config import ActionType, ExecutionConfig, Side
from rl_execution.replay.costs import cost_decomposition
from rl_execution.replay.env import ReplayExecutionEnv
from rl_execution.replay.episodes import EpisodeStore, split_base_seed
from rl_execution.replay.impact import TRAINING_VOLATILITY

#: Windows per block of work (the unit of parallelism; results do not depend on it).
BLOCK_WINDOWS = 1_000
#: Validation windows ``SignalRule``'s coefficient is fitted on (in mirror pairs).
FIT_WINDOWS = 2_000
#: Per-episode columns kept from the backtest metrics.
METRICS = (
    "objective_bps",
    "implementation_shortfall_bps",
    "risk_penalty_bps",
    "effective_steps",
    "execution_cost_bps",
    "market_impact_bps",
    "cum_reward",
)


def replay_baselines(seasonal: bool = False) -> Dict[str, BaseStrategy]:
    """The baselines of a replay; ``seasonal`` adds the time-varying Almgren-Chriss.

    VWAP is left out: with the replay's flat volume profile it is TWAP.
    """
    out: Dict[str, BaseStrategy] = {
        "TWAP": TWAP(),
        "AlmgrenChriss": AlmgrenChriss(),
        "DumpAtStart": DumpAtStart(),
        "WaitThenDump": WaitThenDump(),
        "SignalRule": SignalRule(),
    }
    if seasonal:
        out["AlmgrenChrissTV"] = AlmgrenChrissTV()
    return out


def replay_exec_config(exec_config: Optional[ExecutionConfig] = None) -> ExecutionConfig:
    """The task of a replay: the training task, always a sell (the mirror is the buy), no
    latency."""
    base = exec_config or ExecutionConfig()
    return replace(base, side=Side.SELL, latency_steps=0.0, action_type=ActionType.CONTINUOUS)


def fit_signal_rule(
    rule: SignalRule,
    store: EpisodeStore,
    exec_config: ExecutionConfig,
    n_windows: int = FIT_WINDOWS,
    betas: Optional[Sequence[float]] = None,
) -> Dict[float, float]:
    """Choose ``rule.beta`` on the first ``n_windows`` validation windows (mirror pairs).

    Fitting on both directions of each window keeps the sample's drift out of the choice.
    Returns the mean objective of every coefficient tried.
    """
    n = min(int(n_windows), store.n("validation"))
    if n == 0:
        raise ValueError("the store has no validation windows to fit SignalRule on")
    base = split_base_seed("validation")
    scores: Dict[float, float] = {}
    for beta in betas if betas is not None else SignalRule.BETAS:
        rule.beta = float(beta)
        res = evaluate(
            lambda: ReplayExecutionEnv(store, exec_config), rule, 2 * n, base, antithetic=True
        )
        scores[float(beta)] = float(res.aggregate["objective_bps_mean"])
    rule.beta = min(scores, key=lambda b: scores[b])
    return scores


def window_blocks(n_windows: int, block: Optional[int] = None) -> List[Tuple[int, int]]:
    """``[(start, stop), ...]`` covering ``0..n_windows`` in blocks of ``block`` windows
    (default :data:`BLOCK_WINDOWS`, read when called)."""
    size = int(block or BLOCK_WINDOWS)
    return [(s, min(s + size, n_windows)) for s in range(0, n_windows, size)]


def _strategy_meta(name: str) -> Tuple[str, float]:
    """``("PPO@e1b_5m", 3.0)`` for ``"PPO@e1b_5m/s3"``; baselines have no seed."""
    if "/s" in name:
        agent, seed = name.split("/s", 1)
        return agent, float(seed)
    return name, float("nan")


def evaluate_block(
    strategies: Mapping[str, Any],
    store: EpisodeStore,
    split: str,
    exec_config: ExecutionConfig,
    action_types: Mapping[str, ActionType],
    window_range: Tuple[int, int],
    mirror: bool = True,
    label: str = "real",
) -> Dict[str, Any]:
    """Score every strategy on windows ``start..stop`` of ``split``.

    Returns the per-episode frame and, per strategy, the sum of its (zero-padded) schedules
    and its episode count, from which the mean schedule is assembled across blocks.
    """
    start, stop = window_range
    n_windows = stop - start
    per_window = 2 if mirror else 1
    n_episodes = per_window * n_windows
    base_seed = split_base_seed(split) + start
    frame = store.frame(split).iloc[start:stop]
    mid_all = store.arrays(split)["mid"][start:stop]
    mirrored = (np.arange(n_episodes) % per_window).astype(bool)
    rows = np.arange(n_episodes) // per_window
    exo = mid_all[rows].copy()
    exo[mirrored] = 2.0 * exo[mirrored, :1] - exo[mirrored]
    gamma = frame["permanent_impact"].to_numpy(dtype=float)[rows]
    horizon = int(exec_config.horizon)
    per_strategy: Dict[str, Dict[str, np.ndarray]] = {}
    for name, strategy in strategies.items():
        ec = replace(exec_config, action_type=action_types.get(name, ActionType.CONTINUOUS))
        res = evaluate(
            lambda: ReplayExecutionEnv(store, ec),
            strategy,
            n_episodes,
            base_seed,
            name=name,
            antithetic=mirror,
        )
        shares = np.zeros((n_episodes, horizon))
        for i, s in enumerate(res.schedules):
            shares[i, : len(s)] = s
        timing = np.empty(n_episodes)
        perm = np.empty(n_episodes)
        fee = np.empty(n_episodes)
        for i, summary in enumerate(res.summaries):
            timing[i], perm[i] = cost_decomposition(
                shares[i], exo[i], gamma[i], summary["total_inventory"], 1
            )
            notional = summary["arrival_price"] * summary["total_inventory"]
            fee[i] = summary["total_commission"] * 1e4 / notional
        result = {m: np.array([e[m] for e in res.episode_metrics], dtype=float) for m in METRICS}
        result.update(timing_exo_bps=timing, perm_cost_bps=perm, fee_bps=fee, shares=shares)
        per_strategy[name] = result
    return block_result(store, split, window_range, mirror, label, exec_config, per_strategy)


def block_result(
    store: EpisodeStore,
    split: str,
    window_range: Tuple[int, int],
    mirror: bool,
    label: str,
    exec_config: ExecutionConfig,
    per_strategy: Mapping[str, Mapping[str, np.ndarray]],
) -> Dict[str, Any]:
    """A block's per-episode frame, schedule sums and counts, from each strategy's
    per-episode arrays (:data:`METRICS`, the cost parts and the ``shares`` traded per step).

    Both engines go through here, so their tables have the same layout to the column.
    """
    start, stop = window_range
    per_window = 2 if mirror else 1
    n_episodes = per_window * (stop - start)
    frame = store.frame(split).iloc[start:stop]
    rows = np.arange(n_episodes) // per_window
    # real windows carry their volatility forecast; simulated ones their configured level
    sigma = frame["sigma_ref"] if "sigma_ref" in frame else frame["volatility"]
    window_meta = {
        "window": start + rows,
        "mirror": (np.arange(n_episodes) % per_window).astype(bool),
        "symbol": frame["symbol"].to_numpy()[rows],
        "date": frame["date"].to_numpy()[rows],
        "sigma_ratio": sigma.to_numpy(dtype=float)[rows] / TRAINING_VOLATILITY,
    }
    parts, schedule_sums, counts = [], {}, {}
    for name, r in per_strategy.items():
        agent, seed = _strategy_meta(name)
        part = pd.DataFrame({m: np.asarray(r[m], dtype=float) for m in METRICS})
        part.insert(0, "episode", np.arange(n_episodes) + per_window * start)
        part.insert(0, "seed", seed)
        part.insert(0, "agent", agent)
        part.insert(0, "strategy", name)
        part.insert(0, "regime", label)
        for key, values in window_meta.items():
            part[key] = values
        part["timing_exo_bps"] = np.asarray(r["timing_exo_bps"], dtype=float)
        part["perm_cost_bps"] = np.asarray(r["perm_cost_bps"], dtype=float)
        part["fee_bps"] = np.asarray(r["fee_bps"], dtype=float)
        parts.append(part)
        schedule_sums[name] = np.asarray(r["shares"], dtype=float).sum(axis=0)
        counts[name] = n_episodes
    return {
        "episodes": pd.concat(parts, ignore_index=True),
        "schedule_sums": schedule_sums,
        "counts": counts,
        "total_inventory": float(exec_config.total_inventory),
    }


def combine_blocks(
    blocks: Sequence[Dict[str, Any]], label: str = "real"
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Concatenate block results (in order) into the episodes and schedules frames."""
    episodes = pd.concat([b["episodes"] for b in blocks], ignore_index=True)
    names = list(blocks[0]["schedule_sums"]) if blocks else []
    rows = []
    for name in names:
        total = np.zeros_like(blocks[0]["schedule_sums"][name])
        n = 0
        for b in blocks:
            total = total + b["schedule_sums"][name]
            n += b["counts"][name]
        fractions = total / n / blocks[0]["total_inventory"]
        agent, seed = _strategy_meta(name)
        for step, f in enumerate(fractions):
            rows.append(
                {
                    "regime": label,
                    "strategy": name,
                    "agent": agent,
                    "seed": seed,
                    "step": step,
                    "fraction": float(f),
                }
            )
    columns = ["regime", "strategy", "agent", "seed", "step", "fraction"]
    return episodes, pd.DataFrame(rows, columns=columns)


def load_experiments(
    experiments: Sequence[str], runs_dir: Path
) -> Tuple[Dict[str, Any], Dict[str, ActionType], List[dict], Optional[ExecutionConfig]]:
    """Every run of the named experiments, as strategies.

    With one experiment a run is named ``<Agent>/s<seed>`` as in ``rlx evaluate``; with
    several, ``<Agent>@<experiment>/s<seed>`` (``PPO@e1b_5m/s3``), so runs of the same agent
    from different experiments never share a name.
    """
    from rl_execution.cli import _load_runs

    strategies: Dict[str, Any] = {}
    action_types: Dict[str, ActionType] = {}
    meta: List[dict] = []
    exec_config: Optional[ExecutionConfig] = None
    for experiment in experiments:
        found, types, runs_meta, ec, _ = _load_runs(Path(runs_dir) / experiment)
        if not found:
            raise FileNotFoundError(f"no runs under {Path(runs_dir) / experiment}")
        for name, strategy in found.items():
            new = name.replace("/s", f"@{experiment}/s", 1) if len(experiments) > 1 else name
            if new in strategies:
                raise ValueError(f"two runs are both called {new}")
            strategy.name = new
            strategies[new] = strategy
            action_types[new] = types[name]
        for row in runs_meta:
            renamed = dict(row)
            if len(experiments) > 1:
                renamed["strategy"] = row["strategy"].replace("/s", f"@{experiment}/s", 1)
            renamed["experiment"] = experiment
            meta.append(renamed)
        if ec is not None:
            if exec_config is not None and ec.horizon != exec_config.horizon:
                raise ValueError("the experiments were trained on different horizons")
            exec_config = exec_config or ec
    return strategies, action_types, meta, exec_config


#: Per-process cache of a worker's store and strategies (they carry no state between
#: episodes, so reusing them across blocks changes nothing).
_WORKER: Dict[str, Any] = {}


def _block_task(task: Dict[str, Any]) -> Dict[str, Any]:
    """Worker entry point for ``jobs > 1``: load the store and the runs, score one block."""
    import json

    key = json.dumps(
        {k: task[k] for k in ("store_path", "experiments", "runs_dir", "baselines")}
        | {"params": task["baseline_params"]},
        sort_keys=True,
        default=str,
    )
    if _WORKER.get("key") != key:
        import sys

        # A worker only runs inference: keep Stable-Baselines3 from importing tensorboard
        # (and, where it is installed, TensorFlow behind it), ~250 MB per worker process.
        sys.modules.setdefault("tensorboard", None)  # type: ignore[arg-type]
        try:
            import torch

            torch.set_num_threads(1)
        except ImportError:  # pragma: no cover - torch is a hard dependency of the agents
            pass
        _WORKER.clear()
        _WORKER.update(
            key=key, store=EpisodeStore.load(task["store_path"]), loaded=build_strategies(task)
        )
    store = _WORKER["store"]
    strategies, action_types = _WORKER["loaded"]
    return evaluate_block(
        strategies,
        store,
        task["split"],
        ExecutionConfig.from_dict(task["exec_config"]),
        action_types,
        tuple(task["window_range"]),
        mirror=task["mirror"],
        label=task["label"],
    )


def build_strategies(task: Mapping[str, Any]) -> Tuple[Dict[str, Any], Dict[str, ActionType]]:
    """Baselines (with their fitted parameters) followed by the experiments' runs."""
    strategies: Dict[str, Any] = {}
    for name in task["baselines"]:
        strategy = replay_baselines(seasonal=True)[name]
        for key, value in task["baseline_params"].get(name, {}).items():
            setattr(strategy, key, value)
        strategies[name] = strategy
    action_types: Dict[str, ActionType] = {}
    if task["experiments"]:
        runs, types, _, _ = load_experiments(task["experiments"], Path(task["runs_dir"]))
        strategies.update(runs)
        action_types.update(types)
    return strategies, action_types


#: Replay engines: the reference numpy environment, one episode at a time (``numpy``), or
#: every window of a batch at once on a CPU or a GPU (``batched``, :mod:`.batched`).
ENGINES = ("numpy", "batched")


def run_replay(
    task: Dict[str, Any],
    store: EpisodeStore,
    loaded: Optional[Tuple[Dict[str, Any], Dict[str, ActionType]]] = None,
    jobs: int = 1,
    windows: Optional[int] = None,
    log=print,
    engine: str = "numpy",
    device: str = "cpu",
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Score ``task``'s strategies on the first ``windows`` windows of its split.

    ``task`` carries what a worker process needs (store path, split, baselines and their
    fitted parameters, experiments, runs folder, task config, mirror flag, label).
    ``loaded`` passes already-built strategies for the in-process path.  With
    ``engine="batched"`` every window is scored in large batches on ``device`` (``jobs`` is
    not used); the blocks, and so the tables, are the same as the numpy engine's.
    """
    import time

    if engine not in ENGINES:
        raise ValueError(f"engine must be one of {ENGINES}, got {engine!r}")
    split = task["split"]
    n = store.n(split) if windows is None else min(int(windows), store.n(split))
    blocks = window_blocks(n)
    tasks = [{**task, "window_range": list(b)} for b in blocks]
    t0 = time.time()
    results: List[Dict[str, Any]] = []
    if engine == "batched":
        from rl_execution.replay.batched import evaluate_batched

        strategies, action_types = loaded if loaded is not None else build_strategies(task)

        def progress(message: str) -> None:
            if log:
                log(f"{message} of {n:,} ({time.time() - t0:.0f}s)")

        results = evaluate_batched(
            strategies,
            store,
            split,
            ExecutionConfig.from_dict(task["exec_config"]),
            action_types,
            blocks,
            mirror=task["mirror"],
            label=task["label"],
            device=device,
            log=progress,
        )
    elif jobs <= 1:
        strategies, action_types = loaded if loaded is not None else build_strategies(task)
        ec = ExecutionConfig.from_dict(task["exec_config"])
        for b in blocks:
            results.append(
                evaluate_block(
                    strategies,
                    store,
                    split,
                    ec,
                    action_types,
                    b,
                    mirror=task["mirror"],
                    label=task["label"],
                )
            )
            if log:
                log(f"  windows {b[0]:,}-{b[1]:,} of {n:,} done ({time.time() - t0:.0f}s)")
    else:
        from concurrent.futures import ProcessPoolExecutor

        with ProcessPoolExecutor(max_workers=jobs) as pool:
            for b, part in zip(blocks, pool.map(_block_task, tasks)):  # in order
                results.append(part)
                if log:
                    log(f"  windows {b[0]:,}-{b[1]:,} of {n:,} done ({time.time() - t0:.0f}s)")
    return combine_blocks(results, label=task["label"])
