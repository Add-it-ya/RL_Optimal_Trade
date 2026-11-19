"""Command-line interface: ``rlx train``, ``rlx evaluate``, ``rlx report`` and ``rlx sweep``,
and for real market data ``rlx fetch-data``, ``rlx build-data``, ``rlx replay``,
``rlx replay-report`` and ``rlx data-report``.

Examples
--------
    rlx train --agent ppo --timesteps 200000 --seeds 0-4 --regime abm_ac_optimal --experiment e1
    rlx evaluate --experiment e1 --episodes 2000 --antithetic
    rlx report --experiment e1
    rlx sweep --experiments e2_ic000 e2_ic025 e2_ic050 e2_ic100 e2_ic200 --out results/e2
    rlx fetch-data && rlx build-data
    rlx replay --experiment e1t_C --split validation --jobs 6 --out results/real/r1_val
    rlx replay-report --results results/real/r1_val
    rlx data-report --split validation --out results/real/diagnostics_validation

``train``
    Trains one agent per seed into ``runs/<experiment>/<Agent>/seed_<k>/``.  A seed whose
    folder is already complete is skipped, so an interrupted job can simply be re-launched.
``evaluate``
    Scores every run of the experiment, plus the baselines, on a block of test seeds that
    training never sees, and writes ``results/<experiment>/`` (per-episode CSV, summary
    table, figures).  ``--jobs N`` evaluates N regimes at a time in separate processes.
``report``
    Aggregates ``results/<experiment>/`` into ``REPORT.md``: one row per strategy with the
    mean objective (implementation shortfall + Almgren-Chriss risk penalty), the level,
    spread and tail of implementation shortfall, how many steps it trades in, and the paired
    gap to Almgren-Chriss with a 95% CI (across training seeds for RL agents) and
    Holm-adjusted p-values.
``sweep``
    Combines evaluated experiments of the signal sweep (E2, one per signal strength) into
    ``SWEEP.md``: each strategy's improvement over Almgren-Chriss and over ``SignalRule``
    against the signal's IC, with CIs and one Holm adjustment over the whole sweep.
``fetch-data`` / ``build-data``
    Download Binance USD-M 1-minute bars from the public archive into ``data/raw/``
    (resumable, checksum-verified), and bin them into ``data/processed/`` with a manifest of
    every input file and a data-quality report.
``replay`` / ``replay-report``
    Score runs and the baselines on real market windows: the real path is the exogenous
    market, the simulator's impact model prices our own trades, and every window is scored
    as a sell and as its mirror image (a buy).  Writes ``results/real/<run>/``; the report
    adds intervals that resample calendar days (and training seeds) and splits each cost into
    what the real path did to the schedule and what the impact model charged.
``data-report``
    How the real windows differ from the simulator's (tails, clustering, the variance ratio),
    whether its order-flow signal exists in the data, and what the simulated order is in money.
"""

from __future__ import annotations

import argparse
import time
from dataclasses import replace
from pathlib import Path
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from rl_execution.agents import (
    DISPLAY_NAMES,
    AgentStrategy,
    normalize_agent_name,
    required_action_type,
)
from rl_execution.config import ActionType, ExecutionConfig, RunConfig, Side
from rl_execution.utils.config_io import load_run_config
from rl_execution.utils.io import (
    DATA_DIR,
    RESULTS_DIR,
    RUNS_DIR,
    ensure_dir,
    load_json,
    portable_path,
    resolve_run_dir,
    save_json,
)
from rl_execution.utils.warnings import configure_cli_warnings

#: First seed of the test block.  Training resets draw from the env's own seeded RNG, so
#: they never land on these explicit evaluation seeds.
TEST_BASE_SEED = 2_000_000

#: A trained seed whose policy trades in fewer effective steps than this (inverse
#: Herfindahl of its schedule; TWAP = horizon, one block trade = 1) is flagged degenerate.
DEGENERATE_EFFECTIVE_STEPS = 5.0

#: The schedule ``L1_vs_AC`` is measured against: the closed-form optimum of the reward.
SCHEDULE_REFERENCE = "AlmgrenChriss"


def parse_seeds(spec: str) -> List[int]:
    """``"3"`` -> [3]; ``"0-4"`` -> [0, 1, 2, 3, 4]; ``"0,2,7"`` -> [0, 2, 7]."""
    seeds: List[int] = []
    for part in str(spec).split(","):
        part = part.strip()
        if "-" in part:
            lo, hi = (int(x) for x in part.split("-", 1))
            seeds.extend(range(lo, hi + 1))
        elif part:
            seeds.append(int(part))
    if not seeds:
        raise ValueError(f"No seeds in {spec!r}")
    return seeds


# --------------------------------------------------------------------------- train
def _train_config(args) -> RunConfig:
    """Merge a YAML RunConfig (if any) with the CLI flags; explicit flags win."""
    if args.config:
        rc = load_run_config(args.config, validate=False)
    else:
        rc = RunConfig(
            execution=ExecutionConfig(
                total_inventory=args.inventory, horizon=args.horizon, side=Side(args.side)
            )
        )
    if args.agent:
        rc.agent = normalize_agent_name(args.agent)
    if args.timesteps is not None:
        rc.timesteps = args.timesteps
    if args.regime is not None:
        rc.regime, rc.randomized = args.regime, False
    if args.randomized:
        rc.regime, rc.randomized = None, True
    if args.experiment is not None:
        rc.experiment = args.experiment
    for flag in ("n_envs", "eval_every", "val_episodes"):
        if getattr(args, flag) is not None:
            setattr(rc, flag, getattr(args, flag))
    if rc.agent == "vecppo" and args.n_envs is None and not args.config:
        from rl_execution.vec.train import DEFAULT_VEC_ENVS

        rc.n_envs = DEFAULT_VEC_ENVS  # a GPU batch, not SB3's 16
    rc.device = args.device or rc.device
    return rc.validate()


def cmd_train(args) -> None:
    from rl_execution.training import run_dir, save_run, train_run

    base = _train_config(args)
    market = "domain-randomised" if base.randomized else (base.regime or "config market")
    for seed in parse_seeds(args.seeds):
        rc = replace(base, seed=seed)
        out = run_dir(args.runs_dir, rc.experiment, rc.agent, seed)
        if (out / "provenance.json").exists() and not args.overwrite:
            print(f"skip   {out} (already trained; --overwrite to redo)")
            continue
        print(f"train  {DISPLAY_NAMES[rc.agent]} seed={seed} {rc.timesteps:,} steps on {market}")
        t0 = time.time()
        result = train_run(rc, progress=args.progress)
        save_run(result, rc, out)
        selected = result.selected()
        assert selected is not None  # train_run always selects on validation seeds
        print(
            f"       done in {time.time() - t0:.0f}s; validation objective "
            f"{result.validation[0]['objective_bps']:.2f} bps untrained -> "
            f"{selected['objective_bps']:.2f} bps at step {result.selected_step:,} (selected)"
        )
        print(f"       -> {out}")


# --------------------------------------------------------------------------- evaluate
def _load_runs(runs_root: Path):
    """``(strategies, action_types, runs_meta, exec_config, regimes)`` for every run."""
    from rl_execution.training import find_runs, load_run

    strategies: Dict[str, AgentStrategy] = {}
    action_types: Dict[str, ActionType] = {}
    meta: List[dict] = []
    exec_config: Optional[ExecutionConfig] = None
    regimes = set()
    for d in find_runs(runs_root):
        agent, rc = load_run(d)
        name = f"{DISPLAY_NAMES[normalize_agent_name(rc.agent)]}/s{rc.seed}"
        strategies[name] = AgentStrategy(agent, name)
        # train_run builds the env from the agent type; config.yaml keeps the CLI default
        action_types[name] = required_action_type(rc.agent)
        prov = load_json(d / "provenance.json")
        meta.append(
            {
                "strategy": name,
                "run_dir": portable_path(d),
                "git_sha": prov.get("git_sha"),
                "git_dirty": prov.get("git_dirty"),
                "weights_sha256": prov.get("weights_sha256"),
            }
        )
        exec_config = exec_config or rc.execution
        regimes.add(rc.regime)
    return strategies, action_types, meta, exec_config, regimes


def _agent_of(strategy: str) -> str:
    """``"PPO/s3"`` -> ``"PPO"``; baselines map to themselves."""
    return strategy.split("/s")[0]


def _seed_of(strategy: str) -> float:
    return float(strategy.split("/s")[1]) if "/s" in strategy else float("nan")


def schedules_frame(results) -> pd.DataFrame:
    """Mean schedule of every (regime, strategy), as the fraction of the order per step.

    Episodes that finish early are zero-padded (see ``normalised_schedule``), so one
    strategy's fractions sum to the share of the order it executed: 1 for a full fill.
    """
    from rl_execution.backtest import normalised_schedule

    rows = []
    for regime, by_strat in results.items():
        for name, res in by_strat.items():
            for step, fraction in enumerate(normalised_schedule(res)):
                rows.append(
                    {
                        "regime": regime,
                        "strategy": name,
                        "agent": _agent_of(name),
                        "seed": _seed_of(name),
                        "step": step,
                        "fraction": float(fraction),
                    }
                )
    return pd.DataFrame(rows, columns=["regime", "strategy", "agent", "seed", "step", "fraction"])


def schedule_l1(
    schedules: pd.DataFrame, reference: str = SCHEDULE_REFERENCE
) -> Dict[Tuple[str, str], float]:
    """``{(regime, strategy): L1 distance of its mean schedule from the reference's}``."""
    from rl_execution.backtest import schedule_gap

    def fractions(frame: pd.DataFrame) -> np.ndarray:
        return frame.sort_values("step")["fraction"].to_numpy(dtype=float)

    out: Dict[Tuple[str, str], float] = {}
    for regime, reg in schedules.groupby("regime", sort=False):
        ref = reg[reg["strategy"] == reference]
        if ref.empty:
            continue
        for name, grp in reg.groupby("strategy", sort=False):
            out[(str(regime), str(name))] = schedule_gap(fractions(grp), fractions(ref))
    return out


def _evaluate_regime(task: dict, loaded=None) -> dict:
    """Score every run plus the baselines in one regime; write its figures.

    Returns plain frames only (episodes, schedules, summary) and the fitted parameters, so a
    regime's per-episode trajectories are freed as soon as it is done, and so the function
    can run in a worker process for ``rlx evaluate --jobs``.  A worker loads the runs itself
    (``loaded`` passes them in when running in-process) and uses one torch thread.
    """
    from rl_execution import viz
    from rl_execution.backtest import pool_results
    from rl_execution.experiments import (
        build_baselines,
        evaluate_across_regimes,
        regime_results_frame,
    )

    if loaded is None:
        try:
            import torch

            torch.set_num_threads(1)
        except ImportError:  # pragma: no cover - torch is a hard dependency of the agents
            pass
        loaded = _load_runs(Path(task["runs_root"]))
    strategies, action_types, _, exec_config, _ = loaded
    exec_config = replace(exec_config or ExecutionConfig(), action_type=ActionType.CONTINUOUS)
    regime = task["regime"]
    results = evaluate_across_regimes(
        {**build_baselines(), **strategies},
        exec_config,
        regimes=[regime],
        action_types=action_types,
        n_episodes=task["episodes"],
        base_seed=task["base_seed"],
        antithetic=task["antithetic"],
        progress=False,
    )
    by_strat = results[regime]
    episodes = pd.DataFrame(
        [
            {
                "regime": regime,
                "strategy": name,
                "agent": _agent_of(name),
                "seed": _seed_of(name),
                "episode": i,
                **m,
            }
            for name, res in by_strat.items()
            for i, m in enumerate(res.episode_metrics)
        ]
    )

    figures = ensure_dir(Path(task["figures"]))
    pooled = {}
    for agent in dict.fromkeys(_agent_of(n) for n in by_strat):
        members = [r for n, r in by_strat.items() if _agent_of(n) == agent]
        pooled[agent] = members[0] if len(members) == 1 else pool_results(members, agent)
    summary = pd.DataFrame(
        [
            {
                "strategy": name,
                "IS_bps": res.aggregate["implementation_shortfall_bps_mean"],
                "IS_std": res.aggregate["implementation_shortfall_bps_std"],
            }
            for name, res in pooled.items()
        ]
    )
    viz.plot_execution_schedule(pooled, save=str(figures / f"{regime}_schedule.png"))
    viz.plot_inventory_decay(pooled, save=str(figures / f"{regime}_inventory.png"))
    viz.plot_is_distribution(pooled, save=str(figures / f"{regime}_is_distribution.png"))
    viz.plot_risk_vs_cost(summary, save=str(figures / f"{regime}_risk_vs_cost.png"))
    return {
        "regime": regime,
        "episodes": episodes,
        "schedules": schedules_frame(results),
        "summary": regime_results_frame(results),
        "params": {name: res.params for name, res in by_strat.items() if res.params},
    }


def cmd_evaluate(args) -> None:
    from rl_execution.experiments import (
        HELD_OUT,
        IN_DISTRIBUTION,
        build_baselines,
        list_regimes,
        resolve_regimes,
    )

    runs_root = Path(args.runs_dir) / args.experiment
    loaded = _load_runs(runs_root)
    strategies, _, runs_meta, _, trained_on = loaded
    if not strategies:
        print(f"No runs under {runs_root}; evaluating the baselines only.")

    if args.regimes:
        regimes = resolve_regimes(args.regimes)
    elif strategies and trained_on == {None}:
        regimes = IN_DISTRIBUTION + HELD_OUT  # domain-randomised experiments: the E3 split
    elif strategies and None not in trained_on:
        regimes = sorted(trained_on)  # single-regime experiments: evaluate where trained
    else:
        regimes = list_regimes(include_brownian=args.include_brownian)

    out = ensure_dir(Path(args.out) if args.out else RESULTS_DIR / args.experiment)
    jobs = max(1, min(int(args.jobs), len(regimes)))
    n_strategies = len(build_baselines()) + len(strategies)
    print(
        f"Evaluating {n_strategies} strategies x {len(regimes)} regimes, "
        f"{args.episodes} episodes each (test seeds from {args.base_seed:,}"
        f"{', antithetic' if args.antithetic else ''}"
        f"{f', {jobs} processes' if jobs > 1 else ''}) ..."
    )
    tasks = [
        {
            "runs_root": str(runs_root),
            "regime": regime,
            "episodes": args.episodes,
            "base_seed": args.base_seed,
            "antithetic": bool(args.antithetic),
            "figures": str(out / "figures"),
        }
        for regime in regimes
    ]
    t0 = time.time()
    parts: List[dict] = []
    if jobs == 1:
        for task in tasks:
            parts.append(_evaluate_regime(task, loaded))
            print(f"  {task['regime']} done ({time.time() - t0:.0f}s)")
    else:
        from concurrent.futures import ProcessPoolExecutor

        with ProcessPoolExecutor(max_workers=jobs) as pool:
            for part in pool.map(_evaluate_regime, tasks):  # results come back in order
                parts.append(part)
                print(f"  {part['regime']} done ({time.time() - t0:.0f}s)")

    pd.concat([p["episodes"] for p in parts], ignore_index=True).to_csv(
        out / "episodes.csv", index=False
    )
    pd.concat([p["schedules"] for p in parts], ignore_index=True).to_csv(
        out / "schedules.csv", index=False
    )
    pd.concat([p["summary"] for p in parts], ignore_index=True).to_csv(
        out / "summary.csv", index=False
    )
    save_json(
        {
            "experiment": args.experiment,
            "runs_dir": portable_path(runs_root),
            "trained_on": sorted("randomized" if r is None else r for r in trained_on),
            "regimes": regimes,
            "episodes": args.episodes,
            "base_seed": args.base_seed,
            "antithetic": bool(args.antithetic),
            "runs": runs_meta,
            "params": {p["regime"]: p["params"] for p in parts},
        },
        out / "meta.json",
    )
    print(f"Wrote {out / 'episodes.csv'}, schedules.csv, summary.csv, meta.json and figures/")
    print(f"Next: rlx report --experiment {args.experiment}")


# --------------------------------------------------------------------------- report
def _pvalue(diffs: np.ndarray) -> float:
    """Two-sided one-sample t-test p-value that ``diffs`` has mean zero."""
    from rl_execution.backtest.engine import TIE_TOLERANCE

    d = np.asarray(diffs, dtype=float)
    if d.size < 2:
        return float("nan")
    if float(np.max(np.abs(d))) <= TIE_TOLERANCE:
        return 1.0
    if float(d.std(ddof=1)) == 0.0:
        return 1.0 if np.isclose(d.mean(), 0.0) else 0.0
    from scipy import stats

    return float(stats.ttest_1samp(d, 0.0).pvalue)


def comparison_table(
    episodes: pd.DataFrame,
    benchmark: str = "AlmgrenChriss",
    metric: str = "objective_bps",
    block: int = 1,
    n_boot: int = 5_000,
    schedules: Optional[pd.DataFrame] = None,
) -> pd.DataFrame:
    """One row per (regime, agent): objective, IS level / spread / tail, and the paired gap.

    ``vs_<benchmark>`` is the mean of ``metric - metric_benchmark`` formed episode by
    episode -- every strategy faced the same test seeds (common random numbers), so the
    shared price risk cancels.  For an agent trained on several seeds the training seed is
    the unit of analysis: each seed contributes its mean paired gap, and the CI and p-value
    are taken across seeds.  A single-seed agent or a baseline falls back to the paired
    episode-level bootstrap (``block=2`` for antithetic pairs).  Columns missing from
    ``episodes`` are reported as NaN.

    ``L1_vs_AC`` is the L1 distance between the strategy's mean schedule and
    Almgren-Chriss's (see :func:`schedule_l1`; the median across seeds for a multi-seed
    agent), taken from ``schedules`` -- NaN when that is not given.  A strategy whose every
    paired difference is within ``TIE_TOLERANCE`` of zero is reported as an exact tie.
    """
    from rl_execution.backtest.engine import TIE_TOLERANCE
    from rl_execution.metrics.stats import adjust_pvalues, bootstrap_ci, paired_bootstrap_ci

    nan = float("nan")
    l1 = schedule_l1(schedules) if schedules is not None else {}

    def cvar(values: np.ndarray, level: float) -> float:
        """Mean of the worst ``1 - level`` of outcomes (costs: the upper tail)."""
        v = values[~np.isnan(values)]
        if v.size == 0:
            return nan
        return float(v[v >= np.quantile(v, level)].mean())

    def column(frame: pd.DataFrame, name: str) -> np.ndarray:
        if name not in frame:
            return np.full(len(frame), nan)
        return frame.sort_values("episode")[name].to_numpy(dtype=float)

    rows = []
    for regime, reg in episodes.groupby("regime", sort=False):
        bench = reg[reg["strategy"] == benchmark]
        if bench.empty:
            continue
        bench_m = column(bench, metric)
        for agent, grp in reg.groupby("agent", sort=False):
            per_seed_gap, per_seed_l1 = [], []
            n_degenerate = 0
            max_abs_diff = 0.0
            last_m: np.ndarray = np.empty(0)
            for name, run in grp.groupby("strategy", sort=False):
                m = column(run, metric)
                n = min(m.size, bench_m.size)
                per_seed_gap.append(float(np.mean(m[:n] - bench_m[:n])))
                max_abs_diff = max(max_abs_diff, float(np.max(np.abs(m[:n] - bench_m[:n]))))
                per_seed_l1.append(l1.get((str(regime), str(name)), nan))
                last_m = m[:n]
                eff = column(run, "effective_steps")
                if not np.all(np.isnan(eff)):  # no column -> nothing to flag
                    n_degenerate += int(np.nanmean(eff) < DEGENERATE_EFFECTIVE_STEPS)
            is_bps = column(grp, "implementation_shortfall_bps")
            trained = bool(grp["seed"].notna().any())
            row = {
                "regime": regime,
                "strategy": agent,
                "n_seeds": len(per_seed_gap) if trained else "—",
                "n_degenerate": n_degenerate if trained else "—",
                "J_bps": float(np.mean(column(grp, "objective_bps"))),
                "IS_bps": float(is_bps.mean()),
                "IS_std": float(is_bps.std(ddof=1)) if is_bps.size > 1 else nan,
                "IS_p95": float(np.quantile(is_bps, 0.95)),
                "IS_cvar95": cvar(is_bps, 0.95),
                "eff_steps": float(np.mean(column(grp, "effective_steps"))),
                "L1_vs_AC": (
                    float(np.nanmedian(per_seed_l1)) if not np.all(np.isnan(per_seed_l1)) else nan
                ),
                f"vs_{benchmark}": float(np.mean(per_seed_gap)),
                "ci_low": nan,
                "ci_high": nan,
                "p_value": nan,
            }
            if agent != benchmark:
                if max_abs_diff <= TIE_TOLERANCE:  # trades identically to the benchmark
                    row[f"vs_{benchmark}"], row["ci_low"], row["ci_high"] = 0.0, 0.0, 0.0
                    row["p_value"] = 1.0
                elif len(per_seed_gap) >= 2:
                    row["ci_low"], row["ci_high"] = bootstrap_ci(per_seed_gap, n_boot=n_boot, rng=0)
                    row["p_value"] = _pvalue(np.asarray(per_seed_gap))
                else:
                    n = last_m.size
                    row["ci_low"], row["ci_high"] = paired_bootstrap_ci(
                        last_m, bench_m[:n], n_boot=n_boot, rng=0, block=block
                    )
                    diff = last_m - bench_m[:n]
                    if block > 1 and diff.size // block >= 2:
                        diff = diff[: (diff.size // block) * block].reshape(-1, block).mean(axis=1)
                    row["p_value"] = _pvalue(diff)
            rows.append(row)
    table = pd.DataFrame(rows)
    table["p_holm"] = np.nan
    tested = table["p_value"].notna() if not table.empty else pd.Series(dtype=bool)
    if tested.any():
        _, p_adj = adjust_pvalues(table.loc[tested, "p_value"].to_numpy(), method="holm")
        table.loc[tested, "p_holm"] = p_adj
    return table


def per_seed_table(
    episodes: pd.DataFrame,
    benchmark: str = "AlmgrenChriss",
    metric: str = "objective_bps",
    schedules: Optional[pd.DataFrame] = None,
) -> pd.DataFrame:
    """One row per trained run and regime: what that seed contributes to the comparison.

    ``vs_<benchmark>`` is the run's mean paired gap in ``metric`` (the per-seed values whose
    mean and CI :func:`comparison_table` reports), with its objective, schedule distance
    from Almgren-Chriss and effective steps. Baselines (no seed) are left out.
    """
    nan = float("nan")
    l1 = schedule_l1(schedules) if schedules is not None else {}
    rows = []
    for regime, reg in episodes.groupby("regime", sort=False):
        bench = reg[reg["strategy"] == benchmark]
        if bench.empty:
            continue
        b = bench.sort_values("episode")[metric].to_numpy(dtype=float)
        for name, run in reg.groupby("strategy", sort=False):
            if not run["seed"].notna().any():
                continue
            run = run.sort_values("episode")
            m = run[metric].to_numpy(dtype=float)
            n = min(m.size, b.size)
            rows.append(
                {
                    "regime": regime,
                    "strategy": name,
                    "agent": run["agent"].iloc[0],
                    "seed": int(run["seed"].iloc[0]),
                    "J_bps": float(run["objective_bps"].mean()) if "objective_bps" in run else nan,
                    f"vs_{benchmark}": float(np.mean(m[:n] - b[:n])),
                    "L1_vs_AC": l1.get((str(regime), str(name)), nan),
                    "eff_steps": (
                        float(run["effective_steps"].mean()) if "effective_steps" in run else nan
                    ),
                }
            )
    columns = ["regime", "strategy", "agent", "seed", "J_bps", f"vs_{benchmark}"]
    return pd.DataFrame(rows, columns=columns + ["L1_vs_AC", "eff_steps"])


def split_degradation(
    episodes: pd.DataFrame,
    splits: Mapping[str, Sequence[str]],
    benchmark: str = "AlmgrenChriss",
    metric: str = "objective_bps",
    n_boot: int = 5_000,
) -> pd.DataFrame:
    """How much each strategy's gap to the benchmark grows out of distribution (E3).

    For every run, the mean paired gap ``metric - metric_benchmark`` of each regime is
    averaged, one weight per regime, over ``splits["in_distribution"]`` and over
    ``splits["held_out"]``; ``degradation`` is held-out minus in-distribution, in the
    metric's units.  For an agent trained on several seeds the columns are means across
    seeds and the 95% CI of ``degradation`` is taken across seeds; a baseline (one run)
    gets point values.  Only regimes present in ``episodes`` count.
    """
    from rl_execution.metrics.stats import bootstrap_ci

    nan = float("nan")
    gaps: Dict[str, Dict[str, float]] = {}  # strategy -> {regime: mean paired gap}
    agent_of, trained = {}, {}
    for regime, reg in episodes.groupby("regime", sort=False):
        bench = reg[reg["strategy"] == benchmark].sort_values("episode")[metric]
        b = bench.to_numpy(dtype=float)
        if b.size == 0:
            continue
        for name, run in reg.groupby("strategy", sort=False):
            m = run.sort_values("episode")[metric].to_numpy(dtype=float)
            n = min(m.size, b.size)
            gaps.setdefault(str(name), {})[str(regime)] = float(np.mean(m[:n] - b[:n]))
            agent_of[str(name)] = str(run["agent"].iloc[0])
            trained[str(name)] = bool(run["seed"].notna().any())

    per_agent: Dict[str, List[Tuple[float, float]]] = {}
    for name, by_regime in gaps.items():
        inside = [g for r, g in by_regime.items() if r in splits["in_distribution"]]
        outside = [g for r, g in by_regime.items() if r in splits["held_out"]]
        if inside and outside:
            per_agent.setdefault(agent_of[name], []).append(
                (float(np.mean(inside)), float(np.mean(outside)))
            )

    rows = []
    for agent, pairs in per_agent.items():
        if agent == benchmark:
            continue
        ins, outs = np.array([p[0] for p in pairs]), np.array([p[1] for p in pairs])
        degradation = outs - ins
        is_trained = any(trained[n] for n in gaps if agent_of[n] == agent)
        ci = bootstrap_ci(degradation, n_boot=n_boot, rng=0) if len(pairs) >= 2 else (nan, nan)
        rows.append(
            {
                "strategy": agent,
                "n_seeds": len(pairs) if is_trained else "—",
                f"vs_{benchmark}_in": float(ins.mean()),
                f"vs_{benchmark}_held_out": float(outs.mean()),
                "degradation": float(degradation.mean()),
                "ci_low": float(ci[0]),
                "ci_high": float(ci[1]),
            }
        )
    return pd.DataFrame(rows)


def _markdown_table(df: pd.DataFrame, decimals: Optional[Dict[str, int]] = None) -> str:
    """Markdown table; floats get one decimal unless ``decimals`` names the column."""
    decimals = decimals or {}

    def fmt(v, col):
        if isinstance(v, float):
            if np.isnan(v):
                return "—"
            if col in decimals:
                return f"{v:.{decimals[col]}f}"
            return f"{v:.3g}" if abs(v) < 1e-2 and v != 0 else f"{v:.1f}"
        return str(v)

    lines = ["| " + " | ".join(df.columns) + " |", "|" + "---|" * len(df.columns)]
    lines += [
        "| " + " | ".join(fmt(v, c) for v, c in zip(row, df.columns)) + " |"
        for row in df.itertuples(index=False)
    ]
    return "\n".join(lines)


def cmd_report(args) -> None:
    from rl_execution import viz
    from rl_execution.experiments import SPLITS, get_regime, outside_randomized_support

    res_dir = Path(args.results) if args.results else RESULTS_DIR / args.experiment
    episodes = pd.read_csv(res_dir / "episodes.csv")
    meta = load_json(res_dir / "meta.json")
    block = 2 if meta.get("antithetic") else 1
    sched_path = res_dir / "schedules.csv"
    schedules = pd.read_csv(sched_path) if sched_path.exists() else None
    table = comparison_table(
        episodes, benchmark=args.benchmark, metric=args.metric, block=block, schedules=schedules
    )
    table.to_csv(res_dir / "comparison.csv", index=False)
    per_seed_table(episodes, args.benchmark, args.metric, schedules).to_csv(
        res_dir / "per_seed.csv", index=False
    )
    randomized = meta.get("trained_on") == ["randomized"]
    robustness = (
        split_degradation(episodes, SPLITS, benchmark=args.benchmark, metric=args.metric)
        if randomized
        else pd.DataFrame()
    )

    # validation curves and the checkpoint each run kept (validation seeds, not test seeds)
    curves, selection = {}, []
    for run in meta.get("runs", []):
        run_path = resolve_run_dir(run["run_dir"], args.runs_dir)
        if (run_path / "val_curve.csv").exists():
            curves[run["strategy"]] = pd.read_csv(run_path / "val_curve.csv")
        prov = load_json(run_path / "provenance.json") if run_path.exists() else {}
        if "selected_step" in prov:
            selection.append(
                {
                    "run": run["strategy"],
                    "J_untrained": prov["initial_val_objective_bps"],
                    "J_selected": prov["selected_val_objective_bps"],
                    "selected_step": f"{prov['selected_step']:,}",
                    "J_final": prov["final_val_objective_bps"],
                }
            )
    if curves:
        ensure_dir(res_dir / "figures")
        viz.plot_validation_curves(curves, save=str(res_dir / "figures" / "validation_curves.png"))

    shas = sorted({r["git_sha"] for r in meta.get("runs", []) if r.get("git_sha")})
    n_dirty = sum(bool(r.get("git_dirty")) for r in meta.get("runs", []))
    parts = [
        f"# Results: `{meta['experiment']}`",
        "",
        f"- Test episodes per strategy: {meta['episodes']} (seeds from {meta['base_seed']:,}"
        f"{', antithetic pairs' if block == 2 else ''})",
        f"- Trained runs: {len(meta.get('runs', []))}; code version(s): "
        + (", ".join(s[:10] for s in shas) or "n/a")
        + (f" ({n_dirty} trained with uncommitted changes)" if n_dirty else ""),
        "- `J_bps` is the objective the agents are rewarded on: implementation shortfall plus "
        "the Almgren-Chriss penalty on carried variance (lower is better). `eff_steps` is how "
        "many steps the order is effectively spread over (20 = TWAP, 1 = one block trade). "
        "`IS_p95` and `IS_cvar95` are the 95th percentile of implementation shortfall and the "
        "mean of its worst 5% (bps).",
        "- `L1_vs_AC` is the L1 distance between the strategy's mean schedule (fraction of the "
        "order traded at each step) and Almgren-Chriss's: 0 = the same shape, 2 = disjoint. "
        "For multi-seed agents it is the median across seeds.",
        f"- `vs_{args.benchmark}` is the mean paired difference in `{args.metric}` (negative = "
        f"better than {args.benchmark}). For multi-seed agents the 95% CI and p-value are "
        "across training seeds; `p_holm` is Holm-adjusted over every row of every table.",
        f"- `n_degenerate` counts trained seeds whose policy trades in fewer than "
        f"{DEGENERATE_EFFECTIVE_STEPS:g} effective steps -- a block trade, not an execution "
        "schedule. They are reported, never dropped.",
        "",
    ]
    cols = ["strategy", "n_seeds", "n_degenerate", "J_bps", "IS_bps", "IS_std", "IS_p95"]
    cols += ["IS_cvar95", "eff_steps", "L1_vs_AC"]
    cols += [f"vs_{args.benchmark}", "ci_low", "ci_high", "p_holm"]
    # E1 is judged on sub-bps gaps and an L1 bar of 0.10: print enough digits to read them
    precise = {c: 2 for c in ("J_bps", f"vs_{args.benchmark}", "ci_low", "ci_high")}
    precise["L1_vs_AC"] = 3
    fitted = meta.get("params", {})
    regimes = list(dict.fromkeys(table["regime"])) if not table.empty else []
    if randomized:  # E3: in-distribution and held-out regimes reported separately
        rest = [r for r in regimes if r not in SPLITS["in_distribution"] + SPLITS["held_out"]]
        sections = [
            ("In distribution", [r for r in regimes if r in SPLITS["in_distribution"]]),
            ("Held out", [r for r in regimes if r in SPLITS["held_out"]]),
            ("Other regimes", rest),
        ]
    else:
        sections = [("", regimes)]
    for label, members in sections:
        if not members:
            continue
        heading = "###" if label else "##"
        if label:
            parts += [f"## {label}", ""]
        for regime in members:
            sub = table[table["regime"] == regime]
            title = regime
            axes = outside_randomized_support(get_regime(regime)) if randomized else []
            if axes:
                title += f" (outside the training family on: {', '.join(axes)})"
            table_md = _markdown_table(sub[cols].sort_values("J_bps"), decimals=precise)
            parts += [f"{heading} {title}", "", table_md]
            parts.append("")
            beta = fitted.get(regime, {}).get("SignalRule", {}).get("beta")
            if beta is not None:
                parts += [f"SignalRule coefficient fitted on validation seeds: beta = {beta}.", ""]
            for fig in ("schedule", "risk_vs_cost", "is_distribution"):
                if (res_dir / "figures" / f"{regime}_{fig}.png").exists():
                    parts.append(f"![{regime} {fig}](figures/{regime}_{fig}.png)")
            parts.append("")
    if not robustness.empty:
        parts += [
            "## Robustness: in distribution vs held out",
            "",
            f"Mean paired gap to {args.benchmark} in `{args.metric}`, one weight per regime, over "
            "the in-distribution and the held-out regimes above; `degradation` is held out "
            "minus in distribution (positive = worse out of distribution). For multi-seed "
            "agents the 95% CI is across training seeds.",
            "",
            _markdown_table(robustness.sort_values("degradation"), decimals={"degradation": 2}),
            "",
        ]
    if selection:
        parts += [
            "## Checkpoint selection",
            "",
            "Mean objective (bps) on the validation seeds before training, at the checkpoint "
            "each run kept, and at the end of training. The test seeds above were never used "
            "for selection.",
            "",
            _markdown_table(pd.DataFrame(selection)),
            "",
        ]
    if curves:
        parts += ["![validation curves](figures/validation_curves.png)", ""]
    (res_dir / "REPORT.md").write_text("\n".join(parts), encoding="utf-8")
    print(f"Wrote {res_dir / 'REPORT.md'} and comparison.csv")


# --------------------------------------------------------------------------- sweep
def signal_sweep_table(
    episodes_by_experiment: Mapping[str, Tuple[pd.DataFrame, int]],
    benchmarks: Sequence[str] = ("AlmgrenChriss", "SignalRule"),
    metric: str = "objective_bps",
    n_boot: int = 5_000,
) -> pd.DataFrame:
    """E2: every strategy's improvement over each benchmark, against signal strength.

    ``episodes_by_experiment`` maps an experiment to its ``episodes.csv`` frame and the
    bootstrap block length (2 for antithetic pairs).  ``improvement`` is the negated paired
    gap of :func:`comparison_table` (positive = cheaper than the benchmark), so its CI is
    the gap's CI flipped -- across training seeds for multi-seed agents.  ``ic`` is the
    regime's target IC (NaN outside the signal sweep).  ``p_holm`` is Holm-adjusted over
    every tested row of the sweep, not per experiment.
    """
    from rl_execution.experiments import SIGNAL_TARGET_IC
    from rl_execution.metrics.stats import adjust_pvalues

    rows = []
    for experiment, (episodes, block) in episodes_by_experiment.items():
        for bench in benchmarks:
            table = comparison_table(
                episodes, benchmark=bench, metric=metric, block=block, n_boot=n_boot
            )
            for _, r in table[table["strategy"] != bench].iterrows():
                rows.append(
                    {
                        "experiment": experiment,
                        "regime": r["regime"],
                        "ic": SIGNAL_TARGET_IC.get(str(r["regime"]), float("nan")),
                        "benchmark": bench,
                        "strategy": r["strategy"],
                        "n_seeds": r["n_seeds"],
                        "J_bps": r["J_bps"],
                        "improvement": -r[f"vs_{bench}"],
                        "ci_low": -r["ci_high"],
                        "ci_high": -r["ci_low"],
                        "p_value": r["p_value"],
                    }
                )
    sweep = pd.DataFrame(rows)
    if sweep.empty:
        return sweep
    sweep["p_holm"] = np.nan
    tested = sweep["p_value"].notna()
    if tested.any():
        _, p_adj = adjust_pvalues(sweep.loc[tested, "p_value"].to_numpy(), method="holm")
        sweep.loc[tested, "p_holm"] = p_adj
    return sweep.sort_values(["benchmark", "strategy", "ic"], kind="stable").reset_index(drop=True)


def cmd_sweep(args) -> None:
    from rl_execution import viz

    results_root = Path(args.results_root) if args.results_root else RESULTS_DIR
    inputs = {}
    for experiment in args.experiments:
        res_dir = results_root / experiment
        meta = load_json(res_dir / "meta.json")
        block = 2 if meta.get("antithetic") else 1
        inputs[experiment] = (pd.read_csv(res_dir / "episodes.csv"), block)
    table = signal_sweep_table(inputs, metric=args.metric)
    out = ensure_dir(Path(args.out) if args.out else results_root / "sweep")
    table.to_csv(out / "sweep.csv", index=False)
    ensure_dir(out / "figures")
    viz.plot_signal_sweep(table, save=str(out / "figures" / "improvement_vs_ic.png"))

    cols = ["ic", "strategy", "n_seeds", "J_bps", "improvement", "ci_low", "ci_high", "p_holm"]
    decimals = {"ic": 3, "J_bps": 2, "improvement": 2, "ci_low": 2, "ci_high": 2}
    parts = [
        "# Signal sweep (E2)",
        "",
        f"- Experiments: {', '.join(args.experiments)}; metric `{args.metric}`.",
        "- `improvement` is how much cheaper the strategy is than the benchmark, paired "
        "episode by episode (positive = better). For multi-seed agents the 95% CI is across "
        "training seeds; `p_holm` is Holm-adjusted over every row of both tables.",
        "- `ic` is the target information coefficient of the order-book signal; real signals "
        "sit around 0.05-0.10 (shaded in the figure).",
        "",
    ]
    for bench, sub in table.groupby("benchmark", sort=False):
        parts += [f"## Improvement over {bench}", "", _markdown_table(sub[cols], decimals), ""]
    parts += ["![improvement vs IC](figures/improvement_vs_ic.png)", ""]
    (out / "SWEEP.md").write_text("\n".join(parts), encoding="utf-8")
    print(f"Wrote {out / 'SWEEP.md'}, sweep.csv and figures/improvement_vs_ic.png")


# --------------------------------------------------------------------------- real data
def cmd_fetch_data(args) -> None:
    from rl_execution.replay.sources import binance

    symbols = args.symbols or binance.DEFAULT_SYMBOLS
    months = binance.month_range(args.start, args.end)
    print(
        f"Fetching {len(symbols)} symbols x {len(months)} months of 1-minute bars "
        f"({args.start}..{args.end}) from {binance.ARCHIVE} into {args.raw_dir} ..."
    )
    binance.fetch_klines(symbols, args.start, args.end, Path(args.raw_dir), pause=args.pause)


def cmd_build_data(args) -> None:
    from rl_execution.replay.bins import build_dataset
    from rl_execution.replay.sources import binance

    symbols = args.symbols or binance.DEFAULT_SYMBOLS
    out = Path(args.processed_dir)
    print(f"Building {args.bin_minutes}-minute bins for {len(symbols)} symbols into {out} ...")
    table = build_dataset(
        Path(args.raw_dir), out, symbols, args.start, args.end, bin_minutes=args.bin_minutes
    )
    print(f"Wrote {len(table):,} bins, manifest.json and QUALITY.md")


def cmd_data_report(args) -> None:
    """Diagnostics of the real windows against the simulator's (S1.8 of the replay study)."""
    from rl_execution.replay import diagnostics as dg
    from rl_execution.replay import forecasts as fc
    from rl_execution.replay import report as rr
    from rl_execution.replay.bins import Splits, load_bins
    from rl_execution.replay.impact import almgren2005_participation, replay_base_config

    store, _, manifest = replay_store(args)
    out = ensure_dir(Path(args.out))
    bins = load_bins(Path(args.data_dir) / "processed" / args.dataset)
    in_split = Splits().of(bins["ts"]) == args.split
    facts = dg.facts_table(store, args.split, dg.simulator_reference())
    facts.to_csv(out / "stylised_facts.csv", index=False)
    ic = dg.signal_ic(store, args.split)
    ic.to_csv(out / "signal_ic.csv", index=False)
    profile = dg.intraday_profile(bins, in_split)
    profile.to_csv(out / "intraday_profile.csv", index=False)
    size = dg.order_size(store, args.split)
    size.to_csv(out / "order_size.csv", index=False)
    qlike = fc.qlike_comparison(bins, fc.volatility_candidates(bins), mask=in_split)
    qlike.to_csv(out / "forecasts.csv", index=False)
    participation = {
        liquidity: almgren2005_participation(replay_base_config(liquidity), ExecutionConfig())
        for liquidity in ("deep", "default")
    }
    save_json(
        {
            "dataset": args.dataset,
            "split": args.split,
            "sigma": args.sigma,
            "windows": store.n(args.split),
            "store_fingerprint": store.fingerprint(),
            "bins_sha256": manifest["bins_sha256"],
            "participation": participation,
        },
        out / "meta.json",
    )
    sessions = profile.assign(session=profile["bin_of_day"] // 24)
    by_session = sessions.groupby("session")["relative_variance"].mean()
    p = participation["default"]
    parts = [
        f"# Data diagnostics: {args.dataset}, {args.split} split",
        "",
        f"- {store.n(args.split):,} windows; volatility forecast `{args.sigma}`; store "
        f"`{store.fingerprint()[:16]}`.",
        "- Moves are each window's holding-step moves in units of the forecast volatility "
        "(normalised to 0.004 of the price), so a perfectly forecast Gaussian path has "
        "excess kurtosis 0, no autocorrelation, variance ratio 1 and realised/forecast 1.",
        "",
        "## Real windows vs the simulator's",
        "",
        rr.markdown_table(facts, decimals={c: 3 for c in facts.columns if c != "data"}),
        "",
        "## The order-flow signal (R3a)",
        "",
        "Pearson correlation of the imbalance feature at each decision time with the next "
        "step's move (the IC), with a 95% interval that resamples days. The simulator's "
        "default IC is 0.075 and the E2 sweep spans 0.025-0.20; its feature's persistence is "
        "0.85. `same_bin_corr` is the flow of a bin against that same bin's move (order flow "
        "moving the price as it trades, not a forecast). `prev_move_ic` (context only, no "
        "policy sees it) is the IC of the previous "
        "step's move.",
        "",
        rr.markdown_table(
            ic,
            decimals={
                c: 4
                for c in ic.columns
                if c.startswith(("ic", "prev")) or c in ("persistence", "feature_sd")
            },
        ),
        "",
        "## Volatility by time of day",
        "",
        "Mean squared 20-minute return relative to the day's mean, averaged over each "
        "window's eight hours: 00:00-08:00 UTC "
        f"{by_session.get(0, float('nan')):.2f}, 08:00-16:00 {by_session.get(1, float('nan')):.2f}, "
        f"16:00-24:00 {by_session.get(2, float('nan')):.2f}.",
        "",
        "## Volatility forecasts (QLIKE, lower is better)",
        "",
        rr.markdown_table(qlike, decimals={c: 4 for c in qlike.columns if c != "forecast"}),
        "",
        "## How big the simulated order is",
        "",
        f"By Almgren et al. (2005), a TWAP slice's temporary impact "
        f"({p['temp_bps_twap_slice']:.1f} bps at {p['sigma_horizon_bps']:.0f} bps of horizon "
        f"volatility) implies a participation of {100 * p['participation_temp']:.0f}% of "
        f"volume, and the total permanent impact ({p['perm_bps_total']:.0f} bps) "
        f"{100 * p['participation_perm_turnover_0.005']:.1f}-"
        f"{100 * p['participation_perm_turnover_0.01']:.1f}% (turnover 0.5-1% a day): roughly "
        "a tenth of the market's volume over the window. In money, per symbol:",
        "",
        rr.markdown_table(size, decimals={c: 0 for c in size.columns if c != "symbol"}),
        "",
    ]
    (out / "DIAGNOSTICS.md").write_text("\n".join(parts), encoding="utf-8")
    print(f"Wrote {out / 'DIAGNOSTICS.md'} and its tables")


def _store_options(args) -> dict:
    return {
        "mode": args.mode,
        "liquidity": args.liquidity,
        "seasonal": bool(args.seasonal),
        "impact_mult": float(args.impact_mult),
        "imbalance": args.imbalance,
        "sigma": args.sigma,
        "path": args.path,
    }


def replay_store(args):
    """The episode store a replay asks for: built from the binned data, cached on disk.

    A cached store is reused only if it was built from the same bins with the same options.
    Returns ``(store, path, manifest)``.
    """
    from rl_execution.replay.bins import load_bins
    from rl_execution.replay.episodes import EpisodeStore

    processed = Path(args.data_dir) / "processed" / args.dataset
    manifest = load_json(processed / "manifest.json")
    options = _store_options(args)
    name = "_".join(
        [
            args.dataset,
            options["mode"],
            options["liquidity"],
            "seasonal" if options["seasonal"] else "flat",
            f"sigma-{options['sigma']}",
            f"imb-{options['imbalance']}",
            f"path-{options['path']}",
            f"x{options['impact_mult']:g}",
        ]
    )
    path = Path(args.data_dir) / "stores" / name
    if path.with_suffix(".npz").exists() and path.with_suffix(".parquet").exists():
        store = EpisodeStore.load(path)
        from rl_execution.replay.episodes import STORE_VERSION

        args_ok = all(store.build_args.get(k) == v for k, v in options.items())
        args_ok &= store.build_args.get("version") == STORE_VERSION
        if args_ok and store.build_args.get("bins_sha256") == manifest["bins_sha256"]:
            return store, path, manifest
    store = EpisodeStore.build(load_bins(processed), **options)
    if store.build_args["bins_sha256"] != manifest["bins_sha256"]:
        raise ValueError("the binned data does not match its manifest; rerun rlx build-data")
    store.save(path)
    return store, path, manifest


def cmd_replay(args) -> None:
    from rl_execution.baselines import SignalRule
    from rl_execution.replay.runner import (
        fit_signal_rule,
        load_experiments,
        replay_baselines,
        replay_exec_config,
        run_replay,
    )
    from rl_execution.utils.provenance import git_is_dirty, git_sha

    store, store_path, manifest = replay_store(args)
    experiments = list(args.experiment or [])
    if experiments:
        runs, action_types, runs_meta, trained_ec = load_experiments(experiments, args.runs_dir)
    else:
        runs, action_types, runs_meta, trained_ec = {}, {}, [], None
    ec = replay_exec_config(trained_ec)
    if int(ec.horizon) != int(store.build_args["spec"]["horizon"]):
        raise ValueError(
            f"policies act over {ec.horizon} steps, the windows have a different count"
        )
    baselines = replay_baselines(seasonal=args.seasonal)
    if args.baselines is not None:
        baselines = {k: v for k, v in baselines.items() if k in set(args.baselines)}
    device = "cpu"
    if args.engine == "batched":
        from rl_execution.replay.batched import fit_signal_rule_batched, resolve_device

        device = str(resolve_device(args.device))
    params: Dict[str, dict] = {}
    fit_scores: Dict[float, float] = {}
    rule = baselines.get("SignalRule")
    if isinstance(rule, SignalRule):
        if args.engine == "batched":
            fit_scores = fit_signal_rule_batched(rule, store, ec, args.fit_windows, device)
        else:
            fit_scores = fit_signal_rule(rule, store, ec, n_windows=args.fit_windows)
        params["SignalRule"] = {"beta": rule.beta}
    n_windows = (
        store.n(args.split) if args.windows is None else min(args.windows, store.n(args.split))
    )
    how = f"batched on {device}" if args.engine == "batched" else "numpy engine"
    if args.engine == "numpy" and args.jobs > 1:
        how += f", {args.jobs} processes"
    print(
        f"Replaying {len(baselines)} baselines + {len(runs)} runs on {n_windows:,} {args.split} "
        f"windows x 2 directions ({args.mode}, {args.liquidity} book, imbalance {args.imbalance}"
        f"{', seasonal' if args.seasonal else ''}; {how}) ..."
    )
    task = {
        "store_path": str(store_path),
        "split": args.split,
        "baselines": list(baselines),
        "baseline_params": params,
        "experiments": experiments,
        "runs_dir": str(args.runs_dir),
        "exec_config": ec.to_dict(),
        "mirror": True,
        "label": args.label,
    }
    t0 = time.time()
    episodes, schedules = run_replay(
        task,
        store,
        loaded=({**baselines, **runs}, action_types),
        jobs=args.jobs,
        windows=n_windows,
        engine=args.engine,
        device=device,
    )
    out = ensure_dir(Path(args.out))
    episodes.to_parquet(out / "episodes.parquet", index=False)
    schedules.to_csv(out / "schedules.csv", index=False)
    summary = (
        episodes.groupby(["regime", "strategy"], sort=False)[
            ["objective_bps", "implementation_shortfall_bps", "risk_penalty_bps", "timing_exo_bps"]
        ]
        .mean()
        .reset_index()
    )
    summary.to_csv(out / "summary.csv", index=False)
    save_json(
        {
            "kind": "replay",
            "dataset": args.dataset,
            "split": args.split,
            "label": args.label,
            **_store_options(args),
            "windows": n_windows,
            "experiments": experiments,
            "baselines": list(baselines),
            "fit_windows": int(args.fit_windows),
            "engine": args.engine,
            "device": device,
            "store_fingerprint": store.fingerprint(),
            "store": store.build_args,
            "bins_sha256": manifest["bins_sha256"],
            "raw_sha256": manifest["raw_sha256"],
            "exec_config": ec.to_dict(),
            "params": params,
            "signal_rule_fit": {str(k): v for k, v in fit_scores.items()},
            "runs": runs_meta,
            "code": {"git_sha": git_sha(), "git_dirty": git_is_dirty()},
            "seconds": round(time.time() - t0, 1),
        },
        out / "meta.json",
    )
    print(f"Wrote {out / 'episodes.parquet'}, schedules.csv, summary.csv and meta.json")
    print(f"Next: rlx replay-report --results {out}")


def cmd_replay_report(args) -> None:
    from rl_execution.replay import report as rr

    res_dir = Path(args.results)
    meta = load_json(res_dir / "meta.json")
    episodes = pd.read_parquet(res_dir / "episodes.parquet")
    schedules = pd.read_csv(res_dir / "schedules.csv")
    table = rr.replay_comparison(episodes, schedules, benchmark=args.benchmark, metric=args.metric)
    table.to_csv(res_dir / "comparison.csv", index=False)
    seeds = rr.per_seed_gaps(episodes, args.benchmark, args.metric)
    seeds.to_csv(res_dir / "per_seed.csv", index=False)
    if meta.get("split") == "test":  # the sub-table scripts/reproduce_real.py --quick checks
        rr.quick_table(episodes, args.quick_windows, args.benchmark, args.metric).to_csv(
            res_dir / "quick.csv", index=False
        )
    parts = [f"# Replay: `{res_dir.name}`", ""] + rr.summary_lines(meta) + [""]
    cols = ["strategy", "n_seeds", "n_degenerate", "J_bps", "IS_bps", "IS_std", "IS_cvar95"]
    cols += ["eff_steps", "L1_vs_AC", f"vs_{args.benchmark}", "ci_low", "ci_high"]
    cols += ["day_ci_low", "day_ci_high", "p_holm"]
    precise = {c: 2 for c in ("J_bps", f"vs_{args.benchmark}", "ci_low", "ci_high")}
    precise.update({"day_ci_low": 2, "day_ci_high": 2, "L1_vs_AC": 3})
    parts += [
        f"`vs_{args.benchmark}` is the mean paired gap in `{args.metric}` (negative = cheaper). "
        "`ci_low`/`ci_high` is the across-seed 95% interval used for the simulator results "
        "(episode-level for baselines); `day_ci_low`/`day_ci_high` resamples calendar days "
        "and, for trained agents, training seeds too -- the interval to read on real data. "
        "`p_holm` is Holm-adjusted over the table.",
        "",
        rr.markdown_table(table[cols].sort_values("J_bps"), decimals=precise),
        "",
        "## Where the cost comes from",
        "",
        "Mean per episode, bps: `timing_exo` is what the real path did to the schedule (no "
        "impact assumption); `perm_cost` and `market_impact` are the impact model's charges; "
        "`fee` the commission. They add up to the implementation shortfall.",
        "",
    ]
    tcols = ["strategy", "IS_bps", "timing_exo_bps", "perm_cost_bps", "market_impact_bps"]
    tcols += ["fee_bps", f"timing_vs_{args.benchmark}", "timing_ci_low", "timing_ci_high"]
    parts += [
        rr.markdown_table(
            table[tcols].sort_values("IS_bps"),
            decimals={c: 2 for c in tcols if c != "strategy"},
        ),
        "",
    ]
    names = set(episodes["strategy"])
    risk = None
    if {"TWAP", "AlmgrenChriss"} <= names and meta.get("mode") == "normalised":
        risk = rr.risk_statistics(
            episodes,
            risk_aversion=float(meta["exec_config"]["reward"]["risk_aversion"]),
            model_sd_twap=rr.model_twap_sd_bps(),
        )
        save_json(risk, res_dir / "risk.json")
        parts += [
            "## Realised risk",
            "",
            f"- sd of IS: Almgren-Chriss {risk['sd_ac']:.1f}, TWAP {risk['sd_twap']:.1f} bps; "
            f"ratio {risk['sd_ratio']:.3f} [{risk['sd_ratio_ci_low']:.3f}, "
            f"{risk['sd_ratio_ci_high']:.3f}] (simulator 0.73).",
            f"- TWAP's sd over the model's {rr.model_twap_sd_bps():.1f} bps: "
            f"{risk['twap_sd_vs_model']:.3f} [{risk['twap_sd_vs_model_ci_low']:.3f}, "
            f"{risk['twap_sd_vs_model_ci_high']:.3f}].",
            f"- Mean-variance objective of Almgren-Chriss minus TWAP's: {risk['mv_gap']:.2f} "
            f"[{risk['mv_gap_ci_low']:.2f}, {risk['mv_gap_ci_high']:.2f}] bps.",
            "",
        ]
    if meta.get("mode") == "raw" or meta.get("seasonal"):
        bench = [b for b in ("AlmgrenChrissTV", args.benchmark, "TWAP") if b in names]
        bands = rr.band_comparison(episodes, benchmarks=list(dict.fromkeys(bench)))
        bands.to_csv(res_dir / "bands.csv", index=False)
        parts += [
            "## By volatility band (forecast / training volatility)",
            "",
            rr.markdown_table(bands, decimals={"gap": 2, "ci_low": 2, "ci_high": 2}),
            "",
        ]
    if risk is not None and set(episodes["agent"]) & set(rr.SIM_REFERENCES):
        rules = rr.reading_rules(
            episodes,
            table,
            risk,
            sim_root=Path(args.sim_root) if args.sim_root else None,
            p3b_reference=args.p3b_reference,
            benchmark=args.benchmark,
        )
        rules.to_csv(res_dir / "rules.csv", index=False)
        parts += [
            "## Pre-registered reading rules",
            "",
            "P1-P5 of `docs/prereg/real_data_replay.md`, evaluated mechanically. Intervals "
            "resample days and training seeds; `p_value` is the equivalence p-value for P1 and "
            "the two-sided p-value of 'no difference' otherwise; `p_holm` adjusts the headline "
            f"policy's P1, P4 and P5 together ({rr.HEADLINE}).",
            "",
            rr.markdown_table(
                rules,
                decimals={c: 3 for c in ("value", "ci_low", "ci_high", "p_value", "p_holm")},
            ),
            "",
        ]
    if args.paired_with:
        shuffled = pd.read_parquet(Path(args.paired_with) / "episodes.parquet")
        value = rr.signal_value(episodes, shuffled, metric=args.metric)
        value.to_csv(res_dir / "signal_value.csv", index=False)
        parts += [
            "## Value of the real signal (R3b)",
            "",
            f"`value` = J with the shuffled signal minus J with the real one, paired by window "
            f"and direction against `{Path(args.paired_with).name}` (positive = the real signal "
            "lowers the cost). Intervals resample days and training seeds.",
            "",
            rr.markdown_table(value, decimals={c: 3 for c in ("value", "ci_low", "ci_high")}),
            "",
        ]
    beta = meta.get("params", {}).get("SignalRule", {}).get("beta")
    if beta is not None:
        parts += [f"SignalRule coefficient fitted on validation windows: beta = {beta}.", ""]
    (res_dir / "REPORT.md").write_text("\n".join(parts), encoding="utf-8")
    print(f"Wrote {res_dir / 'REPORT.md'}, comparison.csv and per_seed.csv")


# --------------------------------------------------------------------------- entry point
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="rlx", description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)

    t = sub.add_parser("train", help="train one agent for one or more seeds")
    t.add_argument(
        "--agent",
        choices=["ppo", "dqn", "doubledqn", "vecppo"],
        default=None,
        help="vecppo = PPO on the batched torch env (the GPU path; --device cuda)",
    )
    t.add_argument("--config", default=None, help="YAML RunConfig; explicit flags override it")
    t.add_argument("--timesteps", type=int, default=None)
    t.add_argument("--regime", default=None, help="train on one named regime")
    t.add_argument("--randomized", action="store_true", help="train on the randomised family")
    t.add_argument("--seeds", default="0", help='e.g. "0", "0-9" or "0,3,5"')
    t.add_argument("--experiment", default=None, help="groups runs under runs/<experiment>/")
    t.add_argument("--runs-dir", default=str(RUNS_DIR))
    t.add_argument("--device", default=None, choices=["cpu", "cuda", "auto"])
    t.add_argument(
        "--n-envs", type=int, default=None, help="PPO environments (default 16; vecppo 256)"
    )
    t.add_argument(
        "--eval-every", type=int, default=None, help="validation scoring interval in env steps"
    )
    t.add_argument("--val-episodes", type=int, default=None, help="episodes per validation score")
    t.add_argument("--side", default="sell", choices=["buy", "sell"])
    t.add_argument("--inventory", type=float, default=10_000.0)
    t.add_argument("--horizon", type=int, default=20)
    t.add_argument("--overwrite", action="store_true", help="retrain seeds that already exist")
    t.add_argument("--progress", action="store_true")
    t.set_defaults(func=cmd_train)

    e = sub.add_parser("evaluate", help="score every run + baselines on held-out test seeds")
    e.add_argument("--experiment", required=True)
    e.add_argument("--runs-dir", default=str(RUNS_DIR))
    e.add_argument("--out", default=None, help="default: results/<experiment>")
    e.add_argument("--regimes", nargs="+", default=None)
    e.add_argument("--include-brownian", action="store_true")
    e.add_argument("--episodes", type=int, default=400)
    e.add_argument("--base-seed", type=int, default=TEST_BASE_SEED)
    e.add_argument("--antithetic", action="store_true", help="evaluate in Z / -Z pairs")
    e.add_argument(
        "--jobs", type=int, default=1, help="regimes evaluated in parallel processes (default 1)"
    )
    e.set_defaults(func=cmd_evaluate)

    r = sub.add_parser("report", help="aggregate evaluation results into REPORT.md")
    r.add_argument("--experiment", required=True)
    r.add_argument("--results", default=None, help="default: results/<experiment>")
    r.add_argument(
        "--runs-dir",
        default=str(RUNS_DIR),
        help="where to look up run folders recorded on another machine",
    )
    r.add_argument("--benchmark", default="AlmgrenChriss")
    r.add_argument(
        "--metric",
        default="objective_bps",
        choices=["objective_bps", "implementation_shortfall_bps"],
        help="what the paired comparison is made on",
    )
    r.set_defaults(func=cmd_report)

    s = sub.add_parser("sweep", help="E2: edge over AC and SignalRule against signal strength")
    s.add_argument(
        "--experiments", nargs="+", required=True, help="evaluated experiments, one per IC"
    )
    s.add_argument("--results-root", default=None, help="default: results/")
    s.add_argument("--out", default=None, help="default: results/sweep")
    s.add_argument(
        "--metric",
        default="objective_bps",
        choices=["objective_bps", "implementation_shortfall_bps"],
    )
    s.set_defaults(func=cmd_sweep)

    f = sub.add_parser(
        "fetch-data", help="download public market data (resumable, checksum-verified)"
    )
    f.add_argument("--source", default="binance-um", choices=["binance-um"])
    f.add_argument("--symbols", nargs="+", default=None, help="default: the ten of the study")
    f.add_argument("--start", default="2021-10", help="first month, YYYY-MM")
    f.add_argument("--end", default="2026-09", help="last month, YYYY-MM")
    f.add_argument("--raw-dir", default=str(DATA_DIR / "raw"))
    f.add_argument("--pause", type=float, default=0.2, help="seconds between downloads")
    f.set_defaults(func=cmd_fetch_data)

    b = sub.add_parser("build-data", help="bin the raw bars; write manifest.json and QUALITY.md")
    b.add_argument("--source", default="binance-um", choices=["binance-um"])
    b.add_argument("--symbols", nargs="+", default=None, help="default: the ten of the study")
    b.add_argument("--start", default="2021-10")
    b.add_argument("--end", default="2026-09")
    b.add_argument("--bin-minutes", type=int, default=20)
    b.add_argument("--raw-dir", default=str(DATA_DIR / "raw"))
    b.add_argument("--processed-dir", default=str(DATA_DIR / "processed" / "binance_um"))
    b.set_defaults(func=cmd_build_data)

    rp = sub.add_parser("replay", help="score runs + baselines on real market windows")
    rp.add_argument("--experiment", nargs="*", default=None, help="one or more experiments")
    rp.add_argument("--runs-dir", default=str(RUNS_DIR))
    rp.add_argument("--dataset", default="binance_um")
    rp.add_argument("--data-dir", default=str(DATA_DIR))
    rp.add_argument("--split", default="validation", choices=["validation", "test"])
    rp.add_argument("--mode", default="normalised", choices=["normalised", "raw"])
    rp.add_argument("--liquidity", default="deep", choices=["deep", "default"])
    rp.add_argument("--seasonal", action="store_true", help="intraday volatility pattern")
    rp.add_argument("--imbalance", default="flow", choices=["flow", "zero", "shuffled"])
    rp.add_argument("--path", default="real", choices=["real", "shuffled"], help="placebo F3a")
    rp.add_argument(
        "--sigma",
        default="ewma_1d",
        choices=["flat", "ewma_1d", "ewma_2d", "ewma_4d"],
        help="volatility forecast (default: the best by QLIKE on the validation split)",
    )
    rp.add_argument("--impact-mult", type=float, default=1.0)
    rp.add_argument("--baselines", nargs="*", default=None, help="default: all of them")
    rp.add_argument("--windows", type=int, default=None, help="score only the first N windows")
    rp.add_argument("--fit-windows", type=int, default=2000, help="validation windows for beta")
    rp.add_argument(
        "--engine",
        default="numpy",
        choices=["numpy", "batched"],
        help="numpy: the reference env, one episode at a time (--jobs processes); batched: "
        "every window at once on --device, checked against numpy episode by episode",
    )
    rp.add_argument("--device", default="cpu", choices=["cpu", "cuda", "auto"])
    rp.add_argument("--jobs", type=int, default=1, help="numpy engine: worker processes")
    rp.add_argument("--label", default="real", help="the `regime` label of the episodes")
    rp.add_argument("--out", required=True)
    rp.set_defaults(func=cmd_replay)

    rr = sub.add_parser("replay-report", help="tables and REPORT.md for a replay run")
    rr.add_argument("--results", required=True)
    rr.add_argument("--benchmark", default="AlmgrenChriss")
    rr.add_argument(
        "--metric",
        default="objective_bps",
        choices=["objective_bps", "implementation_shortfall_bps"],
    )
    rr.add_argument("--quick-windows", type=int, default=4000)
    rr.add_argument(
        "--sim-root", default=str(RESULTS_DIR), help="committed simulator results (for P1b)"
    )
    rr.add_argument(
        "--p3b-reference",
        type=float,
        default=None,
        help="TWAP's sd / model on validation, frozen in the pre-registration (P3b)",
    )
    rr.add_argument(
        "--paired-with",
        default=None,
        help="R3b: a run on the same windows with the shuffled signal (value of the signal)",
    )
    rr.set_defaults(func=cmd_replay_report)

    dr = sub.add_parser("data-report", help="real windows vs the simulator's; the signal's IC")
    dr.add_argument("--dataset", default="binance_um")
    dr.add_argument("--data-dir", default=str(DATA_DIR))
    dr.add_argument("--split", default="validation", choices=["validation", "test"])
    dr.add_argument("--sigma", default="ewma_1d", choices=["flat", "ewma_1d", "ewma_2d", "ewma_4d"])
    dr.add_argument("--out", required=True)
    dr.set_defaults(
        func=cmd_data_report,
        mode="normalised",
        liquidity="deep",
        seasonal=False,
        impact_mult=1.0,
        imbalance="flow",
        path="real",
    )
    return parser


def main(argv: Optional[List[str]] = None) -> None:
    configure_cli_warnings()
    args = build_parser().parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
