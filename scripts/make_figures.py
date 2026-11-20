#!/usr/bin/env python
"""Figures for RESULTS.md and REAL_DATA.md, drawn from the committed results (a light and a
dark version).

    python scripts/make_figures.py                     # all figures -> docs/figures/
    python scripts/make_figures.py --compute-frontier  # first re-trace AC's frontier (~1 min)
    python scripts/make_figures.py --compute-tails     # first re-derive the real IS tails

Everything is read from committed files under ``results/``: ``per_seed.csv`` and
``comparison.csv`` from ``rlx report``, ``schedules.csv`` from ``rlx evaluate``, the E2
``sweep.csv`` files, the lab's ``bench/throughput.csv``, and ``frontier/ac_frontier.csv``
(Almgren-Chriss at a range of risk aversions on the E1 test block, written by
``--compute-frontier``); for the real-data replay, the tables under ``results/real/`` and
``real/is_tails.csv`` (the upper tail of TWAP's and Almgren-Chriss's implementation
shortfall on the simulator and on real paths, written by ``--compute-tails`` from R1's
per-episode table, which needs the market data). Colour marks the learned agents only (SB3
PPO, VecPPO, DoubleDQN); baselines are drawn in neutral ink with their own line styles, so
a colour always means the same agent across figures.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
FIGURES = ROOT / "docs" / "figures"
FRONTIER = RESULTS / "frontier" / "ac_frontier.csv"

#: Chart surfaces and inks; the three agent colours validated together (colour-blind safe
#: in every pair, both modes).
THEMES: Dict[str, Dict[str, str]] = {
    "light": {
        "surface": "#fcfcfb",
        "ink": "#0b0b0b",
        "ink2": "#52514e",
        "muted": "#898781",
        "grid": "#e1e0d9",
        "axis": "#c3c2b7",
        "band": "#f0efec",
        "PPO": "#2a78d6",
        "VecPPO": "#eb6834",
        "DoubleDQN": "#1baf7a",
    },
    "dark": {
        "surface": "#1a1a19",
        "ink": "#f0efec",
        "ink2": "#c3c2b7",
        "muted": "#898781",
        "grid": "#2c2c2a",
        "axis": "#383835",
        "band": "#262624",
        "PPO": "#3987e5",
        "VecPPO": "#d95926",
        "DoubleDQN": "#199e70",
    },
}


def setup(theme: Dict[str, str]) -> None:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Segoe UI", "Helvetica", "Arial", "DejaVu Sans"],
            "font.size": 10,
            "axes.facecolor": theme["surface"],
            "figure.facecolor": theme["surface"],
            "savefig.facecolor": theme["surface"],
            "axes.edgecolor": theme["axis"],
            "axes.labelcolor": theme["ink2"],
            "axes.titlecolor": theme["ink"],
            "axes.titlesize": 11,
            "axes.titleweight": "bold",
            "axes.titlelocation": "left",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.color": theme["grid"],
            "grid.linewidth": 0.6,
            "xtick.color": theme["muted"],
            "ytick.color": theme["muted"],
            "xtick.labelcolor": theme["ink2"],
            "ytick.labelcolor": theme["ink2"],
            "legend.frameon": False,
            "legend.labelcolor": theme["ink2"],
            "lines.linewidth": 1.8,
            "lines.solid_capstyle": "round",
        }
    )


def save(fig, name: str, mode: str) -> Path:
    FIGURES.mkdir(parents=True, exist_ok=True)
    path = FIGURES / f"{name}{'' if mode == 'light' else '-dark'}.png"
    fig.savefig(path, dpi=180, bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)
    return path


def read(name: str, file: str) -> pd.DataFrame:
    return pd.read_csv(RESULTS / name / file)


def agent_row(name: str, agent: str) -> pd.Series:
    table = read(name, "comparison.csv")
    return table[table["strategy"] == agent].iloc[0]


# ----------------------------------------------------------------------------- E1
#: The E1 configurations, top to bottom: (label, results folder, agent, filled marker).
E1_ROWS = [
    ("DoubleDQN, 2M steps (E1)", "e1", "DoubleDQN", True),
    ("PPO, 2M steps (E1)", "e1", "PPO", False),
    ("PPO, 5M steps (E1b)", "e1b_5m_10seed", "PPO", True),
    ("VecPPO, 5M, 256 envs (GPU)", "e1_vec", "VecPPO", False),
    ("VecPPO tuned, 50M, 4,096 envs", "e1t_C", "VecPPO", True),
]


def fig_e1_gaps(t: Dict[str, str], mode: str) -> Path:
    """Per-seed gap to the optimum, with the across-seed mean and its 95% CI."""
    fig, ax = plt.subplots(figsize=(8.2, 3.9))
    for y, (label, name, agent, filled) in enumerate(E1_ROWS[::-1]):
        seeds = read(name, "per_seed.csv")
        gaps = seeds.loc[seeds["agent"] == agent, "vs_AlmgrenChriss"].to_numpy()
        row = agent_row(name, agent)
        colour = t[agent]
        jitter = np.linspace(-0.12, 0.12, gaps.size)
        ax.scatter(gaps, y + jitter, s=16, color=colour, alpha=0.55, linewidths=0, zorder=3)
        ax.plot([row["ci_low"], row["ci_high"]], [y + 0.3] * 2, color=colour, lw=2.2, zorder=4)
        ax.scatter(
            [row["vs_AlmgrenChriss"]],
            [y + 0.3],
            s=46,
            zorder=5,
            color=colour if filled else t["surface"],
            edgecolors=colour,
            linewidths=1.6,
        )
        ax.annotate(
            f"{row['vs_AlmgrenChriss']:+.2f}  [{row['ci_low']:.2f}, {row['ci_high']:.2f}]",
            (row["ci_high"], y + 0.3),
            xytext=(8, 0),
            textcoords="offset points",
            va="center",
            fontsize=8.5,
            color=t["ink2"],
        )
    ax.axvline(0.0, color=t["ink"], lw=1.2, zorder=2)
    ax.axvline(0.5, color=t["muted"], lw=1.0, ls=(0, (2, 2)), zorder=2)
    top = len(E1_ROWS) - 0.35
    ax.text(-0.02, top, "optimum", ha="right", color=t["ink2"], fontsize=8.5)
    ax.text(0.52, top, "E1 tolerance (0.5 bps)", ha="left", color=t["muted"], fontsize=8.5)
    ax.set_yticks(range(len(E1_ROWS)), [r[0] for r in E1_ROWS[::-1]])
    ax.set_ylim(-0.5, len(E1_ROWS) - 0.1)
    ax.set_xlim(-0.35, 3.0)
    ax.grid(axis="y", visible=False)
    ax.tick_params(axis="y", length=0)
    ax.set_xlabel("objective above the optimum, bps (test block; dots = training seeds)")
    ax.set_title("E1: how far each learner ends from the provable optimum")
    return save(fig, "e1_gap_to_optimum", mode)


def fig_e1_schedule(t: Dict[str, str], mode: str) -> Path:
    """Mean trade schedule (share of the order per step) against Almgren-Chriss and TWAP."""

    def mean_schedule(name: str, agent: str) -> np.ndarray:
        s = read(name, "schedules.csv")
        s = s[s["agent"] == agent]
        return s.groupby("step")["fraction"].mean().sort_index().to_numpy() * 100

    steps = np.arange(1, 21)
    fig, ax = plt.subplots(figsize=(8.2, 4.0))
    ax.plot(steps, mean_schedule("e1", "TWAP"), color=t["muted"], ls=(0, (4, 3)), label="TWAP")
    ax.plot(steps, mean_schedule("e1", "AlmgrenChriss"), color=t["ink"], label="Almgren-Chriss")
    series = [
        ("PPO, 2M (E1)", "e1", "PPO", (0, (5, 2))),
        ("PPO, 5M (E1b)", "e1b_5m_10seed", "PPO", "-"),
        ("DoubleDQN, 2M (E1)", "e1", "DoubleDQN", "-"),
        ("VecPPO tuned", "e1t_C", "VecPPO", "-"),
    ]
    for label, name, agent, ls in series:
        ax.plot(steps, mean_schedule(name, agent), color=t[agent], ls=ls, label=label)
    ax.set_xticks([1, 5, 10, 15, 20])
    ax.set_xlim(0.5, 20.5)
    ax.set_ylim(0, None)
    ax.grid(axis="x", visible=False)
    ax.set_xlabel("step (20 decision steps)")
    ax.set_ylabel("share of the order traded, %")
    ax.legend(loc="upper right", fontsize=9, ncols=2)
    ax.set_title("E1: mean schedule across seeds, test block")
    return save(fig, "e1_schedule", mode)


def compute_frontier() -> Path:
    """Almgren-Chriss at several risk aversions on the E1 test block (5,000 antithetic)."""
    from rl_execution.backtest import compare_strategies
    from rl_execution.baselines import AlmgrenChriss
    from rl_execution.config import ExecutionConfig, ac_risk_aversion
    from rl_execution.envs import ExecutionEnv
    from rl_execution.experiments import get_regime

    market, execution = get_regime("abm_ac_optimal"), ExecutionConfig()
    matched = ac_risk_aversion(market, execution)
    multiples = [0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 2.5, 3.0, 4.0]
    results = compare_strategies(
        lambda: ExecutionEnv(market, execution),
        {k: AlmgrenChriss(risk_aversion=matched * k) for k in multiples},
        n_episodes=5000,
        base_seed=2_000_000,
        antithetic=True,
        progress=False,
    )
    rows = []
    for k, res in results.items():
        is_bps = np.array([m["implementation_shortfall_bps"] for m in res.episode_metrics])
        j_bps = np.array([m["objective_bps"] for m in res.episode_metrics])
        # the same estimators as the report's comparison table (sample sd, ddof=1)
        rows.append(
            {
                "lambda_multiple": k,
                "IS_bps": float(is_bps.mean()),
                "IS_std": float(is_bps.std(ddof=1)),
                "J_bps": float(j_bps.mean()),
            }
        )
    FRONTIER.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(FRONTIER, index=False)
    return FRONTIER


def fig_frontier(t: Dict[str, str], mode: str) -> Path:
    """Mean cost against its spread: AC's frontier over risk aversion, and where agents sit."""
    front = pd.read_csv(FRONTIER)
    fig, ax = plt.subplots(figsize=(8.2, 4.4))
    ax.plot(
        front["IS_std"],
        front["IS_bps"],
        color=t["ink"],
        lw=1.4,
        zorder=2,
        label="Almgren-Chriss at other risk aversions",
    )
    ax.scatter(front["IS_std"], front["IS_bps"], s=12, color=t["ink"], zorder=3)
    labels = {0.0: "TWAP (0)", 0.5: "0.5λ", 1.0: "λ: the optimum", 1.5: "1.5λ", 2.0: "2λ"}
    for _, r in front.iterrows():
        k = float(r["lambda_multiple"])
        if k in labels:
            ax.annotate(
                labels[k],
                (r["IS_std"], r["IS_bps"]),
                xytext=(-8, 8) if k == 0 else (-10, -4),
                textcoords="offset points",
                ha="right",
                va="top" if k else "bottom",
                fontsize=8.5,
                color=t["ink2"],
            )
    best = front[front["lambda_multiple"] == 1.0].iloc[0]
    ax.scatter([best["IS_std"]], [best["IS_bps"]], s=60, color=t["ink"], zorder=4)
    points = [
        ("DoubleDQN 2M", "e1", "DoubleDQN", True),
        ("PPO 2M", "e1", "PPO", False),
        ("PPO 5M", "e1b_5m_10seed", "PPO", True),
        ("VecPPO tuned", "e1t_C", "VecPPO", True),
    ]
    for label, name, agent, filled in points:
        row = agent_row(name, agent)
        ax.scatter(
            [row["IS_std"]],
            [row["IS_bps"]],
            s=52,
            zorder=5,
            color=t[agent] if filled else t["surface"],
            edgecolors=t["surface"] if filled else t[agent],
            linewidths=1.6,
            label=label,
        )
    ax.set_xlim(54, 101)
    ax.set_ylim(18.3, 26.6)
    ax.set_xlabel("spread of implementation shortfall: sd across episodes, bps")
    ax.set_ylabel("mean implementation shortfall, bps")
    ax.legend(loc="upper right", fontsize=9)
    ax.set_title("E1: cost against risk (λ = the risk aversion the agents are rewarded with)")
    return save(fig, "e1_frontier", mode)


# ----------------------------------------------------------------------------- E2
def fig_e2(t: Dict[str, str], mode: str) -> Path:
    """Improvement over AC, and over SignalRule, against the signal's IC."""
    sb3, tuned = read("e2", "sweep.csv"), read("e2_tuned", "sweep.csv")
    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.2))
    for ax, bench in zip(axes, ["AlmgrenChriss", "SignalRule"]):
        ax.axvspan(0.05, 0.10, color=t["band"], zorder=0, lw=0)
        ax.axhline(0.0, color=t["ink"], lw=1.1, zorder=1)
        lines = [
            ("PPO (SB3, 5M)", sb3, "PPO", t["PPO"]),
            ("VecPPO tuned", tuned, "VecPPO", t["VecPPO"]),
        ]
        if bench == "AlmgrenChriss":
            lines.append(("SignalRule (2-line rule)", sb3, "SignalRule", t["ink2"]))
        for label, frame, agent, colour in lines:
            d = frame[(frame["benchmark"] == bench) & (frame["strategy"] == agent)]
            d = d.sort_values("ic")
            ls = (0, (1.5, 2)) if agent == "SignalRule" else "-"
            ax.errorbar(
                d["ic"],
                d["improvement"],
                yerr=[d["improvement"] - d["ci_low"], d["ci_high"] - d["improvement"]],
                color=colour,
                ls=ls,
                marker="o",
                ms=5,
                capsize=0,
                elinewidth=1.4,
                label=label,
                zorder=3,
            )
        ax.set_xticks([0, 0.025, 0.05, 0.10, 0.20], ["0", ".025", ".05", ".10", ".20"])
        ax.grid(axis="x", visible=False)
        ax.set_xlabel("information coefficient of the order-book signal")
    axes[0].set_ylabel("cheaper than Almgren-Chriss, bps")
    axes[0].set_title("E2: saving over Almgren-Chriss")
    axes[0].legend(loc="upper left", fontsize=9)
    axes[1].set_ylabel("cheaper than SignalRule, bps")
    axes[1].set_title("E2: learned policy vs the two-line SignalRule")
    axes[1].set_ylim(-1.0, 1.6)
    axes[1].text(0.2, 0.06, "SignalRule", ha="right", fontsize=8.5, color=t["ink2"])
    axes[1].legend(loc="upper left", fontsize=9)
    for ax in axes:
        bottom = ax.get_ylim()[0]
        ax.text(
            0.075,
            bottom,
            "real signals\n",
            ha="center",
            va="bottom",
            fontsize=8.5,
            color=t["muted"],
        )
    fig.tight_layout(w_pad=3.0)
    return save(fig, "e2_signal_sweep", mode)


# ----------------------------------------------------------------------------- E3
def fig_e3(t: Dict[str, str], mode: str) -> Path:
    """Gap to AC in each regime, in-distribution and held out; off-scale values labelled."""
    from rl_execution.experiments import HELD_OUT, IN_DISTRIBUTION

    table = read("e3", "comparison.csv")
    regimes = IN_DISTRIBUTION + HELD_OUT
    lo, hi = -6.5, 10.5
    fig, ax = plt.subplots(figsize=(8.2, 5.6))
    ys = {r: len(regimes) - 1 - i - (0.6 if r in HELD_OUT else 0.0) for i, r in enumerate(regimes)}
    styles = [
        ("TWAP", t["muted"], "o", t["surface"]),
        ("SignalRule", t["ink2"], "D", t["ink2"]),
        ("PPO", t["PPO"], "o", t["PPO"]),
    ]
    off_scale: Dict[str, list] = {}
    for agent, colour, marker, face in styles:
        for i, regime in enumerate(regimes):
            r = table[(table["regime"] == regime) & (table["strategy"] == agent)].iloc[0]
            y, x = ys[regime], float(r["vs_AlmgrenChriss"])
            if agent == "PPO" and r["ci_low"] < hi:
                ax.plot(
                    [max(r["ci_low"], lo), min(r["ci_high"], hi)], [y] * 2, color=colour, lw=2.2
                )
            label = (agent if agent != "PPO" else "PPO, 10 seeds (95% CI)") if i == 0 else None
            if x > hi:  # drawn as an arrow at the edge, its value written beside it
                ax.scatter([hi], [y], marker=">", s=40, color=colour, zorder=4, label=label)
                off_scale.setdefault(regime, []).append(f"{agent} {x:+.1f}")
                continue
            ax.scatter(
                [x],
                [y],
                marker=marker,
                s=34,
                color=face,
                edgecolors=colour,
                linewidths=1.4,
                zorder=4,
                label=label,
            )
    for regime, values in off_scale.items():
        ax.annotate(
            "off scale: " + ", ".join(values),
            (hi, ys[regime]),
            xytext=(-10, 0),
            textcoords="offset points",
            ha="right",
            va="center",
            fontsize=8.5,
            color=t["ink2"],
        )
    ax.axvline(0.0, color=t["ink"], lw=1.1, zorder=1)
    ax.axhline(len(regimes) - len(IN_DISTRIBUTION) - 0.8, color=t["axis"], lw=0.8)
    for group, name in ((IN_DISTRIBUTION, "inside the training family"), (HELD_OUT, "held out")):
        ax.text(lo + 0.1, ys[group[0]] + 0.5, name, va="bottom", fontsize=8.5, color=t["muted"])
    ax.set_yticks([ys[r] for r in regimes], [r.replace("_", " ") for r in regimes])
    ax.set_xlim(lo, hi)
    ax.set_ylim(ys[HELD_OUT[-1]] - 0.6, ys[IN_DISTRIBUTION[0]] + 1.1)
    ax.grid(axis="y", visible=False)
    ax.tick_params(axis="y", length=0)
    ax.set_xlabel("objective vs Almgren-Chriss in that regime, bps (negative = cheaper)")
    ax.legend(loc="upper right", fontsize=9)
    ax.set_title("E3: one policy trained on a randomised family, scored inside and outside it")
    return save(fig, "e3_robustness", mode)


# ----------------------------------------------------------------------------- Phase 4
def fig_throughput(t: Dict[str, str], mode: str) -> Path:
    """GPU throughput against batch size, with the CPU baselines as reference lines.

    The batched env's and VecPPO's own CPU rows are left out: on the lab machine's shared
    CPU they changed by up to 37x between two runs (see RESULTS.md).
    """
    bench = read("bench", "throughput.csv")
    fig, ax = plt.subplots(figsize=(8.2, 4.2))
    series = [
        ("batched env, GPU", "batched env", t["DoubleDQN"]),
        ("VecPPO training, GPU", "VecPPO", t["VecPPO"]),
    ]
    for label, what, colour in series:
        d = bench[(bench["what"] == what) & (bench["device"] == "cuda")].sort_values("n_envs")
        ax.plot(d["n_envs"], d["steps_per_s"], color=colour, marker="o", ms=4, label=label)
    for what, colour, text in [
        ("numpy env", t["muted"], "numpy env, 1 core"),
        ("SB3 PPO", t["PPO"], "SB3 PPO training, 16 envs"),
    ]:
        v = float(bench.loc[bench["what"] == what, "steps_per_s"].iloc[0])
        ax.axhline(v, color=colour, lw=1.0, ls=(0, (1.5, 2)))
        ax.text(3e5, v * 1.15, text, ha="right", fontsize=8.5, color=t["ink2"])
    ax.axhline(1e6, color=t["ink"], lw=0.8, ls=(0, (6, 3)))
    ax.text(3e5, 1.15e6, "target: 1M env steps/s", ha="right", fontsize=8.5, color=t["ink2"])
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(150, 4e5)
    ax.set_xlabel("environments stepped together (N)")
    ax.set_ylabel("environment steps per second")
    ax.legend(loc="upper left", fontsize=9)
    ax.set_title("Phase 4: throughput on one GPU (lab machine, RTX 4000 Ada)")
    return save(fig, "throughput", mode)


# ----------------------------------------------------------------------------- real data
#: The R1 families, top to bottom: (label, simulator results folder, its agent, the agent's
#: name in the replay results).
R1_FAMILIES = [
    ("DoubleDQN, 2M (E1)", "e1", "DoubleDQN", "DoubleDQN@e1"),
    ("PPO, 2M (E1)", "e1", "PPO", "PPO@e1"),
    ("PPO, 5M (E1b)", "e1b_5m_10seed", "PPO", "PPO@e1b_5m"),
    ("VecPPO tuned", "e1t_C", "VecPPO", "VecPPO@e1t_C"),
]


def fig_real_gaps(t: Dict[str, str], mode: str) -> Path:
    """Gap to AC per training seed on the simulator's test block and on real paths (paired)."""
    real_seeds = read("real/r1", "per_seed.csv")
    real_rows = read("real/r1", "comparison.csv").set_index("strategy")
    fig, ax = plt.subplots(figsize=(8.6, 5.0))
    ticks, labels = [], []
    for i, (label, name, agent, real_agent) in enumerate(R1_FAMILIES[::-1]):
        colour, y_sim, y_real = t[agent], 2.0 * i + 0.7, 2.0 * i
        sim_seeds = read(name, "per_seed.csv")
        sim = sim_seeds[sim_seeds["agent"] == agent].set_index("seed")["vs_AlmgrenChriss"]
        real = real_seeds[real_seeds["agent"] == real_agent].set_index("seed")["vs_AlmgrenChriss"]
        for seed in sim.index:  # the same weights on both kinds of path
            ax.plot([sim[seed], real[seed]], [y_sim, y_real], color=colour, lw=0.7, alpha=0.35)
        ax.scatter(sim, [y_sim] * sim.size, s=22, color=t["surface"], edgecolors=colour, lw=1.2)
        ax.scatter(real, [y_real] * real.size, s=22, color=colour, linewidths=0, zorder=3)
        sim_row, real_row = agent_row(name, agent), real_rows.loc[real_agent]
        right = max(sim.max(), real.max(), sim_row["ci_high"], real_row["day_ci_high"])
        for y, row, lo, hi, where in (
            (y_sim, sim_row, "ci_low", "ci_high", "simulator"),
            (y_real, real_row, "day_ci_low", "day_ci_high", "real paths"),
        ):
            ax.plot([row[lo], row[hi]], [y + 0.22] * 2, color=colour, lw=2.2, zorder=4)
            ax.scatter([row["vs_AlmgrenChriss"]], [y + 0.22], s=34, color=colour, zorder=5)
            ax.annotate(
                f"{where} {row['vs_AlmgrenChriss']:+.2f}  [{row[lo]:.2f}, {row[hi]:.2f}]",
                (right, y + 0.1),
                xytext=(10, 0),
                textcoords="offset points",
                va="center",
                fontsize=8.5,
                color=t["ink2"],
            )
        ticks += [y_sim + 0.1, y_real + 0.1]
        labels += [f"{label}, simulator", "real paths"]
    ax.axvline(0.0, color=t["ink"], lw=1.2, zorder=2)
    for x in (-0.5, 0.5):
        ax.axvline(x, color=t["muted"], lw=1.0, ls=(0, (2, 2)), zorder=2)
    top = 2.0 * len(R1_FAMILIES) - 0.75
    ax.text(0.52, top, "P1 margin (±0.5 bps)", ha="left", color=t["muted"], fontsize=8.5)
    ax.set_yticks(ticks, labels)
    ax.set_ylim(-0.5, top + 0.4)
    ax.set_xlim(-0.6, 3.6)
    ax.grid(axis="y", visible=False)
    ax.tick_params(axis="y", length=0)
    ax.set_xlabel(
        "objective above Almgren-Chriss, bps (dots = training seeds, lines join the same seed)"
    )
    ax.set_title("R1: each training seed on the simulator and on real price paths")
    return save(fig, "real_gap_per_seed", mode)


def fig_real_schedule(t: Dict[str, str], mode: str) -> Path:
    """Mean trade schedule on real paths (test period) against Almgren-Chriss and TWAP."""
    schedules = read("real/r1", "schedules.csv")

    def mean_schedule(agent: str) -> np.ndarray:
        s = schedules[schedules["agent"] == agent]
        return s.groupby("step")["fraction"].mean().sort_index().to_numpy() * 100

    steps = np.arange(1, 21)
    fig, ax = plt.subplots(figsize=(8.2, 4.0))
    ax.plot(steps, mean_schedule("TWAP"), color=t["muted"], ls=(0, (4, 3)), label="TWAP")
    ax.plot(steps, mean_schedule("AlmgrenChriss"), color=t["ink"], label="Almgren-Chriss")
    series = [
        ("PPO, 2M (E1)", "PPO@e1", "PPO", (0, (5, 2))),
        ("PPO, 5M (E1b)", "PPO@e1b_5m", "PPO", "-"),
        ("DoubleDQN, 2M (E1)", "DoubleDQN@e1", "DoubleDQN", "-"),
        ("VecPPO tuned", "VecPPO@e1t_C", "VecPPO", "-"),
    ]
    for label, agent, colour, ls in series:
        ax.plot(steps, mean_schedule(agent), color=t[colour], ls=ls, label=label)
    ax.set_xticks([1, 5, 10, 15, 20])
    ax.set_xlim(0.5, 20.5)
    ax.set_ylim(0, None)
    ax.grid(axis="x", visible=False)
    ax.set_xlabel("step (20 decision steps of 20 minutes)")
    ax.set_ylabel("share of the order traded, %")
    ax.legend(loc="upper right", fontsize=9, ncols=2)
    ax.set_title("R1: mean schedule across seeds on real price paths, test period")
    return save(fig, "real_schedule", mode)


IS_TAILS = RESULTS / "real" / "is_tails.csv"


def compute_is_tails() -> Path:
    """Upper tail of implementation shortfall for TWAP and Almgren-Chriss: the E1 test block
    (5,000 antithetic episodes) against R1's real paths, from R1's per-episode table (written
    by ``rlx replay``, or by ``scripts/reproduce_real.py r1``: it is not committed)."""
    from rl_execution.backtest import compare_strategies
    from rl_execution.baselines import TWAP, AlmgrenChriss
    from rl_execution.config import ExecutionConfig
    from rl_execution.envs import ExecutionEnv
    from rl_execution.experiments import get_regime

    candidates = [RESULTS / "real" / d / "r1" / "episodes.parquet" for d in (".", "_reproduce")]
    found = [p for p in candidates if p.exists()]
    if not found:
        raise FileNotFoundError(
            "R1's per-episode table is not here; `python scripts/reproduce_real.py r1` writes it"
        )
    real = pd.read_parquet(found[0], columns=["strategy", "implementation_shortfall_bps"])
    market, execution = get_regime("abm_ac_optimal"), ExecutionConfig()
    sim = compare_strategies(
        lambda: ExecutionEnv(market, execution),
        {"TWAP": TWAP(), "AlmgrenChriss": AlmgrenChriss()},
        n_episodes=5000,
        base_seed=2_000_000,
        antithetic=True,
        progress=False,
    )
    rows = []
    for strategy in ("TWAP", "AlmgrenChriss"):
        samples = {
            "simulator": [m["implementation_shortfall_bps"] for m in sim[strategy].episode_metrics],
            "real": real.loc[real["strategy"] == strategy, "implementation_shortfall_bps"],
        }
        for source, values in samples.items():
            x = np.sort(np.asarray(values, dtype=float))[::-1]
            # the k-th largest value is exceeded with probability ~k / n; log-spaced k
            ks = np.unique(np.round(np.logspace(0, np.log10(x.size), 150)).astype(int))
            for k in ks:
                rows.append(
                    {
                        "source": source,
                        "strategy": strategy,
                        "n_episodes": x.size,
                        "exceedance": k / x.size,
                        "IS_bps": x[k - 1],
                    }
                )
    pd.DataFrame(rows).to_csv(IS_TAILS, index=False)
    return IS_TAILS


def fig_real_is_tails(t: Dict[str, str], mode: str) -> Path:
    """How often implementation shortfall exceeds a level: simulator vs real paths."""
    tails = pd.read_csv(IS_TAILS)
    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.2), sharey=True)
    for ax, strategy, title in zip(
        axes, ("TWAP", "AlmgrenChriss"), ("TWAP", "Almgren-Chriss (the optimum)")
    ):
        for source, colour, ls, label in (
            ("simulator", t["muted"], (0, (4, 3)), "simulator (E1 test block)"),
            ("real", t["ink"], "-", "real paths (test period)"),
        ):
            d = tails[(tails["strategy"] == strategy) & (tails["source"] == source)]
            ax.step(d["IS_bps"], d["exceedance"], where="post", color=colour, ls=ls, label=label)
        ax.set_yscale("log")
        ax.set_xlim(0, None)
        ax.set_ylim(1e-5, 0.6)
        ax.set_xlabel("implementation shortfall, bps")
        ax.set_title(f"{title}: upper tail")
        ax.legend(loc="upper right", fontsize=9)
    axes[0].set_ylabel("share of episodes costing more")
    fig.tight_layout(w_pad=3.0)
    return save(fig, "real_is_tails", mode)


def fig_real_signal(t: Dict[str, str], mode: str) -> Path:
    """The E2 sweep on the simulator, the IC measured in the real flow, and what the E2
    policies did on real paths."""
    sb3, tuned = read("e2", "sweep.csv"), read("e2_tuned", "sweep.csv")
    real = read("real/r3b", "comparison.csv").set_index("strategy")
    ic = read("real/diagnostics_test", "signal_ic.csv").iloc[0]
    fig, ax = plt.subplots(figsize=(8.6, 4.6))
    ax.axvspan(ic["ic_ci_low"], ic["ic_ci_high"], color=t["band"], lw=0, zorder=0)
    ax.axvline(ic["ic"], color=t["muted"], lw=1.0, ls=(0, (1.5, 2)), zorder=1)
    ax.axhline(0.0, color=t["ink"], lw=1.1, zorder=1)
    for label, frame, agent in (("PPO (SB3)", sb3, "PPO"), ("VecPPO tuned", tuned, "VecPPO")):
        d = frame[(frame["benchmark"] == "AlmgrenChriss") & (frame["strategy"] == agent)]
        d = d.sort_values("ic")
        ax.plot(
            d["ic"],
            d["improvement"],
            color=t[agent],
            marker="o",
            ms=5,
            mfc=t["surface"],
            lw=1.4,
            label=f"{label}, simulator",
        )
    dqn = sb3[(sb3["benchmark"] == "AlmgrenChriss") & (sb3["strategy"] == "DoubleDQN")]
    ax.scatter(
        dqn["ic"],
        dqn["improvement"],
        s=30,
        color=t["surface"],
        edgecolors=t["DoubleDQN"],
        label="DoubleDQN, simulator (IC 0.05 only)",
    )
    points = [
        ("PPO@e2_ic050", 0.05, "PPO", -0.0035),
        ("PPO@e2_ic100", 0.10, "PPO", -0.0035),
        ("VecPPO@e2t_ic050", 0.05, "VecPPO", 0.0035),
        ("VecPPO@e2t_ic100", 0.10, "VecPPO", 0.0035),
        ("DoubleDQN@e2_ic050", 0.05, "DoubleDQN", 0.0),
    ]
    for k, (name, x, agent, dx) in enumerate(points):
        r = real.loc[name]
        y, lo, hi = -r["vs_AlmgrenChriss"], -r["day_ci_high"], -r["day_ci_low"]
        ax.errorbar(
            [x + dx],
            [y],
            yerr=[[y - lo], [hi - y]],
            fmt="o",
            ms=6,
            color=t[agent],
            elinewidth=1.4,
            capsize=0,
            zorder=4,
            label=("filled: the same policies on real order flow" if k == 0 else None),
        )
    ax.annotate(
        f"IC measured in the real flow:\n{ic['ic']:+.3f} [{ic['ic_ci_low']:+.3f}, "
        f"{ic['ic_ci_high']:+.3f}]",
        (ic["ic_ci_high"], 6.0),
        xytext=(6, 0),
        textcoords="offset points",
        ha="left",
        va="center",
        fontsize=8.5,
        color=t["ink2"],
    )
    ax.set_xticks([0, 0.025, 0.05, 0.10, 0.20], ["0", ".025", ".05", ".10", ".20"])
    ax.set_xlim(-0.03, 0.215)
    ax.grid(axis="x", visible=False)
    ax.set_xlabel(
        "information coefficient of the order-flow signal (E2 policies: the one trained at)"
    )
    ax.set_ylabel("cheaper than Almgren-Chriss, bps")
    ax.legend(loc="upper left", fontsize=8.5)
    ax.set_title("R3: the signal the E2 policies were trained on, and the one in the data")
    return save(fig, "real_signal", mode)


def fig_real_vol_bands(t: Dict[str, str], mode: str) -> Path:
    """Gap to the benchmark by forecast volatility over the training volatility (raw scale)."""
    bands = ["below 0.75", "0.75-1.25 (training)", "above 1.25"]
    panels = [
        (
            read("real/r1_raw", "bands.csv"),
            "AlmgrenChriss",
            [
                ("TWAP", "TWAP", t["muted"], t["surface"]),
                ("DoubleDQN 2M", "DoubleDQN@e1", t["DoubleDQN"], None),
                ("PPO 2M", "PPO@e1", t["PPO"], t["surface"]),
                ("PPO 5M", "PPO@e1b_5m", t["PPO"], None),
                ("VecPPO tuned", "VecPPO@e1t_C", t["VecPPO"], None),
            ],
            "R1-raw: E1 policies, trained at one volatility",
            "behind Almgren-Chriss, bps (log scale)",
        ),
        (
            read("real/r2", "bands.csv"),
            "AlmgrenChrissTV",
            [
                ("TWAP", "TWAP", t["muted"], t["surface"]),
                ("Almgren-Chriss (constant volatility)", "AlmgrenChriss", t["ink2"], None),
                ("PPO, E3 (trained across volatilities)", "PPO", t["PPO"], None),
            ],
            "R2: E3's policy against the volatility-aware optimum",
            "behind AlmgrenChrissTV, bps (log scale)",
        ),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.4), sharey=True)
    for ax, (table, bench, rows, title, ylabel) in zip(axes, panels):
        width = 0.6 / max(len(rows) - 1, 1)
        for k, (label, strategy, colour, face) in enumerate(rows):
            d = table[(table["benchmark"] == bench) & (table["strategy"] == strategy)]
            d = d.set_index("band").loc[bands]
            x = np.arange(3) - 0.3 + k * width
            gap = d["gap"].to_numpy()
            lo = np.maximum(d["ci_low"].to_numpy(), 0.01)
            ax.errorbar(
                x,
                gap,
                yerr=[gap - lo, d["ci_high"].to_numpy() - gap],
                fmt="o",
                ms=5.5,
                color=colour,
                mfc=face or colour,
                elinewidth=1.3,
                capsize=0,
                label=label,
                zorder=3,
            )
        ax.axvspan(0.5, 1.5, color=t["band"], lw=0, zorder=0)
        ax.set_yscale("log")
        ax.set_ylim(0.02, 80)
        ax.set_yticks([0.03, 0.1, 0.3, 1, 3, 10, 30], ["0.03", "0.1", "0.3", "1", "3", "10", "30"])
        ax.set_xticks(range(3), ["below 0.75×", "0.75–1.25×\n(training band)", "above 1.25×"])
        ax.grid(axis="x", visible=False)
        ax.set_xlabel("forecast volatility of the window / training volatility")
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.legend(loc="upper left", fontsize=8.5)
    fig.tight_layout(w_pad=3.0)
    return save(fig, "real_volatility_bands", mode)


def fig_real_impact(t: Dict[str, str], mode: str) -> Path:
    """The tuned VecPPO's gap to AC when its own impact is scaled (AC told the true scale)."""
    points = [(0.5, "r4_x0.5", "VecPPO"), (1.0, "r1", "VecPPO@e1t_C"), (2.0, "r4_x2", "VecPPO")]
    fig, ax = plt.subplots(figsize=(8.2, 3.9))
    xs, ys, los, his = [], [], [], []
    for x, run, name in points:
        r = read(f"real/{run}", "comparison.csv").set_index("strategy").loc[name]
        xs.append(x)
        ys.append(r["vs_AlmgrenChriss"])
        los.append(r["day_ci_low"])
        his.append(r["day_ci_high"])
    y = np.array(ys)
    ax.errorbar(
        xs,
        y,
        yerr=[y - np.array(los), np.array(his) - y],
        color=t["VecPPO"],
        marker="o",
        ms=6,
        lw=1.4,
        elinewidth=1.6,
        capsize=0,
        zorder=3,
    )
    # labels placed clear of the connecting line: right, right-below, left-above
    places = [
        ((10, 0), "left", "center"),
        ((14, -10), "left", "top"),
        ((-10, 6), "right", "bottom"),
    ]
    for x, v, lo, hi, (offset, ha, va) in zip(xs, ys, los, his, places):
        ax.annotate(
            f"{v:+.2f} [{lo:.2f}, {hi:.2f}]",
            (x, v),
            xytext=offset,
            textcoords="offset points",
            ha=ha,
            va=va,
            fontsize=8.5,
            color=t["ink2"],
        )
    ax.axhline(0.0, color=t["ink"], lw=1.1, zorder=1)
    ax.axhline(0.5, color=t["muted"], lw=1.0, ls=(0, (2, 2)), zorder=1)
    ax.text(2.35, 0.47, "P1 margin (0.5 bps)", fontsize=8.5, color=t["muted"], ha="right", va="top")
    ax.set_xscale("log", base=2)
    ax.set_xticks([0.5, 1, 2], ["half (×0.5)", "as trained (×1)", "double (×2)"])
    ax.minorticks_off()
    ax.set_xlim(0.42, 2.4)
    ax.set_ylim(-0.2, 1.35)
    ax.grid(axis="x", visible=False)
    ax.set_xlabel("own temporary and permanent impact, relative to the training values")
    ax.set_ylabel("objective above Almgren-Chriss, bps")
    ax.set_title("R4: tuned VecPPO when its own impact differs from training")
    return save(fig, "real_impact", mode)


FIGS = [fig_e1_gaps, fig_e1_schedule, fig_frontier, fig_e2, fig_e3, fig_throughput]
REAL_FIGS = [
    fig_real_gaps,
    fig_real_schedule,
    fig_real_is_tails,
    fig_real_signal,
    fig_real_vol_bands,
    fig_real_impact,
]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--compute-frontier", action="store_true")
    parser.add_argument(
        "--compute-tails", action="store_true", help="re-derive results/real/is_tails.csv"
    )
    parser.add_argument(
        "--only",
        choices=["results", "real"],
        help="only the figures of RESULTS.md, or only those of REAL_DATA.md",
    )
    args = parser.parse_args()
    if args.only != "real" and (args.compute_frontier or not FRONTIER.exists()):
        print(f"wrote {compute_frontier().relative_to(ROOT)}")
    if args.only != "results" and (args.compute_tails or not IS_TAILS.exists()):
        print(f"wrote {compute_is_tails().relative_to(ROOT)}")
    figs = {"results": FIGS, "real": REAL_FIGS}.get(args.only or "", FIGS + REAL_FIGS)
    for mode, theme in THEMES.items():
        setup(theme)
        for fig in figs:
            print(f"wrote {fig(theme, mode).relative_to(ROOT)}")


if __name__ == "__main__":
    main()
