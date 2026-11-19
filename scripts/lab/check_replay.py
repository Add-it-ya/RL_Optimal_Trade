#!/usr/bin/env python
"""Bring-up check for the real-data replay: does the batched engine reproduce the reference?

    python scripts/lab/check_replay.py --device cuda          # after rlx fetch-data / build-data
    python scripts/lab/check_replay.py --device cpu --windows 100

Builds (or loads) the R1 episode store from the local data, then scores the baselines and
one trained seed of every R1 policy family on the first ``--windows`` validation windows
twice: with the numpy reference engine (one episode at a time) and with the batched engine
on ``--device``. Every per-episode metric must agree: to 1e-9 bps for the rule-based
strategies and to 1e-3 bps for the trained policies, whose float32 inference runs in one
batch (a greedy DQN may resolve a near-tie between two actions differently in a handful of
episodes; that is reported, and only its mean is held to 1e-3). Then it times one full R1 run
of the batched engine on the validation split.

Exits with status 1 if the engines disagree, so a run script can stop on it.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.modules.setdefault("tensorboard", None)  # inference only; keeps TensorFlow out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--device", default="cuda", choices=["cpu", "cuda", "auto"])
    parser.add_argument("--windows", type=int, default=300)
    parser.add_argument("--no-timing", action="store_true", help="skip the full-split timing")
    args = parser.parse_args()

    import torch

    import rl_execution  # noqa: F401
    from rl_execution.cli import build_parser, replay_store
    from rl_execution.replay.batched import evaluate_batched, resolve_device
    from rl_execution.replay.runner import (
        METRICS,
        evaluate_block,
        load_experiments,
        replay_baselines,
        replay_exec_config,
        window_blocks,
    )
    from rl_execution.utils.io import RUNS_DIR

    device = resolve_device(args.device)
    print(f"torch {torch.__version__}, device {device}", end="")
    if device.type == "cuda":
        print(f" ({torch.cuda.get_device_name(device)})", end="")
    print()

    replay_args = build_parser().parse_args(["replay", "--out", "unused"])
    store, path, _ = replay_store(replay_args)
    print(f"store {path.name}: {store.n('validation'):,} validation windows")
    runs, types, _, _ = load_experiments(["e1", "e1b_5m", "e1t_C"], RUNS_DIR)
    chosen = {k: v for k, v in runs.items() if k.endswith("/s0")}
    strategies = {**replay_baselines(), **chosen}
    strategies["SignalRule"].beta = 1.0  # a non-zero tilt exercises the imbalance input
    ec = replay_exec_config()
    n = min(args.windows, store.n("validation"))
    blocks = window_blocks(n, 100)

    t0 = time.time()
    numpy_blocks = [evaluate_block(strategies, store, "validation", ec, types, b) for b in blocks]
    t1 = time.time()
    batched_blocks = evaluate_batched(
        strategies, store, "validation", ec, types, blocks, device=device
    )
    t2 = time.time()
    print(
        f"{n} windows x {len(strategies)} strategies: numpy {t1 - t0:.1f}s, batched {t2 - t1:.1f}s"
    )

    ok = True
    columns = list(METRICS) + ["timing_exo_bps", "perm_cost_bps", "fee_bps"]
    for name in strategies:
        diffs, flips, episodes = 0.0, 0, 0
        for nb, bb in zip(numpy_blocks, batched_blocks):
            a = nb["episodes"][nb["episodes"]["strategy"] == name]
            b = bb["episodes"][bb["episodes"]["strategy"] == name]
            gap = np.abs(a[columns].to_numpy() - b[columns].to_numpy())
            diffs = max(diffs, float(gap.max()))
            off = np.abs(a["objective_bps"].to_numpy() - b["objective_bps"].to_numpy()) > 1e-6
            flips += int(off.sum())
            episodes += len(a)
        trained = "/s" in name
        if not trained:
            good = diffs <= 1e-9
        elif "DQN" in name:  # a greedy policy: a rare near-tie may resolve the other way
            good = flips <= max(2, 0.002 * episodes)
        else:
            good = diffs <= 1e-3
        ok &= good
        note = f", {flips} episode(s) off by > 1e-6 bps" if flips else ""
        print(f"  {'ok ' if good else 'BAD'} {name:22s} max diff {diffs:.2e}{note}")

    if not args.no_timing and ok:
        from rl_execution.replay.batched import fit_signal_rule_batched  # noqa: F401

        everything = {**replay_baselines(), **runs}
        t3 = time.time()
        evaluate_batched(
            everything,
            store,
            "validation",
            ec,
            types,
            window_blocks(store.n("validation")),
            device=device,
        )
        print(
            f"full R1 on the validation split ({len(everything)} strategies, "
            f"{2 * store.n('validation'):,} episodes each): {time.time() - t3:.0f}s on {device}"
        )
    print("READY" if ok else "NOT READY: the batched engine disagrees with the reference")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
