#!/usr/bin/env python
"""Re-score the committed real-data replay results and check their tables.

    python scripts/reproduce_real.py --list            # what can be checked
    python scripts/reproduce_real.py --quick           # R1: tuned VecPPO + baselines, 4,000 windows
    python scripts/reproduce_real.py --all             # every committed replay, in full
    python scripts/reproduce_real.py --quick --engine numpy   # on the reference engine instead

Each result is repeated with the engine it was made with (``--engine`` overrides it): the
batched engine on ``--device`` (default the CPU, a few minutes per experiment), or the numpy
reference environment one episode at a time (``--jobs`` processes; hours for a full split).

Every committed ``results/real/<run>/`` was written by ``rlx replay``; its ``meta.json``
records the experiments, baselines, split, market options and window count, the hashes of
the raw files and of the binned table, and the fingerprint of the episode store. This
script repeats the run into ``results/real/_reproduce/<run>/`` and compares the tables with
the committed ones at 1e-3 bps (the tolerance of ``scripts/reproduce.py``).

The data is identified by its raw files (``raw_sha256``: their names and checksums), which
are the same bytes on every machine. The binned table is computed from them, and another
platform (CPU, operating system, numpy build) can round a sum or a logarithm differently in
the last bit, so its hash, and the fingerprint of the episode store built from it, can
differ while the data is the same. Where the local table is bit-identical to the committed
run's, the rebuilt store must match it exactly; otherwise the tables decide.

``--quick`` re-scores only the first 4,000 windows of the R1 run (a random sample: windows
are stored in a fixed random order) with the tuned VecPPO and the baselines, and compares
them with the committed ``quick.csv``.

The market data is not in the repository. Fetch and bin it first::

    rlx fetch-data && rlx build-data

Exit status 2 if it is missing or comes from other raw files than the results were scored
on, 1 if a check fails.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from reproduce import compare_tables, comparison_tolerances  # noqa: E402

PACKAGE_ROOT = Path(__file__).resolve().parents[1]
ROOT = PACKAGE_ROOT  # where runs/ and results/ live (tests point it elsewhere)
DATA = ROOT / "data"
REAL = ROOT / "results" / "real"
OUT = REAL / "_reproduce"
QUICK_RUN, QUICK_EXPERIMENT, QUICK_WINDOWS = "r1", "e1t_C", 4_000
#: How to re-score: ``ENGINE`` None repeats each result's recorded engine, "numpy" re-scores
#: a batched result on the reference implementation (an independent check); ``DEVICE`` is
#: where the batched engine runs.
ENGINE: Optional[str] = None
DEVICE = "cpu"


class DataMissing(RuntimeError):
    """The market data is absent or not the data the results were scored on."""


def committed() -> List[str]:
    """Every committed replay result (a ``meta.json`` of kind ``replay``)."""
    out = []
    for meta_path in sorted(REAL.glob("*/meta.json")):
        if meta_path.parent.name == OUT.name:
            continue
        if json.loads(meta_path.read_text(encoding="utf-8")).get("kind") == "replay":
            out.append(meta_path.parent.name)
    return out


def data_problem(meta: dict) -> str:
    """Why the local data cannot reproduce ``meta`` ("" if it can): it is missing, or it was
    binned from other raw files (a result without a raw hash needs the identical table)."""
    manifest = DATA / "processed" / meta["dataset"] / "manifest.json"
    if not manifest.exists():
        return f"no binned data at {manifest.parent}; run `rlx fetch-data && rlx build-data`"
    local = json.loads(manifest.read_text(encoding="utf-8"))
    key = "raw_sha256" if meta.get("raw_sha256") else "bins_sha256"
    found, wanted = str(local.get(key, "")), meta[key]
    if found != wanted:
        what = "raw files" if key == "raw_sha256" else "binned table"
        return (
            f"the data in {manifest.parent} comes from other {what} ({key} {found[:12]}...) "
            f"than the result was scored on ({wanted[:12]}...)"
        )
    return ""


def replay_args(
    meta: dict,
    out: Path,
    jobs: int,
    windows: Optional[int] = None,
    experiments: Optional[Sequence[str]] = None,
) -> List[str]:
    """The ``rlx replay`` arguments that repeat ``meta``'s run."""
    args = ["replay", "--split", meta["split"], "--out", str(out), "--jobs", str(jobs)]
    args += ["--dataset", meta["dataset"], "--data-dir", str(DATA)]
    args += ["--runs-dir", str(ROOT / "runs"), "--label", meta.get("label", "real")]
    args += ["--mode", meta["mode"], "--liquidity", meta["liquidity"], "--sigma", meta["sigma"]]
    args += ["--imbalance", meta["imbalance"], "--path", meta["path"]]
    args += ["--impact-mult", repr(float(meta["impact_mult"]))]
    args += ["--windows", str(windows if windows is not None else meta["windows"])]
    args += ["--fit-windows", str(meta.get("fit_windows", 2000))]
    args += ["--engine", ENGINE or meta.get("engine", "numpy"), "--device", DEVICE]
    if meta.get("seasonal"):
        args.append("--seasonal")
    names = list(meta["experiments"] if experiments is None else experiments)
    if names:
        args += ["--experiment", *names]
    args += ["--baselines", *meta["baselines"]]
    return args


def _rlx(args: List[str], log: Path) -> None:
    """Run one ``rlx`` command in-process, its output to ``log``."""
    import contextlib

    from rl_execution.cli import main

    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open("w", encoding="utf-8") as f, contextlib.redirect_stdout(f):
        main(args)


def rescore(name: str, jobs: int, quick: bool = False) -> Tuple[Path, str]:
    """Repeat ``results/real/<name>`` (its quick prefix if ``quick``) into ``OUT``.

    Returns the folder and a note on the data: "" when the local binned table is the
    committed run's, bit for bit (the rebuilt store must then match too).
    """
    meta = json.loads((REAL / name / "meta.json").read_text(encoding="utf-8"))
    problem = data_problem(meta)
    if problem:
        raise DataMissing(problem)
    out = OUT / (f"{name}_quick" if quick else name)
    if quick:
        args = replay_args(meta, out, jobs, QUICK_WINDOWS, [QUICK_EXPERIMENT])
    else:
        args = replay_args(meta, out, jobs)
    _rlx(args, out / "replay.log")
    new_meta = json.loads((out / "meta.json").read_text(encoding="utf-8"))
    note = ""
    if new_meta["bins_sha256"] != meta["bins_sha256"]:
        note = (
            f"same raw files, binned to {new_meta['bins_sha256'][:12]}... here and "
            f"{meta['bins_sha256'][:12]}... there (rounding differs between platforms), so "
            "the episode store is not compared; the tables decide"
        )
    elif new_meta["store_fingerprint"] != meta["store_fingerprint"]:
        raise RuntimeError(
            f"the rebuilt episode store differs (fingerprint {new_meta['store_fingerprint'][:12]}"
            f"... vs {meta['store_fingerprint'][:12]}...)"
        )
    report = ["replay-report", "--results", str(out), "--quick-windows", str(QUICK_WINDOWS)]
    _rlx(report, out / "report.log")
    return out, note


def check_full(name: str, tol_bps: float) -> Tuple[bool, str]:
    keys = ["regime", "strategy"]
    problems: List[str] = []
    ok, worst, rows = True, 0.0, 0
    for file, key in (("comparison.csv", keys), ("per_seed.csv", keys)):
        old = pd.read_csv(REAL / name / file)
        new = pd.read_csv(OUT / name / file)
        good, w, p = compare_tables(new, old, key, comparison_tolerances(old, tol_bps))
        ok, worst, problems, rows = ok and good, max(worst, w), problems + p, rows + len(old)
    return ok, f"{rows} rows, worst deviation {worst:.2g}" + "".join(
        f"\n      {p}" for p in problems[:10]
    )


def check_quick(name: str, tol_bps: float) -> Tuple[bool, str]:
    """Compare the re-scored prefix with the committed ``quick.csv`` (the baselines and the
    quick experiment's runs; with several experiments the committed names carry
    ``@<experiment>``)."""
    old = pd.read_csv(REAL / name / "quick.csv")
    new = pd.read_csv(OUT / f"{name}_quick" / "quick.csv")
    meta = json.loads((REAL / name / "meta.json").read_text(encoding="utf-8"))
    if len(meta["experiments"]) > 1:
        trained = new["seed"].notna()
        new.loc[trained, "strategy"] = new.loc[trained, "strategy"].str.replace(
            "/s", f"@{QUICK_EXPERIMENT}/s", n=1, regex=False
        )
    old = old[old["strategy"].isin(set(new["strategy"]))]
    cols = {c: tol_bps for c in ("J_bps", "IS_bps") + tuple(c for c in old if c.startswith("vs_"))}
    ok, worst, problems = compare_tables(new, old, ["strategy"], cols)
    return ok, f"{len(old)} rows, worst deviation {worst:.2g}" + "".join(
        f"\n      {p}" for p in problems[:10]
    )


def reproduce_one(name: str, jobs: int, tol_bps: float, quick: bool) -> Tuple[str, bool, str]:
    import time

    t0 = time.time()
    try:
        _, data_note = rescore(name, jobs, quick=quick)
    except DataMissing:
        raise
    except RuntimeError as err:
        return name, False, str(err)
    ok, note = check_quick(name, tol_bps) if quick else check_full(name, tol_bps)
    note = f"{note}, {time.time() - t0:.0f}s"
    return name, ok, note + (f"\n      {data_note}" if data_note else "")


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("names", nargs="*", help="committed results/real/<name> folders")
    parser.add_argument("--all", action="store_true", help="every committed replay, in full")
    parser.add_argument("--quick", action="store_true", help="R1's first 4,000 windows")
    parser.add_argument("--list", action="store_true")
    parser.add_argument("--jobs", type=int, default=1, help="worker processes per replay")
    parser.add_argument("--tol-bps", type=float, default=1e-3)
    parser.add_argument(
        "--engine",
        default=None,
        choices=["numpy", "batched"],
        help="default: each result's own engine; numpy cross-checks a batched result",
    )
    parser.add_argument("--device", default="cpu", choices=["cpu", "cuda", "auto"])
    args = parser.parse_args(argv)
    global ENGINE, DEVICE
    ENGINE, DEVICE = args.engine, args.device

    available = committed()
    if args.list or not (args.names or args.all or args.quick):
        for name in available:
            meta = json.loads((REAL / name / "meta.json").read_text(encoding="utf-8"))
            print(
                f"{name:18s} {meta['split']:10s} {meta['mode']:10s} {meta['windows']:7,} "
                f"windows; {', '.join(meta['experiments']) or 'baselines only'}"
            )
        return 0
    if args.quick:
        if QUICK_RUN not in available:
            parser.error(f"no committed {QUICK_RUN} result to check")
        names, quick = [QUICK_RUN], True
    else:
        names, quick = (available if args.all else list(args.names)), False
        unknown = [n for n in names if n not in available]
        if unknown:
            parser.error(f"not a committed replay result: {', '.join(unknown)}")
    print(f"Re-scoring {len(names)} replay result(s) into {OUT} ...")
    outcomes = []
    try:
        for name in names:
            outcomes.append(reproduce_one(name, args.jobs, args.tol_bps, quick))
    except DataMissing as err:
        print(f"Cannot reproduce: {err}")
        return 2
    failed = 0
    for name, ok, note in outcomes:
        failed += not ok
        print(f"  {'PASS' if ok else 'FAIL'}  {name:18s} {note}")
    print(f"{len(outcomes) - failed} passed, {failed} failed (tolerance {args.tol_bps:g} bps)")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
