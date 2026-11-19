"""``rlx replay`` / ``replay-report`` end to end on synthetic data with tiny untrained runs."""

import json
import shutil

import pandas as pd
import pytest
from replay_synthetic import synthetic_bins, write_dataset

from rl_execution.cli import main
from rl_execution.replay import runner


@pytest.fixture(scope="module")
def setup(tmp_path_factory):
    root = tmp_path_factory.mktemp("replay")
    # 2023-11-20 .. 2024-01-10: validation windows from late November, test from January
    write_dataset(root / "data", synthetic_bins(start="2023-11-20", days=52))
    runs = root / "runs"
    main(
        ["train", "--agent", "doubledqn", "--timesteps", "200", "--seeds", "0-1"]
        + ["--regime", "abm_ac_optimal", "--experiment", "t", "--runs-dir", str(runs)]
        + ["--eval-every", "100", "--val-episodes", "4"]
    )
    shutil.copytree(runs / "t" / "DoubleDQN" / "seed_1", runs / "u" / "DoubleDQN" / "seed_1")
    return root


def _replay(setup, out, *extra):
    main(
        ["replay", "--runs-dir", str(setup / "runs"), "--data-dir", str(setup / "data")]
        + ["--windows", "12", "--fit-windows", "6", "--out", str(setup / out)]
        + list(extra)
    )
    return setup / out


def test_replay_in_parallel_blocks_writes_the_same_files(setup, monkeypatch):
    monkeypatch.setattr(runner, "BLOCK_WINDOWS", 5)  # three blocks: 5, 5 and 2 windows
    serial = _replay(setup, "serial", "--experiment", "t")
    parallel = _replay(setup, "parallel", "--experiment", "t", "--jobs", "2")
    pd.testing.assert_frame_equal(
        pd.read_parquet(serial / "episodes.parquet"), pd.read_parquet(parallel / "episodes.parquet")
    )
    for name in ("schedules.csv", "summary.csv"):
        pd.testing.assert_frame_equal(pd.read_csv(serial / name), pd.read_csv(parallel / name))
    a = json.loads((serial / "meta.json").read_text())
    b = json.loads((parallel / "meta.json").read_text())
    assert a["params"] == b["params"] and a["store_fingerprint"] == b["store_fingerprint"]


def test_replay_scores_runs_and_baselines_and_reports(setup):
    out = _replay(setup, "val", "--experiment", "t")
    episodes = pd.read_parquet(out / "episodes.parquet")
    names = set(episodes["strategy"])
    assert {"TWAP", "AlmgrenChriss", "DumpAtStart", "WaitThenDump", "SignalRule"} <= names
    assert {"DoubleDQN/s0", "DoubleDQN/s1"} <= names and "AlmgrenChrissTV" not in names
    assert len(episodes) == len(names) * 24  # 12 windows, both directions
    assert {"timing_exo_bps", "perm_cost_bps", "fee_bps", "date", "mirror"} <= set(episodes)
    meta = json.loads((out / "meta.json").read_text())
    assert meta["kind"] == "replay" and meta["split"] == "validation" and meta["windows"] == 12
    assert meta["params"]["SignalRule"]["beta"] in [0.0, 0.5, 1.0, 2.0, 3.0, 5.0]
    assert len(meta["runs"]) == 2 and meta["bins_sha256"] == meta["store"]["bins_sha256"]
    schedules = pd.read_csv(out / "schedules.csv")
    assert schedules.groupby("strategy")["fraction"].sum().to_numpy() == pytest.approx(1.0)

    main(["replay-report", "--results", str(out)])
    report = (out / "REPORT.md").read_text(encoding="utf-8")
    assert "DoubleDQN" in report and "day_ci_low" in report and "## Realised risk" in report
    assert "Where the cost comes from" in report and "beta =" in report
    table = pd.read_csv(out / "comparison.csv").set_index("strategy")
    assert table.loc["DoubleDQN", "n_seeds"] == "2"
    assert table.loc["AlmgrenChriss", "L1_vs_AC"] == 0.0
    low, high = table.loc["DoubleDQN", ["day_ci_low", "day_ci_high"]]
    assert low <= table.loc["DoubleDQN", "vs_AlmgrenChriss"] <= high
    assert len(pd.read_csv(out / "per_seed.csv")) == 2
    assert (out / "risk.json").exists() and not (out / "per_seed_quick.csv").exists()


def test_several_experiments_get_distinct_names_and_the_store_is_reused(setup):
    out = _replay(setup, "two", "--experiment", "t", "u", "--baselines", "AlmgrenChriss")
    episodes = pd.read_parquet(out / "episodes.parquet")
    assert set(episodes["strategy"]) == {
        "AlmgrenChriss",
        "DoubleDQN@t/s0",
        "DoubleDQN@t/s1",
        "DoubleDQN@u/s1",
    }
    assert set(episodes["agent"]) == {"AlmgrenChriss", "DoubleDQN@t", "DoubleDQN@u"}
    stores = list((setup / "data" / "stores").glob("*.npz"))
    assert len(stores) == 1  # every run so far asked for the same store
    meta = json.loads((out / "meta.json").read_text())
    assert {r["experiment"] for r in meta["runs"]} == {"t", "u"}


def test_test_split_raw_seasonal_writes_bands_and_the_quick_table(setup):
    out = _replay(
        setup, "raw", "--split", "test", "--mode", "raw", "--seasonal", "--liquidity", "default"
    )
    episodes = pd.read_parquet(out / "episodes.parquet")
    assert "AlmgrenChrissTV" in set(episodes["strategy"])
    main(["replay-report", "--results", str(out), "--quick-windows", "6"])
    assert (out / "bands.csv").exists() and (out / "per_seed_quick.csv").exists()
    assert "By volatility band" in (out / "REPORT.md").read_text(encoding="utf-8")
