"""scripts/reproduce_real.py: re-scoring a committed replay and checking its tables."""

import importlib.util
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from replay_synthetic import synthetic_bins, write_dataset

from rl_execution.cli import main

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "reproduce_real.py"


@pytest.fixture(scope="module")
def committed(tmp_path_factory):
    """A tiny "committed" R1: synthetic data, an untrained run in two experiments."""
    root = tmp_path_factory.mktemp("real")
    write_dataset(root / "data", synthetic_bins(start="2023-11-20", days=52))
    runs = root / "runs"
    main(
        ["train", "--agent", "doubledqn", "--timesteps", "200", "--seeds", "0"]
        + ["--regime", "abm_ac_optimal", "--experiment", "e1t_C", "--runs-dir", str(runs)]
        + ["--eval-every", "100", "--val-episodes", "4"]
    )
    shutil.copytree(runs / "e1t_C", runs / "e1")
    out = root / "results" / "real" / "r1"
    main(
        ["replay", "--experiment", "e1", "e1t_C", "--split", "test", "--fit-windows", "6"]
        + ["--runs-dir", str(runs), "--data-dir", str(root / "data"), "--out", str(out)]
    )
    main(["replay-report", "--results", str(out)])
    return root


@pytest.fixture()
def reproduce(committed, monkeypatch):
    spec = importlib.util.spec_from_file_location("reproduce_real", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    sys.path.insert(0, str(SCRIPT.parent))
    spec.loader.exec_module(module)
    monkeypatch.setattr(module, "ROOT", committed)
    monkeypatch.setattr(module, "DATA", committed / "data")
    monkeypatch.setattr(module, "REAL", committed / "results" / "real")
    monkeypatch.setattr(module, "OUT", committed / "results" / "real" / "_reproduce")
    return module


def test_quick_and_full_reproduction_pass_bit_for_bit(reproduce):
    assert reproduce.committed() == ["r1"]
    name, ok, note = reproduce.reproduce_one("r1", jobs=1, tol_bps=1e-3, quick=True)
    assert ok and "worst deviation 0," in note, note
    quick = pd.read_csv(reproduce.OUT / "r1_quick" / "quick.csv")
    assert "DoubleDQN/s0" in set(quick["strategy"])  # one experiment: no @ in the name
    name, ok, note = reproduce.reproduce_one("r1", jobs=1, tol_bps=1e-3, quick=False)
    assert ok and "worst deviation 0," in note, note


def test_a_changed_committed_number_is_caught(reproduce):
    reproduce.reproduce_one("r1", jobs=1, tol_bps=1e-3, quick=False)
    path = reproduce.REAL / "r1" / "comparison.csv"
    original = path.read_bytes()
    table = pd.read_csv(path)
    table.loc[table["strategy"] == "DoubleDQN@e1t_C", "J_bps"] += 0.01
    table.to_csv(path, index=False)
    try:
        ok, note = reproduce.check_full("r1", tol_bps=1e-3)
        assert not ok and "J_bps" in note
    finally:
        path.write_bytes(original)


def test_missing_or_different_data_exits_with_status_2(reproduce, tmp_path, monkeypatch):
    monkeypatch.setattr(reproduce, "DATA", tmp_path / "nothing")
    assert reproduce.main(["--quick"]) == 2
    other = tmp_path / "other"
    write_dataset(other, synthetic_bins(start="2023-11-20", days=52, sigma_minute=0.001))
    monkeypatch.setattr(reproduce, "DATA", other)
    assert reproduce.main(["--quick"]) == 2


def test_the_same_raw_files_binned_elsewhere_still_reproduce(reproduce, tmp_path, monkeypatch):
    """Another machine can round the table's sums and logarithms differently in the last bit:
    the raw files say which data it is, and the tables are compared at the tolerance."""
    here = reproduce.DATA / "processed" / "binance_um"
    raw = json.loads((here / "manifest.json").read_text(encoding="utf-8"))["raw_sha256"]
    bins = pd.read_parquet(here / "bins_20m.parquet")
    bins["ret"] = np.nextafter(bins["ret"].to_numpy(), np.inf)  # one unit in the last place
    write_dataset(tmp_path / "elsewhere", bins, raw_sha256=raw)
    monkeypatch.setattr(reproduce, "DATA", tmp_path / "elsewhere")
    name, ok, note = reproduce.reproduce_one("r1", jobs=1, tol_bps=1e-3, quick=False)
    assert ok, note
    assert "same raw files" in note
    meta = json.loads((reproduce.OUT / "r1" / "meta.json").read_text(encoding="utf-8"))
    committed = json.loads((reproduce.REAL / "r1" / "meta.json").read_text(encoding="utf-8"))
    assert meta["bins_sha256"] != committed["bins_sha256"]


def test_a_result_reproduces_on_the_other_engine(reproduce, monkeypatch):
    """The committed run used the numpy engine; the batched engine repeats it within 1e-3."""
    monkeypatch.setattr(reproduce, "ENGINE", "batched")
    name, ok, note = reproduce.reproduce_one("r1", jobs=1, tol_bps=1e-3, quick=False)
    assert ok, note
    meta = (reproduce.OUT / "r1" / "meta.json").read_text(encoding="utf-8")
    assert '"engine": "batched"' in meta
