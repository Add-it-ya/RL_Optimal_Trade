"""Diagnostics of replay windows: null facts on Gaussian moves, the IC of a planted signal."""

import numpy as np
import pandas as pd
import pytest
from replay_synthetic import synthetic_bins, write_dataset

from rl_execution.cli import main
from rl_execution.replay import EpisodeStore
from rl_execution.replay import diagnostics as dg


def test_gaussian_moves_have_null_stylised_facts():
    moves = np.random.default_rng(0).normal(size=(20_000, 19))
    facts = dg.stylised_facts(moves)
    assert facts["excess_kurtosis"] == pytest.approx(0.0, abs=0.05)
    assert facts["lag1_autocorr"] == pytest.approx(0.0, abs=0.01)
    assert facts["lag1_autocorr_abs"] == pytest.approx(0.0, abs=0.01)
    assert facts["variance_ratio"] == pytest.approx(1.0, abs=0.03)
    assert facts["realised_over_forecast_var"] == pytest.approx(1.0, abs=0.01)
    fat = moves * np.where(np.random.default_rng(1).random(moves.shape) < 0.05, 4.0, 1.0)
    assert dg.stylised_facts(fat)["excess_kurtosis"] > 3.0


def test_simulator_windows_are_the_reference():
    sim = EpisodeStore.from_simulator("abm_ac_optimal", 7_000_000 + np.arange(1500))
    facts = dg.stylised_facts(dg.step_moves(sim, "test"))
    assert facts["realised_over_forecast_var"] == pytest.approx(1.0, abs=0.03)
    assert abs(facts["lag1_autocorr"]) < 0.03 and abs(facts["excess_kurtosis"]) < 0.15


def test_signal_ic_finds_the_simulators_planted_signal_and_its_persistence():
    seeds = 7_000_000 + np.arange(2500)
    none = dg.signal_ic(EpisodeStore.from_simulator("abm_ac_optimal", seeds), "test", n_boot=300)
    strong = dg.signal_ic(EpisodeStore.from_simulator("signal_ic100", seeds), "test", n_boot=300)
    row0, row1 = none.iloc[0], strong.iloc[0]
    assert row0["group"] == "all" and row0["ic_ci_low"] < 0 < row0["ic_ci_high"]
    assert row1["ic_ci_low"] > 0.07  # latent factor, no depth noise: a little above 0.10
    assert row1["persistence"] == pytest.approx(0.85, abs=0.04)
    assert abs(row1["prev_move_ic"]) < 0.05


def test_order_size_and_intraday_profile_on_built_windows():
    bins = synthetic_bins(days=70)
    store = EpisodeStore.build(bins)
    size = dg.order_size(store, "validation").set_index("symbol")
    value = store.frame("validation").groupby("symbol")["window_value"].median()
    assert size.loc["AAA", "order_usd_at_10pct"] == pytest.approx(0.1 * value["AAA"])
    profile = dg.intraday_profile(bins)
    assert len(profile) == 72 and profile["utc"].iloc[24] == "08:00"
    assert profile["relative_variance"].mean() == pytest.approx(1.0, abs=0.05)


def test_data_report_writes_its_tables(tmp_path):
    write_dataset(tmp_path / "data", synthetic_bins(days=70))
    out = tmp_path / "diag"
    main(["data-report", "--data-dir", str(tmp_path / "data"), "--out", str(out)])
    text = (out / "DIAGNOSTICS.md").read_text(encoding="utf-8")
    for section in ("Real windows vs the simulator", "order-flow signal", "time of day"):
        assert section in text
    for name in ("stylised_facts", "signal_ic", "intraday_profile", "order_size", "forecasts"):
        assert len(pd.read_csv(out / f"{name}.csv")) > 0
