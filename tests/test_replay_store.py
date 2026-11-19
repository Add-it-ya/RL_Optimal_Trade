"""Episode stores built from bins: unit mapping, filters, persistence, F2 and F5."""

import numpy as np
import pandas as pd
import pytest
from replay_synthetic import synthetic_bins, synthetic_minutes

from rl_execution.backtest import evaluate
from rl_execution.baselines import TWAP, AlmgrenChriss
from rl_execution.replay import EpisodeStore, ReplayExecutionEnv
from rl_execution.replay.bins import Splits, WindowSpec, to_bins
from rl_execution.replay.impact import almgren2005_participation, replay_base_config

VALIDATION_BASE = 1_000_000


@pytest.fixture(scope="module")
def bins():
    return synthetic_bins(days=75)  # Nov-Dec warm-up, then validation from 2022-01-01


@pytest.fixture(scope="module")
def store(bins):
    return EpisodeStore.build(bins)


def test_windows_counts_and_order(store, bins):
    frame = store.frame("validation")
    days = 75 - 61  # 2022-01-01 .. 2022-01-14
    assert len(frame) == 2 * 3 * days
    assert store.n("test") == 0 and store.splits == ["validation"]
    assert set(frame["t0"].dt.strftime("%H:%M")) == {"00:00", "08:00", "16:00"}
    assert frame["date"].min() == "2022-01-01"
    # a fixed random order: not sorted by symbol or time
    assert not frame["t0"].is_monotonic_increasing
    counts = store.build_args["counts"]["validation"]
    assert counts["kept"] == len(frame) and counts["dropped_data"] == 0


def test_unit_mapping_of_a_normalised_window(store, bins):
    frame = store.frame("validation")
    w = 7
    row = frame.iloc[w]
    cfg, paths = store.episode("validation", w)
    sym = bins[bins["symbol"] == row["symbol"]].reset_index(drop=True)
    j0 = int(np.flatnonzero(sym["ts"] == row["t0"])[0])
    close = sym["price"].to_numpy()[j0 : j0 + 22]
    c = 0.004 / row["sigma_hat"]
    np.testing.assert_allclose(paths.mid, 100 * (1 + c * (close / close[0] - 1)), rtol=1e-13)
    assert paths.mid[0] == 100.0
    assert np.all(paths.sigma == 0.004) and cfg.volatility == 0.004
    assert cfg.temporary_impact == 1.5e-4 and cfg.permanent_impact == 2e-5
    assert cfg.base_depth == 1500.0 and cfg.spread_vol == 0.0 and cfg.depth_vol == 0.0
    assert np.all(paths.spread == cfg.base_spread)
    assert np.all(np.abs(paths.imbalance) <= 1.0)
    # the flow imbalance at point k is the standardised flow of the bin that just ended
    v, b = sym["volume"].to_numpy(), sym["taker_buy_volume"].to_numpy()
    q = (2 * b[j0 + 4] - v[j0 + 4]) / v[j0 + 4]  # bin ending at t_5
    z = (q - row["flow_mean"]) / row["flow_sd"]
    assert paths.imbalance[5] == pytest.approx(np.clip(z, -1, 1), rel=1e-12)


def test_raw_and_seasonal_modes(bins):
    raw = EpisodeStore.build(bins, mode="raw", liquidity="default")
    frame = raw.frame("validation")
    cfg, paths = raw.episode("validation", 3)
    row = frame.iloc[3]
    assert cfg.volatility == row["sigma_hat"] and np.all(paths.sigma == row["sigma_hat"])
    scale = row["sigma_hat"] / 0.004
    assert cfg.temporary_impact == pytest.approx(1.5e-4 * scale)
    assert cfg.base_depth == 500.0 and cfg.base_spread == 0.02  # the default book
    assert paths.mid[0] == 100.0
    seasonal = EpisodeStore.build(bins, mode="raw", seasonal=True, impact_mult=2.0)
    s_cfg, s_paths = seasonal.episode("validation", 3)
    s_row = seasonal.frame("validation").iloc[3]
    holding = s_paths.sigma[:19]
    assert s_row["sigma_ref"] == pytest.approx(np.sqrt(np.mean(holding**2)))
    assert s_cfg.volatility == s_row["sigma_ref"]
    assert s_cfg.permanent_impact == pytest.approx(2.0 * 2e-5 * s_row["sigma_ref"] / 0.004)
    # the same windows in the same order whatever the options
    assert list(seasonal.frame("validation")["t0"]) == list(frame["t0"])


def test_imbalance_and_path_variants(store, bins):
    zero = EpisodeStore.build(bins, imbalance="zero")
    assert np.all(zero.arrays("validation")["imbalance"] == 0)
    shuffled = EpisodeStore.build(bins, imbalance="shuffled")
    real_imb = store.arrays("validation")["imbalance"]
    shuf_imb = shuffled.arrays("validation")["imbalance"]
    assert not np.any(np.all(real_imb == shuf_imb, axis=1))  # nobody keeps its own flow
    assert sorted(map(tuple, real_imb)) == sorted(map(tuple, shuf_imb))  # same rows, moved
    np.testing.assert_array_equal(
        shuffled.arrays("validation")["mid"], store.arrays("validation")["mid"]
    )
    placebo = EpisodeStore.build(bins, path="shuffled")
    a, b = store.arrays("validation")["mid"], placebo.arrays("validation")["mid"]
    assert np.array_equal(a[:, 0], b[:, 0])
    np.testing.assert_allclose(np.sort(np.diff(a[:, :20])), np.sort(np.diff(b[:, :20])), atol=1e-9)
    np.testing.assert_allclose(a[:, 19], b[:, 19], atol=1e-9)  # same moves, same end point
    assert not np.allclose(a[:, 10], b[:, 10])
    # whole bins are shuffled: each move keeps its own bin's flow (seen one point later)
    ia, ib = store.arrays("validation")["imbalance"], placebo.arrays("validation")["imbalance"]
    for w in range(a.shape[0]):
        pairs_a = sorted(zip(np.round(np.diff(a[w, :20]), 9), ia[w, 1:20]))
        pairs_b = sorted(zip(np.round(np.diff(b[w, :20]), 9), ib[w, 1:20]))
        assert pairs_a == pairs_b
    np.testing.assert_array_equal(ia[:, [0, 20, 21]], ib[:, [0, 20, 21]])


def test_filters_drop_bad_windows_and_count_them(bins):
    damaged = bins.copy()
    sym_a = damaged.index[damaged["symbol"] == "AAA"]
    ts = damaged.loc[sym_a, "ts"]
    hit = sym_a[(ts == pd.Timestamp("2022-01-03 08:20", tz="UTC")).to_numpy()]
    damaged.loc[hit, "price"] = np.nan  # a decision price of the 08:00 window
    hit2 = sym_a[(ts == pd.Timestamp("2022-01-05 10:00", tz="UTC")).to_numpy()]
    damaged.loc[hit2, "n_missing"] = 5
    store = EpisodeStore.build(damaged)
    counts = store.build_args["counts"]["validation"]
    assert counts["missing_price"] == 1 and counts["missing_minutes"] == 1
    assert counts["kept"] == 2 * 3 * 14 - 2
    kept = store.frame("validation")
    assert not (
        (kept["symbol"] == "AAA") & (kept["t0"] == pd.Timestamp("2022-01-03 08:00", tz="UTC"))
    ).any()


def test_save_load_and_fingerprint_are_stable(store, tmp_path):
    store.save(tmp_path / "r1")
    loaded = EpisodeStore.load(tmp_path / "r1.npz")
    assert loaded.fingerprint() == store.fingerprint()
    pd.testing.assert_frame_equal(loaded.frame("validation"), store.frame("validation"))
    again = EpisodeStore.build(store_bins := synthetic_bins(days=75))
    assert again.fingerprint() == store.fingerprint()  # deterministic build
    other = EpisodeStore.build(store_bins, order_seed=1)
    assert other.fingerprint() != store.fingerprint()


@pytest.mark.parametrize("k", [0, 6, 19])
def test_f2_changing_the_future_leaves_the_past_of_a_window_unchanged(k):
    """F2: rewrite every minute from t_k on; the window's first k + 1 points must not move."""
    minutes = {s: synthetic_minutes(seed=i, days=75) for i, s in enumerate(("AAA", "BBB"))}
    store = EpisodeStore.build(
        pd.concat([to_bins(m, s) for s, m in minutes.items()], ignore_index=True)
    )
    frame = store.frame("validation")
    w = int(np.flatnonzero((frame["symbol"] == "AAA") & (frame["date"] == "2022-01-09"))[1])
    t_k = frame["t0"].iloc[w] + pd.Timedelta(minutes=20 * k)
    t_k_ms = int(t_k.timestamp() * 1000)
    rng = np.random.default_rng(k)
    for m in minutes.values():
        later = m["open_time"] >= t_k_ms
        m.loc[later, "close"] *= np.exp(rng.normal(0, 0.01, later.sum()))
        m.loc[later, "volume"] *= rng.uniform(0.2, 5, later.sum())
        m.loc[later, "taker_buy_volume"] = m.loc[later, "volume"] * rng.uniform(0, 1, later.sum())
    moved = EpisodeStore.build(
        pd.concat([to_bins(m, s) for s, m in minutes.items()], ignore_index=True)
    )
    assert moved.frame("validation")["t0"].iloc[w] == frame["t0"].iloc[w]
    cfg1, p1 = store.episode("validation", w)
    cfg2, p2 = moved.episode("validation", w)
    assert cfg1 == cfg2
    np.testing.assert_array_equal(p1.sigma, p2.sigma)
    np.testing.assert_array_equal(p1.mid[: k + 1], p2.mid[: k + 1])
    np.testing.assert_array_equal(p1.imbalance[: k + 1], p2.imbalance[: k + 1])
    if k < 19:
        assert not np.array_equal(p1.mid[k + 1 : k + 3], p2.mid[k + 1 : k + 3])  # it did change
    seed = VALIDATION_BASE + w
    obs = []
    for s in (store, moved):
        env = ReplayExecutionEnv(s)
        o, _ = env.reset(seed=seed)
        seen = [o]
        for _ in range(k):
            o, *_ = env.step(np.array([0.0], dtype=np.float32))
            seen.append(o)
        obs.append(np.array(seen))
    np.testing.assert_array_equal(obs[0], obs[1])


def test_f5_a_brownian_market_through_the_pipeline_matches_the_simulator():
    """F5: synthetic Brownian bars -> bins -> forecasts -> normalised store -> replay."""
    sigma_minute = 0.0008
    b = synthetic_bins(
        symbols=("A1", "A2", "A3", "A4", "A5", "A6"), days=120, sigma_minute=sigma_minute
    )
    store = EpisodeStore.build(b)
    frame = store.frame("validation")
    true_sigma = sigma_minute * np.sqrt(20)
    assert frame["sigma_hat"].mean() / true_sigma == pytest.approx(1.0, abs=0.02)
    n = 2 * len(frame)
    res = {
        name: evaluate(lambda: ReplayExecutionEnv(store), s, n, VALIDATION_BASE, antithetic=True)
        for name, s in (("TWAP", TWAP()), ("AlmgrenChriss", AlmgrenChriss()))
    }
    j = {k: r.aggregate["objective_bps_mean"] for k, r in res.items()}
    assert j["TWAP"] == pytest.approx(32.83, abs=0.15)
    assert j["AlmgrenChriss"] == pytest.approx(28.87, abs=0.15)
    sd = {k: r.aggregate["implementation_shortfall_bps_std"] for k, r in res.items()}
    assert sd["AlmgrenChriss"] / sd["TWAP"] == pytest.approx(0.73, abs=0.03)
    assert sd["TWAP"] / 99.4 == pytest.approx(1.0, abs=0.06)


def test_the_simulated_order_is_about_a_tenth_of_market_volume():
    from rl_execution.config import ExecutionConfig

    out = almgren2005_participation(replay_base_config("default"), ExecutionConfig())
    assert out["sigma_horizon_bps"] == pytest.approx(178.9, abs=0.1)
    assert out["temp_bps_twap_slice"] == pytest.approx(7.5)
    assert out["perm_bps_total"] == pytest.approx(20.0)
    assert out["participation_temp"] == pytest.approx(0.13, abs=0.005)
    low, high = out["participation_perm_turnover_0.005"], out["participation_perm_turnover_0.01"]
    assert 0.09 < low < high < 0.12  # 9.5-11% of the period's volume


def test_window_spec_and_splits_are_validated(bins):
    with pytest.raises(ValueError):
        WindowSpec(starts_utc=("00:10",)).start_bins()
    with pytest.raises(ValueError):
        EpisodeStore.build(bins, mode="sideways")
    s = Splits()
    t = pd.Series(
        pd.to_datetime(["2021-12-31", "2022-01-01", "2024-01-01", "2026-10-01"], utc=True)
    )
    assert list(s.of(t)) == ["warm-up", "validation", "test", "after"]
