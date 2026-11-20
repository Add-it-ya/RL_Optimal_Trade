"""Synthetic market data for the replay tests: Brownian minute bars and their bins."""

import json
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

from rl_execution.replay.bins import to_bins
from rl_execution.replay.schema import frame_sha256


def synthetic_minutes(start="2021-11-01", days=120, sigma_minute=0.0008, seed=0, flow=None):
    """Minute bars of a driftless log random walk with constant volatility.

    Volumes are random; the taker-buy share is independent of the returns unless ``flow``
    (a coefficient) makes the next minute's return depend on it.
    """
    rng = np.random.default_rng(seed)
    n = days * 1440
    t0 = int(pd.Timestamp(start, tz="UTC").timestamp() * 1000)
    share = rng.uniform(0.3, 0.7, n)
    shock = rng.normal(0.0, sigma_minute, n)
    if flow is not None:
        shock[1:] += flow * sigma_minute * (2 * share[:-1] - 1)
    close = 100.0 * np.exp(np.cumsum(shock))
    volume = rng.uniform(50.0, 150.0, n)
    return pd.DataFrame(
        {
            "open_time": t0 + 60_000 * np.arange(n, dtype=np.int64),
            "close": close,
            "volume": volume,
            "taker_buy_volume": volume * share,
            "quote_volume": volume * close,
            "n_trades": np.full(n, 20.0),
            "missing": np.zeros(n, dtype=bool),
        }
    )


def synthetic_bins(symbols=("AAA", "BBB"), **kw):
    seeds = {s: k for k, s in enumerate(symbols)}
    return pd.concat(
        [to_bins(synthetic_minutes(seed=seeds[s], **kw), s) for s in symbols], ignore_index=True
    )


def write_dataset(
    data_dir: Path,
    bins: pd.DataFrame,
    dataset: str = "binance_um",
    raw_sha256: Optional[str] = None,
) -> Path:
    """Lay ``bins`` out like ``rlx build-data`` does (table + a minimal manifest).

    ``raw_sha256`` stands for the hash of the raw files the table was binned from; by default
    it follows the table's content, so different synthetic data counts as different raw files.
    """
    processed = Path(data_dir) / "processed" / dataset
    processed.mkdir(parents=True, exist_ok=True)
    bins.to_parquet(processed / "bins_20m.parquet", index=False)
    bins_hash = frame_sha256(bins)
    raw = raw_sha256 if raw_sha256 is not None else f"synthetic-{bins_hash}"
    manifest = {"bins_sha256": bins_hash, "raw_sha256": raw, "raw_files": []}
    (processed / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    return processed
