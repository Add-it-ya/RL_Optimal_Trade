"""The 20-minute bin table: its columns, their meaning, and a validator.

One row per symbol and bin; bin ``j`` covers ``[ts_j, ts_j + 20 min)`` on a UTC grid aligned
to midnight (72 bins a day).  Every column is known by the end of its bin at the latest:

============  ====================================================================
``symbol``    the instrument
``ts``        bin start (UTC)
``price``     ``C(ts)``: the last trade price strictly before ``ts`` (the close of the
              minute bar ending at ``ts``) -- the price a decision at ``ts`` sees
``ret``       ``ln C(ts + 20 min) - ln C(ts)``: the bin's log return
``volume``    base-asset volume traded in the bin
``taker_buy_volume``  of which bought by takers (aggressive buys)
``quote_volume``      traded value in the quote asset (USDT)
``n_trades``  number of trades
``n_missing`` minutes of the bin absent from the archive (0..20)
``bin_of_day``  ``0..71``, the bin's position in its UTC day
============  ====================================================================

A missing minute contributes nothing to the volumes; a missing last minute makes the next
bin's ``price`` (and this bin's ``ret``) NaN.
"""

from __future__ import annotations

import hashlib
from typing import Dict

import numpy as np
import pandas as pd

BIN_MINUTES = 20
BINS_PER_DAY = 24 * 60 // BIN_MINUTES

#: Column -> dtype kind ("f" float, "i" integer, "M" datetime, "O" text).
BIN_COLUMNS: Dict[str, str] = {
    "symbol": "O",
    "ts": "M",
    "price": "f",
    "ret": "f",
    "volume": "f",
    "taker_buy_volume": "f",
    "quote_volume": "f",
    "n_trades": "i",
    "n_missing": "i",
    "bin_of_day": "i",
}


def column_bytes(col: pd.Series) -> bytes:
    """A canonical byte encoding of one column, independent of the file format it came from."""
    if pd.api.types.is_datetime64_any_dtype(col):
        values = col.dt.tz_convert("UTC") if col.dt.tz is not None else col
        return np.ascontiguousarray(values.to_numpy(dtype="datetime64[ns]").view("<i8")).tobytes()
    if pd.api.types.is_bool_dtype(col):
        return np.ascontiguousarray(col.to_numpy(dtype=bool)).tobytes()
    if pd.api.types.is_numeric_dtype(col):
        return np.ascontiguousarray(col.to_numpy(dtype=float), dtype="<f8").tobytes()
    return "\n".join("" if pd.isna(v) else str(v) for v in col).encode("utf-8")


def frame_sha256(frame: pd.DataFrame) -> str:
    """Content hash of a table (column names and values, in order)."""
    h = hashlib.sha256()
    h.update(",".join(map(str, frame.columns)).encode())
    for col in frame.columns:
        h.update(column_bytes(frame[col].reset_index(drop=True)))
    return h.hexdigest()


def validate_bins(bins: pd.DataFrame, bin_minutes: int = BIN_MINUTES) -> None:
    """Raise ``ValueError`` unless ``bins`` is a well-formed bin table."""
    missing = [c for c in BIN_COLUMNS if c not in bins]
    if missing:
        raise ValueError(f"bin table lacks columns {missing}")
    for col, kind in BIN_COLUMNS.items():
        actual = bins[col].dtype.kind
        ok = actual == kind or (kind == "O" and actual in ("O", "U", "S", "T"))
        if not ok:
            raise ValueError(f"column {col} has dtype {bins[col].dtype}, expected kind {kind!r}")
    step = pd.Timedelta(minutes=bin_minutes)
    for symbol, grp in bins.groupby("symbol", sort=False):
        ts = grp["ts"]
        if ts.dt.tz is None or str(ts.dt.tz) != "UTC":
            raise ValueError(f"{symbol}: ts must be timezone-aware UTC")
        diffs = ts.diff().dropna()
        if len(diffs) and not (diffs == step).all():
            raise ValueError(f"{symbol}: bins are not a complete {bin_minutes}-minute grid")
        minute_of_day = ts.dt.hour * 60 + ts.dt.minute
        if (minute_of_day % bin_minutes != 0).any():
            raise ValueError(f"{symbol}: bins are not aligned to midnight UTC")
        if not (grp["bin_of_day"].to_numpy() == (minute_of_day // bin_minutes).to_numpy()).all():
            raise ValueError(f"{symbol}: bin_of_day disagrees with ts")
    if ((bins["n_missing"] < 0) | (bins["n_missing"] > bin_minutes)).any():
        raise ValueError("n_missing outside 0..bin_minutes")
    if (bins["volume"] < 0).any() or (bins["taker_buy_volume"] < 0).any():
        raise ValueError("negative volume")
    excess = bins["taker_buy_volume"] - bins["volume"]
    if (excess > 1e-6 * np.maximum(bins["volume"], 1.0)).any():
        raise ValueError("taker-buy volume exceeds total volume")
    prices = bins["price"].to_numpy(dtype=float)
    if (prices[~np.isnan(prices)] <= 0).any():
        raise ValueError("non-positive price")
