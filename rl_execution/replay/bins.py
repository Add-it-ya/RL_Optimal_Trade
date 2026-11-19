"""From 1-minute bars to the 20-minute bin table, with a data-quality report.

:func:`minute_frame` reads one symbol's monthly files into one row per minute on a complete
UTC index (absent minutes are kept as rows marked ``missing``); :func:`to_bins` aggregates it
to the bin table of :mod:`rl_execution.replay.schema`; :func:`build_dataset` does both for
every symbol and writes the table, a manifest of every input file and ``QUALITY.md``.

The data-side window filters of the study live here too (:func:`window_data_flags`), so the
quality report can count what they drop before any forecast is made.
"""

from __future__ import annotations

import calendar
import hashlib
import json
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from rl_execution.replay.schema import (
    BIN_COLUMNS,
    BIN_MINUTES,
    BINS_PER_DAY,
    frame_sha256,
    validate_bins,
)
from rl_execution.replay.sources.binance import kline_path, month_range, read_kline_zip

MINUTE_MS = 60_000

#: Window start times (UTC) of the study: three disjoint windows a day.
WINDOW_STARTS = ("00:00", "08:00", "16:00")
#: Decision points per window (``horizon + 2``, the environment's path length).
WINDOW_POINTS = 22
#: More missing minutes than this in any bin a window uses drops the window.
MAX_MISSING_MINUTES = 2


def _month_start_ms(month: str) -> int:
    y, m = (int(x) for x in month.split("-"))
    return int(datetime(y, m, 1, tzinfo=timezone.utc).timestamp() * 1000)


def _month_end_ms(month: str) -> int:
    """First millisecond after ``month``."""
    y, m = (int(x) for x in month.split("-"))
    y2, m2 = (y + 1, 1) if m == 12 else (y, m + 1)
    return int(datetime(y2, m2, 1, tzinfo=timezone.utc).timestamp() * 1000)


def minute_frame(raw_dir: Path, symbol: str, start: str, end: str) -> pd.DataFrame:
    """Every minute of ``start``..``end`` (months, inclusive) for one symbol, in order.

    Columns: ``open_time`` (ms), the kline columns, and ``missing`` (True for minutes the
    archive does not have; their prices and volumes are NaN).
    """
    frames = []
    for month in month_range(start, end):
        path = kline_path(raw_dir, symbol, month)
        if not path.exists():
            raise FileNotFoundError(f"{path} is missing; run `rlx fetch-data` first")
        frames.append(read_kline_zip(path))
    data = pd.concat(frames, ignore_index=True).drop_duplicates("open_time", keep="first")
    if (data["open_time"] % MINUTE_MS != 0).any():
        raise ValueError(f"{symbol}: open_time not on whole minutes")
    t_start, t_end = _month_start_ms(start), _month_end_ms(end)
    data = data[(data["open_time"] >= t_start) & (data["open_time"] < t_end)]
    full = np.arange(t_start, t_end, MINUTE_MS, dtype=np.int64)
    frame = data.set_index("open_time").reindex(full)
    frame.index.name = "open_time"
    frame["missing"] = frame["close"].isna().to_numpy()
    return frame.reset_index()


def to_bins(minutes: pd.DataFrame, symbol: str, bin_minutes: int = BIN_MINUTES) -> pd.DataFrame:
    """Aggregate a complete minute frame to the bin table (one row per bin)."""
    t = minutes["open_time"].to_numpy(dtype=np.int64)
    if t.size == 0 or t.size % bin_minutes:
        raise ValueError(f"{t.size} minutes do not make whole {bin_minutes}-minute bins")
    if not np.all(np.diff(t) == MINUTE_MS):
        raise ValueError("minute frame is not a complete one-minute grid")
    if (t[0] // MINUTE_MS) % bin_minutes:
        raise ValueError("minute frame does not start on a bin boundary")
    n_bins = t.size // bin_minutes
    shape = (n_bins, bin_minutes)

    def total(col: str) -> np.ndarray:
        return np.nan_to_num(minutes[col].to_numpy(dtype=float)).reshape(shape).sum(axis=1)

    close = minutes["close"].to_numpy(dtype=float)
    end_close = close[bin_minutes - 1 :: bin_minutes]  # C(end of bin): the bin's last close
    price = np.concatenate([[np.nan], end_close[:-1]])  # C(start of bin)
    with np.errstate(invalid="ignore", divide="ignore"):
        ret = np.log(end_close) - np.log(price)
    starts = t[::bin_minutes]
    frame = pd.DataFrame(
        {
            "symbol": symbol,
            "ts": pd.to_datetime(starts, unit="ms", utc=True),
            "price": price,
            "ret": ret,
            "volume": total("volume"),
            "taker_buy_volume": total("taker_buy_volume"),
            "quote_volume": total("quote_volume"),
            "n_trades": total("n_trades").astype(np.int64),
            "n_missing": minutes["missing"].to_numpy().reshape(shape).sum(axis=1).astype(np.int64),
            "bin_of_day": ((starts // MINUTE_MS) % (24 * 60) // bin_minutes).astype(np.int64),
        }
    )
    return frame[list(BIN_COLUMNS)]


# --------------------------------------------------------------------------- windows
@dataclass(frozen=True)
class WindowSpec:
    """Where windows start and how many bins they span."""

    horizon: int = 20
    bin_minutes: int = BIN_MINUTES
    starts_utc: Sequence[str] = WINDOW_STARTS

    @property
    def points(self) -> int:
        return self.horizon + 2

    def start_bins(self) -> List[int]:
        """``bin_of_day`` of each window start."""
        out = []
        for hhmm in self.starts_utc:
            h, m = (int(x) for x in hhmm.split(":"))
            if (h * 60 + m) % self.bin_minutes:
                raise ValueError(f"window start {hhmm} is not on the {self.bin_minutes}-min grid")
            out.append((h * 60 + m) // self.bin_minutes)
        return out


@dataclass(frozen=True)
class Splits:
    """Calendar split of the windows by the UTC date of their start (inclusive bounds).

    Before ``validation[0]`` is warm-up: history for the forecasts, never scored.
    """

    validation: Tuple[str, str] = ("2022-01-01", "2023-12-31")
    test: Tuple[str, str] = ("2024-01-01", "2026-09-30")

    def of(self, t0: pd.Series) -> pd.Series:
        """The split of each start time: validation, test, warm-up, between or after."""
        day = pd.to_datetime(t0, utc=True).dt.strftime("%Y-%m-%d")
        out = pd.Series("after", index=t0.index, dtype=object)
        out[day < self.validation[0]] = "warm-up"
        out[(day >= self.validation[0]) & (day <= self.validation[1])] = "validation"
        out[(day > self.validation[1]) & (day < self.test[0])] = "between"
        out[(day >= self.test[0]) & (day <= self.test[1])] = "test"
        return out


def window_data_flags(bins: pd.DataFrame, spec: WindowSpec = WindowSpec()) -> pd.DataFrame:
    """Every candidate window of one symbol's bins, with the data-side quality filters.

    A window starting at bin ``j0`` uses the decision prices of bins ``j0 .. j0 + P - 1``
    (``P = horizon + 2`` points) and the volumes of bins ``j0 - 1 .. j0 + P - 2`` (the flow
    imbalance seen at each point comes from the bin that just ended).  Flags, each True when
    the window must be dropped:

    * ``missing_price`` -- a decision price is missing;
    * ``missing_minutes`` -- more than ``MAX_MISSING_MINUTES`` minutes missing in any of
      those bins;
    * ``zero_volume`` -- any of those bins traded nothing.

    Returns one row per window: ``symbol``, ``j0`` (row position in ``bins``), ``t0``, the
    three flags and ``data_ok``.
    """
    if bins["symbol"].nunique() != 1:
        raise ValueError("window_data_flags works on one symbol at a time")
    bins = bins.reset_index(drop=True)
    points = spec.points
    starts = set(spec.start_bins())
    j0 = np.flatnonzero(bins["bin_of_day"].isin(starts).to_numpy())
    j0 = j0[(j0 >= 1) & (j0 + points - 1 < len(bins))]
    price_rows = j0[:, None] + np.arange(points)[None, :]
    flow_rows = j0[:, None] + np.arange(-1, points - 1)[None, :]
    price = bins["price"].to_numpy(dtype=float)
    volume = bins["volume"].to_numpy(dtype=float)
    n_missing = bins["n_missing"].to_numpy()
    missing_price = np.isnan(price[price_rows]).any(axis=1)
    missing_minutes = (n_missing[flow_rows] > MAX_MISSING_MINUTES).any(axis=1)
    zero_volume = (volume[flow_rows] <= 0).any(axis=1)
    flags = pd.DataFrame(
        {
            "symbol": bins["symbol"].iloc[0],
            "j0": j0,
            "t0": bins["ts"].to_numpy()[j0],
            "missing_price": missing_price,
            "missing_minutes": missing_minutes,
            "zero_volume": zero_volume,
        }
    )
    flags["t0"] = pd.to_datetime(flags["t0"], utc=True)
    flags["data_ok"] = ~(flags["missing_price"] | flags["missing_minutes"] | flags["zero_volume"])
    return flags


# --------------------------------------------------------------------------- dataset
def _file_record(path: Path, minutes: pd.DataFrame, month: str) -> Dict[str, Any]:
    from rl_execution.replay.sources.binance import sha256_file

    t0, t1 = _month_start_ms(month), _month_end_ms(month)
    sel = minutes[(minutes["open_time"] >= t0) & (minutes["open_time"] < t1)]
    y, m = (int(x) for x in month.split("-"))
    return {
        "file": path.name,
        "sha256": sha256_file(path),
        "expected_minutes": calendar.monthrange(y, m)[1] * 24 * 60,
        "rows": int((~sel["missing"]).sum()),
        "missing_minutes": int(sel["missing"].sum()),
    }


def _gaps(minutes: pd.DataFrame) -> List[Dict[str, Any]]:
    """Runs of consecutive missing minutes: start (UTC) and length."""
    miss = minutes["missing"].to_numpy()
    if not miss.any():
        return []
    edges = np.diff(np.concatenate([[0], miss.astype(np.int8), [0]]))
    starts, ends = np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)
    t = minutes["open_time"].to_numpy()
    return [
        {
            "start": pd.Timestamp(int(t[s]), unit="ms", tz="UTC").isoformat(),
            "minutes": int(e - s),
        }
        for s, e in zip(starts, ends)
    ]


def build_dataset(
    raw_dir: Path,
    out_dir: Path,
    symbols: Sequence[str],
    start: str,
    end: str,
    bin_minutes: int = BIN_MINUTES,
    spec: Optional[WindowSpec] = None,
    log=print,
) -> pd.DataFrame:
    """Build ``bins_<n>m.parquet``, ``manifest.json`` and ``QUALITY.md`` in ``out_dir``."""
    from rl_execution.utils.provenance import git_is_dirty, git_sha

    spec = spec or WindowSpec(bin_minutes=bin_minutes)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tables, files, quality = [], [], []
    for symbol in symbols:
        minutes = minute_frame(raw_dir, symbol, start, end)
        for month in month_range(start, end):
            record = _file_record(kline_path(raw_dir, symbol, month), minutes, month)
            files.append({"symbol": symbol, "month": month, **record})
        bins = to_bins(minutes, symbol, bin_minutes)
        flags = window_data_flags(bins, spec)
        close = minutes["close"]
        quality.append(
            {
                "symbol": symbol,
                "minutes": len(minutes),
                "missing_minutes": int(minutes["missing"].sum()),
                "gaps": _gaps(minutes),
                "bins": len(bins),
                "bins_expected": len(minutes) // bin_minutes,
                "zero_volume_bins": int((bins["volume"] <= 0).sum()),
                "bins_with_missing": int((bins["n_missing"] > 0).sum()),
                "min_close": float(close.min()),
                "max_close": float(close.max()),
                "flags": flags,
            }
        )
        tables.append(bins)
        if log:
            log(
                f"  {symbol}: {len(bins):,} bins, {int(minutes['missing'].sum()):,} missing "
                f"minutes, {int((~flags['data_ok']).sum())} of {len(flags):,} windows flagged"
            )
    table = pd.concat(tables, ignore_index=True)
    validate_bins(table, bin_minutes)
    bins_file = out_dir / f"bins_{bin_minutes}m.parquet"
    table.to_parquet(bins_file, index=False)

    raw_hash = hashlib.sha256(
        "\n".join(f"{f['file']}:{f['sha256']}" for f in files).encode()
    ).hexdigest()
    manifest = {
        "source": "binance_um",
        "build_args": {
            "symbols": list(symbols),
            "start": start,
            "end": end,
            "bin_minutes": bin_minutes,
        },
        "raw_sha256": raw_hash,
        "bins_file": bins_file.name,
        "bins_sha256": frame_sha256(table),
        "n_bins": {q["symbol"]: q["bins"] for q in quality},
        "raw_files": files,
        "code": {"git_sha": git_sha(), "git_dirty": git_is_dirty()},
        "built_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    (out_dir / "QUALITY.md").write_text(quality_report(quality, files, spec), encoding="utf-8")
    return table


def quality_report(quality: List[Dict[str, Any]], files: List[Dict[str, Any]], spec) -> str:
    """Markdown summary of what the archive delivered and what the window filters drop."""
    lines = [
        "# Data quality: Binance USD-M 1-minute bars",
        "",
        f"Bins of {spec.bin_minutes} minutes ({BINS_PER_DAY if spec.bin_minutes == BIN_MINUTES else '—'}"
        " a day, UTC). A minute is *missing* when the archive has no bar for it.",
        "",
        "## Coverage per symbol",
        "",
        "| symbol | minutes | missing | gaps | longest gap (min) | bins | zero-volume bins "
        "| bins with a missing minute | min close | max close |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for q in quality:
        longest = max((g["minutes"] for g in q["gaps"]), default=0)
        lines.append(
            f"| {q['symbol']} | {q['minutes']:,} | {q['missing_minutes']:,} | {len(q['gaps'])} "
            f"| {longest} | {q['bins']:,} | {q['zero_volume_bins']} | {q['bins_with_missing']} "
            f"| {q['min_close']:.6g} | {q['max_close']:.6g} |"
        )
    month_gaps = [f for f in files if f["missing_minutes"] > 0]
    lines += ["", "## Months with missing minutes", ""]
    if month_gaps:
        lines += ["| symbol | month | missing minutes |", "|---|---|---|"]
        lines += [f"| {f['symbol']} | {f['month']} | {f['missing_minutes']} |" for f in month_gaps]
    else:
        lines.append("None: every month has exactly days x 1440 bars.")
    lines += ["", "## Gaps (runs of missing minutes)", ""]
    any_gap = False
    for q in quality:
        for g in q["gaps"]:
            if not any_gap:
                lines += ["| symbol | start (UTC) | minutes |", "|---|---|---|"]
                any_gap = True
            lines.append(f"| {q['symbol']} | {g['start']} | {g['minutes']} |")
    if not any_gap:
        lines.append("None.")
    lines += [
        "",
        "## Windows dropped by the data filters",
        "",
        f"Windows start at {', '.join(spec.starts_utc)} UTC and use {spec.points} decision "
        "prices. A window is dropped when a decision price is missing, when any bin it uses "
        f"has more than {MAX_MISSING_MINUTES} missing minutes, or when any of those bins "
        "traded nothing. (The forecast filters -- too little history, a non-finite forecast "
        "-- are counted when the episode stores are built.)",
        "",
        "| split | symbol | windows | missing price | missing minutes | zero volume | kept |",
        "|---|---|---|---|---|---|---|",
    ]
    for q in quality:
        flags = q["flags"].assign(split=Splits().of(q["flags"]["t0"]))
        for split in ("validation", "test"):
            f = flags[flags["split"] == split]
            lines.append(
                f"| {split} | {q['symbol']} | {len(f):,} | {int(f['missing_price'].sum())} "
                f"| {int(f['missing_minutes'].sum())} | {int(f['zero_volume'].sum())} "
                f"| {int(f['data_ok'].sum()):,} |"
            )
    lines.append("")
    return "\n".join(lines)


def load_bins(processed_dir: Path, bin_minutes: int = BIN_MINUTES) -> pd.DataFrame:
    """The bin table written by :func:`build_dataset`."""
    path = Path(processed_dir) / f"bins_{bin_minutes}m.parquet"
    if not path.exists():
        raise FileNotFoundError(f"{path} is missing; run `rlx build-data` first")
    table = pd.read_parquet(path)
    validate_bins(table, bin_minutes)
    return table
