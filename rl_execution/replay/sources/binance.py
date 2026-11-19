"""Binance USD-M futures 1-minute bars from the public archive at data.binance.vision.

The archive needs no account or key, serves one zip per symbol and month together with a
``.CHECKSUM`` file (its SHA-256), and anyone can re-download the identical files.  This
module fetches them (standard library only: resumable, checksum-verified, atomic) and reads
one month into a frame.

Layout on disk, under ``<raw_dir>/binance_um/klines_1m/``::

    <SYMBOL>/<SYMBOL>-1m-YYYY-MM.zip
    <SYMBOL>/<SYMBOL>-1m-YYYY-MM.zip.CHECKSUM

Facts about the files checked on real downloads (2026-11-18): some months start with a
header row and some do not; futures timestamps are in milliseconds (the spot archive
switched to microseconds in 2025, so anything above 1e14 is read as microseconds); a
complete month has ``days x 1440`` rows.
"""

from __future__ import annotations

import hashlib
import io
import os
import shutil
import time
import urllib.error
import urllib.request
import zipfile
from pathlib import Path
from typing import Any, Callable, List, Optional, Sequence

import numpy as np
import pandas as pd

ARCHIVE = "https://data.binance.vision"
#: A generic client name: nothing that identifies the person running the download.
USER_AGENT = "python-data-fetch/1.0"
#: Columns of a kline file, in order (the official README's names, ``count`` -> ``n_trades``).
KLINE_COLUMNS = [
    "open_time",
    "open",
    "high",
    "low",
    "close",
    "volume",
    "close_time",
    "quote_volume",
    "n_trades",
    "taker_buy_volume",
    "taker_buy_quote_volume",
    "ignore",
]
#: The ten liquid perpetuals of the study, and the stand-ins should one lack a month.
DEFAULT_SYMBOLS = [
    "BTCUSDT",
    "ETHUSDT",
    "SOLUSDT",
    "BNBUSDT",
    "XRPUSDT",
    "DOGEUSDT",
    "ADAUSDT",
    "AVAXUSDT",
    "LINKUSDT",
    "LTCUSDT",
]
RESERVE_SYMBOLS = ["DOTUSDT", "BCHUSDT", "TRXUSDT"]
DEFAULT_START, DEFAULT_END = "2021-10", "2026-09"
#: Sub-directory of the raw-data root that holds these files.
KLINE_DIR = Path("binance_um") / "klines_1m"

Opener = Callable[..., Any]


def month_range(start: str, end: str) -> List[str]:
    """``"2021-10", "2022-01"`` -> ``["2021-10", "2021-11", "2021-12", "2022-01"]``."""
    y, m = (int(x) for x in start.split("-"))
    y_end, m_end = (int(x) for x in end.split("-"))
    if (y, m) > (y_end, m_end):
        raise ValueError(f"start {start} is after end {end}")
    out = []
    while (y, m) <= (y_end, m_end):
        out.append(f"{y:04d}-{m:02d}")
        y, m = (y + 1, 1) if m == 12 else (y, m + 1)
    return out


def kline_name(symbol: str, month: str, interval: str = "1m") -> str:
    return f"{symbol}-{interval}-{month}.zip"


def kline_url(symbol: str, month: str, interval: str = "1m") -> str:
    """URL of one month of USD-M futures bars."""
    name = kline_name(symbol, month, interval)
    return f"{ARCHIVE}/data/futures/um/monthly/klines/{symbol}/{interval}/{name}"


def kline_path(raw_dir: Path, symbol: str, month: str, interval: str = "1m") -> Path:
    """Where one month's zip lives under the raw-data root."""
    return Path(raw_dir) / KLINE_DIR / symbol / kline_name(symbol, month, interval)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _download(url: str, opener: Opener, retries: int, backoff: float, timeout: float) -> bytes:
    """GET ``url`` with retries; a 404 is final (``FileNotFoundError``), not retried."""
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    last: Optional[BaseException] = None
    for attempt in range(max(int(retries), 1)):
        try:
            with opener(request, timeout=timeout) as response:
                return response.read()
        except urllib.error.HTTPError as exc:
            if exc.code == 404:
                raise FileNotFoundError(f"not in the archive: {url}") from exc
            last = exc
        except (urllib.error.URLError, OSError) as exc:  # timeouts, resets, DNS
            last = exc
        if attempt + 1 < retries:
            time.sleep(backoff * 2**attempt)
    raise ConnectionError(f"failed after {retries} attempts: {url}") from last


def _parse_checksum(text: str, expected_name: str) -> str:
    """The hex digest from a ``.CHECKSUM`` line (``<sha256>  <file name>``)."""
    parts = text.strip().split()
    if not parts or len(parts[0]) != 64:
        raise ValueError(f"unreadable checksum file for {expected_name}: {text[:80]!r}")
    if len(parts) > 1 and parts[-1] != expected_name:
        raise ValueError(f"checksum names {parts[-1]!r}, expected {expected_name!r}")
    return parts[0].lower()


def is_verified(dest: Path) -> bool:
    """True when ``dest`` and its ``.CHECKSUM`` exist and agree."""
    checksum = dest.with_name(dest.name + ".CHECKSUM")
    if not (dest.exists() and checksum.exists()):
        return False
    expected = _parse_checksum(checksum.read_text(encoding="utf-8"), dest.name)
    return sha256_file(dest) == expected


def fetch_file(
    url: str,
    dest: Path,
    *,
    opener: Opener = urllib.request.urlopen,
    retries: int = 3,
    backoff: float = 1.0,
    timeout: float = 60.0,
) -> bool:
    """Download ``url`` and ``url.CHECKSUM`` to ``dest``, verified; skip if already verified.

    The file is written to ``<dest>.part`` and renamed only once its SHA-256 matches, so an
    interrupted run never leaves a half-written file under the final name.  Returns True if
    something was downloaded, False if ``dest`` was already present and verified.
    """
    dest = Path(dest)
    if is_verified(dest):
        return False
    dest.parent.mkdir(parents=True, exist_ok=True)
    checksum_text = _download(url + ".CHECKSUM", opener, retries, backoff, timeout).decode()
    expected = _parse_checksum(checksum_text, dest.name)
    for attempt in range(max(int(retries), 1)):
        blob = _download(url, opener, retries, backoff, timeout)
        if hashlib.sha256(blob).hexdigest() == expected:
            break
        if attempt + 1 < retries:
            time.sleep(backoff * 2**attempt)
    else:
        raise ValueError(f"checksum mismatch after {retries} downloads: {url}")
    part = dest.with_name(dest.name + ".part")
    part.write_bytes(blob)
    os.replace(part, dest)
    dest.with_name(dest.name + ".CHECKSUM").write_bytes(checksum_text.strip().encode() + b"\n")
    return True


def fetch_klines(
    symbols: Sequence[str],
    start: str,
    end: str,
    raw_dir: Path,
    *,
    opener: Opener = urllib.request.urlopen,
    pause: float = 0.2,
    retries: int = 3,
    backoff: float = 1.0,
    min_free_gb: float = 10.0,
    log: Optional[Callable[[str], None]] = print,
) -> List[Path]:
    """Fetch every month of ``symbols`` from ``start`` to ``end`` into ``raw_dir``.

    Resumable: files already present and verified are skipped, so a second run downloads
    nothing.  Stops before downloading if the disk holding ``raw_dir`` has less than
    ``min_free_gb`` free.  Returns the paths of all requested files.
    """
    raw_dir = Path(raw_dir)
    raw_dir.mkdir(parents=True, exist_ok=True)
    free_gb = shutil.disk_usage(raw_dir).free / 1e9
    if free_gb < min_free_gb:
        raise OSError(f"only {free_gb:.1f} GB free under {raw_dir}; need {min_free_gb:g} GB")
    months = month_range(start, end)
    paths, fetched, skipped = [], 0, 0
    total = len(symbols) * len(months)
    for symbol in symbols:
        for month in months:
            dest = kline_path(raw_dir, symbol, month)
            new = fetch_file(
                kline_url(symbol, month), dest, opener=opener, retries=retries, backoff=backoff
            )
            paths.append(dest)
            if new:
                fetched += 1
                if pause > 0:
                    time.sleep(pause)
            else:
                skipped += 1
            done = fetched + skipped
            if log is not None and (new or done == total) and (done % 25 == 0 or done == total):
                log(f"  {done}/{total} files ({fetched} downloaded, {skipped} already present)")
    if log is not None:
        log(f"{total} files under {raw_dir / KLINE_DIR}: {fetched} downloaded, {skipped} present")
    return paths


def read_kline_zip(path: Path) -> pd.DataFrame:
    """One month of bars as a frame, one row per minute in time order.

    Detects a header row; converts microsecond timestamps to milliseconds; returns
    ``open_time`` / ``close_time`` / ``n_trades`` as int64 and the rest as float64, without
    the ``ignore`` column.  Exact duplicate rows are dropped; anything else out of order
    raises ``ValueError``.
    """
    with zipfile.ZipFile(path) as archive:
        members = [n for n in archive.namelist() if n.lower().endswith(".csv")]
        if len(members) != 1:
            raise ValueError(f"{path}: expected one CSV inside, found {members}")
        raw = archive.read(members[0])
    first = raw.split(b"\n", 1)[0].split(b",", 1)[0].strip()
    header = not first.lstrip(b"-").isdigit()
    frame = pd.read_csv(
        io.BytesIO(raw),
        header=None,
        skiprows=1 if header else 0,
        names=KLINE_COLUMNS,
        dtype={c: np.float64 for c in KLINE_COLUMNS if c not in ("open_time", "close_time")},
    )
    frame = frame.drop(columns="ignore")
    for col in ("open_time", "close_time"):
        values = frame[col].to_numpy(dtype=np.int64)
        frame[col] = np.where(values > 10**14, values // 1000, values)
    frame["n_trades"] = frame["n_trades"].astype(np.int64)
    frame = frame.drop_duplicates(keep="first")
    times = frame["open_time"].to_numpy()
    if times.size > 1 and not np.all(np.diff(times) > 0):
        bad = int(np.argmax(np.diff(times) <= 0))
        raise ValueError(
            f"{path}: open_time not strictly increasing at row {bad + 1} "
            f"({times[bad]} -> {times[bad + 1]}) after dropping exact duplicates"
        )
    return frame.reset_index(drop=True)
