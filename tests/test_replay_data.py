"""Real-data inputs: the archive fetcher and the kline reader (no network: a fake archive)."""

import hashlib
import io
import json
import urllib.error
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from rl_execution.replay.sources import binance

T0 = 1_633_046_400_000  # 2021-10-01 00:00 UTC in ms


def kline_rows(n, start_ms=T0, price=100.0, seed=0):
    """``n`` one-minute bars as CSV lines (the archive's 12 columns)."""
    rng = np.random.default_rng(seed)
    lines = []
    for i in range(n):
        o = price + i * 0.01
        c = o + float(rng.normal(0, 0.05))
        vol = float(rng.uniform(10, 20))
        buy = vol * float(rng.uniform(0.3, 0.7))
        t = start_ms + 60_000 * i
        lines.append(
            f"{t},{o:.2f},{max(o, c) + 0.01:.2f},{min(o, c) - 0.01:.2f},{c:.2f},{vol:.3f},"
            f"{t + 59_999},{vol * o:.5f},{10 + i},{buy:.3f},{buy * o:.5f},0"
        )
    return lines


def make_zip(path: Path, lines, header=False):
    text = "\n".join(
        (
            [
                "open_time,open,high,low,close,volume,close_time,quote_volume,count,"
                "taker_buy_volume,taker_buy_quote_volume,ignore"
            ]
            if header
            else []
        )
        + list(lines)
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr(path.name.replace(".zip", ".csv"), text + "\n")
    path.write_bytes(buf.getvalue())
    return path


class FakeArchive:
    """Serves files from a local folder laid out like data.binance.vision."""

    def __init__(self, root: Path):
        self.root = root
        self.requests = []
        self.fail_next = 0  # transient failures to inject
        self.corrupt = set()  # URLs whose payload is altered

    def publish(self, symbol, month, lines, header=False):
        rel = binance.kline_url(symbol, month).split("data.binance.vision/", 1)[1]
        path = make_zip(self.root / rel, lines, header=header)
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        (path.parent / (path.name + ".CHECKSUM")).write_text(f"{digest}  {path.name}\n")
        return path

    def __call__(self, request, timeout=None):
        url = request.full_url
        self.requests.append(request)
        if self.fail_next:
            self.fail_next -= 1
            raise urllib.error.URLError("connection reset")
        path = self.root / url.split("data.binance.vision/", 1)[1]
        if not path.exists():
            raise urllib.error.HTTPError(url, 404, "Not Found", hdrs=None, fp=None)
        blob = path.read_bytes()
        if url in self.corrupt:
            blob = blob[:-1] + bytes([blob[-1] ^ 1])
        return io.BytesIO(blob)


@pytest.fixture()
def archive(tmp_path):
    fake = FakeArchive(tmp_path / "archive")
    for symbol in ("AAAUSDT", "BBBUSDT"):
        for k, month in enumerate(("2021-11", "2021-12")):
            fake.publish(symbol, month, kline_rows(30, seed=k), header=(k == 1))
    return fake


def test_month_range_and_urls():
    assert binance.month_range("2021-11", "2022-02") == ["2021-11", "2021-12", "2022-01", "2022-02"]
    assert len(binance.month_range("2021-10", "2026-09")) == 60
    with pytest.raises(ValueError):
        binance.month_range("2022-01", "2021-12")
    assert binance.kline_url("BTCUSDT", "2024-02") == (
        "https://data.binance.vision/data/futures/um/monthly/klines/BTCUSDT/1m/"
        "BTCUSDT-1m-2024-02.zip"
    )


def test_fetch_is_verified_resumable_and_downloads_nothing_twice(archive, tmp_path):
    raw = tmp_path / "raw"
    kw = dict(opener=archive, pause=0, backoff=0, min_free_gb=0, log=None)
    paths = binance.fetch_klines(["AAAUSDT", "BBBUSDT"], "2021-11", "2021-12", raw, **kw)
    assert len(paths) == 4 and all(binance.is_verified(p) for p in paths)
    assert len(archive.requests) == 8  # one zip and one checksum per file
    assert not list(raw.rglob("*.part"))

    archive.requests.clear()
    binance.fetch_klines(["AAAUSDT", "BBBUSDT"], "2021-11", "2021-12", raw, **kw)
    assert archive.requests == []  # verified locally, nothing re-requested

    paths[1].write_bytes(b"truncated")  # a damaged file is fetched again
    binance.fetch_klines(["AAAUSDT", "BBBUSDT"], "2021-11", "2021-12", raw, **kw)
    assert len(archive.requests) == 2 and binance.is_verified(paths[1])


def test_requests_carry_only_a_generic_user_agent(archive, tmp_path):
    binance.fetch_klines(
        ["AAAUSDT"], "2021-11", "2021-11", tmp_path, opener=archive, pause=0, log=None
    )
    for request in archive.requests:
        assert request.get_header("User-agent") == binance.USER_AGENT
        assert "@" not in request.full_url and "@" not in binance.USER_AGENT


def test_transient_failures_are_retried(archive, tmp_path):
    archive.fail_next = 2
    url = binance.kline_url("AAAUSDT", "2021-11")
    dest = binance.kline_path(tmp_path, "AAAUSDT", "2021-11")
    assert binance.fetch_file(url, dest, opener=archive, retries=3, backoff=0)
    assert binance.is_verified(dest)


def test_a_missing_file_is_not_retried(archive, tmp_path):
    url = binance.kline_url("AAAUSDT", "2030-01")
    with pytest.raises(FileNotFoundError):
        binance.fetch_file(url, tmp_path / "x.zip", opener=archive, retries=3, backoff=0)
    assert len(archive.requests) == 1


def test_a_checksum_mismatch_never_lands_under_the_final_name(archive, tmp_path):
    url = binance.kline_url("BBBUSDT", "2021-12")
    archive.corrupt.add(url)
    dest = binance.kline_path(tmp_path, "BBBUSDT", "2021-12")
    with pytest.raises(ValueError, match="checksum mismatch"):
        binance.fetch_file(url, dest, opener=archive, retries=2, backoff=0)
    assert not dest.exists() and not list(tmp_path.rglob("*.part"))


def test_the_disk_check_stops_before_downloading(archive, tmp_path):
    with pytest.raises(OSError, match="GB free"):
        binance.fetch_klines(
            ["AAAUSDT"], "2021-11", "2021-11", tmp_path, opener=archive, min_free_gb=1e9, log=None
        )
    assert archive.requests == []


@pytest.mark.parametrize("header", [False, True])
def test_read_kline_zip_with_and_without_a_header(tmp_path, header):
    path = make_zip(tmp_path / "X-1m-2021-10.zip", kline_rows(5), header=header)
    frame = binance.read_kline_zip(path)
    assert list(frame.columns) == binance.KLINE_COLUMNS[:-1]
    assert len(frame) == 5
    assert frame["open_time"].iloc[0] == T0 and frame["open_time"].dtype == np.int64
    assert frame["close"].dtype == np.float64
    assert np.all(np.diff(frame["open_time"]) == 60_000)


def test_read_kline_zip_converts_microseconds(tmp_path):
    lines = []
    for line in kline_rows(3):
        fields = line.split(",")
        fields[0] = str(int(fields[0]) * 1000)
        fields[6] = str(int(fields[6]) * 1000)
        lines.append(",".join(fields))
    frame = binance.read_kline_zip(make_zip(tmp_path / "X-1m-2025-01.zip", lines))
    assert frame["open_time"].iloc[0] == T0
    assert frame["close_time"].iloc[0] == T0 + 59_999


def test_read_kline_zip_drops_exact_duplicates_and_rejects_disorder(tmp_path):
    rows = kline_rows(4)
    frame = binance.read_kline_zip(make_zip(tmp_path / "a.zip", rows[:2] + [rows[1]] + rows[2:]))
    assert len(frame) == 4
    with pytest.raises(ValueError, match="strictly increasing"):
        binance.read_kline_zip(make_zip(tmp_path / "b.zip", [rows[1], rows[0]] + rows[2:]))


# --------------------------------------------------------------------------- bins
from rl_execution.replay import bins as binning  # noqa: E402
from rl_execution.replay.schema import frame_sha256, validate_bins  # noqa: E402


def forty_minutes(missing=()):
    """Two bins of hand-checkable minutes: close 100 + i, volume 1 + i, half bought."""
    i = np.arange(40)
    frame = pd.DataFrame(
        {
            "open_time": T0 + 60_000 * i,
            "close": 100.0 + i,
            "volume": 1.0 + i,
            "taker_buy_volume": 0.5 * (1.0 + i),
            "quote_volume": (1.0 + i) * (100.0 + i),
            "n_trades": i.astype(float),
            "missing": False,
        }
    )
    for m in missing:
        frame.loc[m, ["close", "volume", "taker_buy_volume", "quote_volume", "n_trades"]] = np.nan
        frame.loc[m, "missing"] = True
    return frame


def test_bins_aggregate_a_hand_computed_forty_minutes():
    b = binning.to_bins(forty_minutes(), "X")
    validate_bins(b)
    assert list(b["bin_of_day"]) == [0, 1]
    assert str(b["ts"].iloc[1]) == "2021-10-01 00:20:00+00:00"
    assert np.isnan(b["price"].iloc[0])  # nothing traded before the data starts
    assert b["price"].iloc[1] == 119.0  # the close of the minute that ends at 00:20
    assert b["ret"].iloc[1] == pytest.approx(np.log(139.0) - np.log(119.0))
    assert b["volume"].to_list() == [210.0, 610.0]
    assert b["taker_buy_volume"].to_list() == [105.0, 305.0]
    assert b["n_trades"].to_list() == [190, 590]


def test_a_missing_minute_is_counted_and_a_missing_close_blanks_the_price():
    b = binning.to_bins(forty_minutes(missing=[19, 25]), "X")
    assert b["n_missing"].to_list() == [1, 1]
    assert b["volume"].to_list() == [210.0 - 20.0, 610.0 - 26.0]
    assert np.isnan(b["ret"].iloc[0]) and np.isnan(b["price"].iloc[1])


def test_to_bins_rejects_an_incomplete_or_misaligned_grid():
    with pytest.raises(ValueError):
        binning.to_bins(forty_minutes().iloc[:30], "X")
    shifted = forty_minutes().assign(open_time=lambda f: f["open_time"] + 60_000)
    with pytest.raises(ValueError, match="bin boundary"):
        binning.to_bins(shifted, "X")


def one_month(path_root, symbol="AAAUSDT", month="2021-10", drop=(), duplicate=None, seed=1):
    """A full month of bars on disk; ``drop`` minutes are left out, one row duplicated."""
    days = 31
    lines = kline_rows(days * 1440, start_ms=binning._month_start_ms(month), seed=seed)
    keep = [line for k, line in enumerate(lines) if k not in set(drop)]
    if duplicate is not None:
        keep.insert(duplicate, keep[duplicate])
    from rl_execution.replay.sources.binance import kline_path

    return make_zip(kline_path(path_root, symbol, month), keep)


def test_minute_frame_marks_gaps_and_ignores_duplicated_rows(tmp_path):
    one_month(tmp_path, drop=range(500, 530), duplicate=10)
    minutes = binning.minute_frame(tmp_path, "AAAUSDT", "2021-10", "2021-10")
    assert len(minutes) == 31 * 1440
    assert int(minutes["missing"].sum()) == 30
    assert minutes["missing"].iloc[500] and not minutes["missing"].iloc[499]
    assert binning._gaps(minutes) == [{"start": "2021-10-01T08:20:00+00:00", "minutes": 30}]


def test_window_flags_drop_what_the_filters_say():
    # three days of synthetic bins, built directly
    n = 3 * 72
    bins = pd.DataFrame(
        {
            "symbol": "X",
            "ts": pd.date_range("2021-10-01", periods=n, freq="20min", tz="UTC"),
            "price": 100.0 + np.arange(n),
            "ret": 0.0,
            "volume": 10.0,
            "taker_buy_volume": 5.0,
            "quote_volume": 1000.0,
            "n_trades": 3,
            "n_missing": 0,
            "bin_of_day": np.arange(n) % 72,
        }
    )
    flags = binning.window_data_flags(bins)
    # 00:00 of day 1 has no bin before it (no flow signal yet); the rest all fit
    assert list(flags["t0"].dt.strftime("%d %H:%M")) == [
        "01 08:00", "01 16:00", "02 00:00", "02 08:00", "02 16:00", "03 00:00", "03 08:00",
        "03 16:00",
    ]  # fmt: skip
    assert flags["data_ok"].all()
    bins.loc[24 + 21, "price"] = np.nan  # the last decision price of the 08:00 window, day 1
    bins.loc[72 - 1, "n_missing"] = 3  # the bin before 00:00 of day 2
    bins.loc[72 + 24 + 5, "volume"] = 0.0  # inside the 08:00 window of day 2
    flags = binning.window_data_flags(bins)
    by_start = dict(zip(flags["t0"].dt.strftime("%d %H:%M"), flags.to_dict("records")))
    assert by_start["01 08:00"]["missing_price"] and not by_start["01 08:00"]["data_ok"]
    assert by_start["02 00:00"]["missing_minutes"]
    assert by_start["02 08:00"]["zero_volume"]
    assert by_start["01 16:00"]["data_ok"] and by_start["02 16:00"]["data_ok"]


def test_build_dataset_writes_the_table_manifest_and_quality_report(tmp_path):
    raw, out = tmp_path / "raw", tmp_path / "processed"
    one_month(raw, "AAAUSDT", drop=range(2000, 2004))
    one_month(raw, "BBBUSDT", seed=2)
    table = binning.build_dataset(raw, out, ["AAAUSDT", "BBBUSDT"], "2021-10", "2021-10", log=None)
    assert len(table) == 2 * 31 * 72
    assert table.groupby("symbol").size().to_dict() == {"AAAUSDT": 31 * 72, "BBBUSDT": 31 * 72}
    loaded = binning.load_bins(out)
    pd.testing.assert_frame_equal(loaded, table)
    manifest = json.loads((out / "manifest.json").read_text())
    assert manifest["n_bins"] == {"AAAUSDT": 2232, "BBBUSDT": 2232}
    assert [f["missing_minutes"] for f in manifest["raw_files"]] == [4, 0]
    assert manifest["bins_sha256"] == frame_sha256(loaded)
    report = (out / "QUALITY.md").read_text()
    assert "| AAAUSDT | 2021-10 | 4 |" in report
