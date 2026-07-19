"""Load Binance USDM Vision daily klines into ``Bars``.

Expected local tree under ``BINANCE_VISION_DATA_DIR``::

    futures/um/daily/klines/{SYMBOL}/{interval}/{SYMBOL}-{interval}-{YYYY-MM-DD}.parquet

Missing days are fetched from ``https://data.binance.vision`` (ZIP CSV) and
cached as parquet.
"""

from __future__ import annotations

import io
import os
import urllib.error
import urllib.request
import zipfile
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.csv as pacsv
import pyarrow.parquet as pq

from tv_research.core.bars import Bars

_VISION_BASE = "https://data.binance.vision/data"
_KLINE_COLS = [
    "open_time",
    "open",
    "high",
    "low",
    "close",
    "volume",
    "close_time",
    "quote_volume",
    "count",
    "taker_buy_volume",
    "taker_buy_quote_volume",
    "ignore",
]


def _data_dir() -> Path:
    raw = os.getenv("BINANCE_VISION_DATA_DIR")
    if not raw:
        raise RuntimeError(
            "Set BINANCE_VISION_DATA_DIR to a local Vision kline cache directory"
        )
    path = Path(raw).expanduser()
    path.mkdir(parents=True, exist_ok=True)
    return path


def _klines_dir(symbol: str, interval: str) -> Path:
    return (
        _data_dir()
        / "futures"
        / "um"
        / "daily"
        / "klines"
        / symbol.upper()
        / interval
    )


def _day_parquet(symbol: str, interval: str, day: date) -> Path:
    name = f"{symbol.upper()}-{interval}-{day.isoformat()}.parquet"
    return _klines_dir(symbol, interval) / name


def _vision_zip_url(symbol: str, interval: str, day: date) -> str:
    sym = symbol.upper()
    fname = f"{sym}-{interval}-{day.isoformat()}.zip"
    return (
        f"{_VISION_BASE}/futures/um/daily/klines/{sym}/{interval}/{fname}"
    )


def _as_utc_date(dt: datetime) -> date:
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=UTC)
    return dt.astimezone(UTC).date()


def _iter_days(start: datetime, end: datetime) -> list[date]:
    d0 = _as_utc_date(start)
    d1 = _as_utc_date(end)
    if d1 < d0:
        return []
    days: list[date] = []
    cur = d0
    while cur <= d1:
        days.append(cur)
        cur += timedelta(days=1)
    return days


def _csv_bytes_to_table(raw: bytes) -> pa.Table:
    # Vision CSVs are usually headerless; newer dumps may include a header row.
    first = raw.split(b"\n", 1)[0].decode("utf-8", errors="replace").strip().lower()
    has_header = "open_time" in first and not first[0].isdigit()

    if has_header:
        table = pacsv.read_csv(io.BytesIO(raw))
        rename = {
            "taker_buy_base_asset_volume": "taker_buy_volume",
            "quote_asset_volume": "quote_volume",
            "number_of_trades": "count",
        }
        table = table.rename_columns(
            [rename.get(c, c) for c in table.column_names]
        )
    else:
        read_opts = pacsv.ReadOptions(column_names=_KLINE_COLS)
        table = pacsv.read_csv(io.BytesIO(raw), read_options=read_opts)

    needed = [
        "open_time",
        "open",
        "high",
        "low",
        "close",
        "volume",
        "taker_buy_volume",
    ]
    missing = [c for c in needed if c not in table.column_names]
    if missing:
        raise RuntimeError(f"Vision CSV missing columns {missing}")
    out = table.select(needed)
    # Cast to stable dtypes.
    arrays = []
    for name, dtype in (
        ("open_time", pa.int64()),
        ("open", pa.float64()),
        ("high", pa.float64()),
        ("low", pa.float64()),
        ("close", pa.float64()),
        ("volume", pa.float64()),
        ("taker_buy_volume", pa.float64()),
    ):
        arrays.append(out.column(name).cast(dtype))
    return pa.table(
        {
            "open_time": arrays[0],
            "open": arrays[1],
            "high": arrays[2],
            "low": arrays[3],
            "close": arrays[4],
            "volume": arrays[5],
            "taker_buy_volume": arrays[6],
        }
    )


def _download_day(symbol: str, interval: str, day: date) -> Path | None:
    """Download one day ZIP → parquet. Returns None if Vision has no file (404)."""
    url = _vision_zip_url(symbol, interval, day)
    out = _day_parquet(symbol, interval, day)
    out.parent.mkdir(parents=True, exist_ok=True)
    try:
        with urllib.request.urlopen(url, timeout=60) as resp:
            payload = resp.read()
    except urllib.error.HTTPError as exc:
        if exc.code == 404:
            return None
        raise RuntimeError(f"Vision download failed ({exc.code}): {url}") from exc
    except urllib.error.URLError as exc:
        raise RuntimeError(f"Vision download failed: {url}") from exc

    with zipfile.ZipFile(io.BytesIO(payload)) as zf:
        names = [n for n in zf.namelist() if n.endswith(".csv")]
        if not names:
            raise RuntimeError(f"no CSV inside Vision zip: {url}")
        table = _csv_bytes_to_table(zf.read(names[0]))

    keep = table.select(
        ["open_time", "open", "high", "low", "close", "volume", "taker_buy_volume"]
    )
    pq.write_table(keep, out, compression="zstd")
    return out


def ensure_bars(
    symbol: str,
    interval: str,
    start: datetime,
    end: datetime,
) -> list[Path]:
    """Ensure daily parquet files exist for ``[start, end]`` (inclusive by day).

    Returns paths that exist after the pass (skips days Vision does not publish).
    """
    paths: list[Path] = []
    for day in _iter_days(start, end):
        path = _day_parquet(symbol, interval, day)
        if path.exists():
            paths.append(path)
            continue
        fetched = _download_day(symbol, interval, day)
        if fetched is not None:
            paths.append(fetched)
    return paths


def _table_to_bars(table: pa.Table) -> Bars:
    if table.num_rows == 0:
        return Bars.empty()
    open_time = np.asarray(table.column("open_time"), dtype=np.int64)
    # Some Vision dumps use microseconds; normalize to ms.
    if open_time.size and int(open_time[0]) > 10_000_000_000_000:
        open_time = open_time // 1000
    order = np.argsort(open_time, kind="mergesort")
    open_time = open_time[order]
    _, uniq = np.unique(open_time, return_index=True)
    open_time = open_time[uniq]

    def col(name: str) -> np.ndarray:
        arr = np.asarray(table.column(name), dtype=np.float64)[order][uniq]
        return arr

    return Bars(
        open_time_ms=open_time,
        open=col("open"),
        high=col("high"),
        low=col("low"),
        close=col("close"),
        volume=col("volume"),
        taker_buy_volume=col("taker_buy_volume"),
    )


def _read_day(path: Path) -> pa.Table:
    table = pq.read_table(path)
    rename = {}
    names = set(table.column_names)
    if "open_time_ms" in names and "open_time" not in names:
        rename["open_time_ms"] = "open_time"
    if "taker_buy_base_asset_volume" in names and "taker_buy_volume" not in names:
        rename["taker_buy_base_asset_volume"] = "taker_buy_volume"
    if rename:
        table = table.rename_columns(
            [rename.get(c, c) for c in table.column_names]
        )
    needed = [
        "open_time",
        "open",
        "high",
        "low",
        "close",
        "volume",
        "taker_buy_volume",
    ]
    missing = [c for c in needed if c not in table.column_names]
    if missing:
        raise RuntimeError(f"{path}: missing columns {missing}")
    return table.select(needed)


def load_bars(
    symbol: str,
    interval: str,
    start: datetime,
    end: datetime,
) -> Bars:
    """Ensure then load klines in ``[start, end)`` as ``Bars``."""
    ensure_bars(symbol, interval, start, end)
    if start.tzinfo is None:
        start = start.replace(tzinfo=UTC)
    if end.tzinfo is None:
        end = end.replace(tzinfo=UTC)
    start_ms = int(start.astimezone(UTC).timestamp() * 1000)
    end_ms = int(end.astimezone(UTC).timestamp() * 1000)

    tables: list[pa.Table] = []
    for day in _iter_days(start, end):
        path = _day_parquet(symbol, interval, day)
        if not path.exists():
            continue
        tables.append(_read_day(path))
    if not tables:
        return Bars.empty()

    combined = pa.concat_tables(tables)
    ot = combined.column("open_time")
    # Filter to [start_ms, end_ms)
    mask = pa.compute.and_(
        pa.compute.greater_equal(ot, start_ms),
        pa.compute.less(ot, end_ms),
    )
    # Handle µs timestamps in filter if needed
    sample = int(ot[0].as_py()) if combined.num_rows else 0
    if sample > 10_000_000_000_000:
        mask = pa.compute.and_(
            pa.compute.greater_equal(ot, start_ms * 1000),
            pa.compute.less(ot, end_ms * 1000),
        )
    filtered = combined.filter(mask)
    return _table_to_bars(filtered)
