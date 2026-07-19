"""Unit tests for Vision kline loader (fixture parquet, no network)."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from tv_research.core.bars import Bars
from tv_research.data import loader as loader_mod


@pytest.fixture()
def vision_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv("BINANCE_VISION_DATA_DIR", str(tmp_path))
    return tmp_path


def _write_day(vision_dir: Path, day: str, n: int = 3, start_ms: int = 1_700_000_000_000) -> Path:
    out_dir = vision_dir / "futures" / "um" / "daily" / "klines" / "BTCUSDT" / "1m"
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"BTCUSDT-1m-{day}.parquet"
    times = np.arange(n, dtype=np.int64) * 60_000 + start_ms
    table = pa.table(
        {
            "open_time": times,
            "open": np.linspace(100.0, 101.0, n),
            "high": np.linspace(101.0, 102.0, n),
            "low": np.linspace(99.0, 100.0, n),
            "close": np.linspace(100.5, 101.5, n),
            "volume": np.ones(n),
            "taker_buy_volume": np.full(n, 0.4),
        }
    )
    pq.write_table(table, path)
    return path


def test_load_bars_from_fixture(vision_dir: Path) -> None:
    _write_day(vision_dir, "2024-01-01", n=5, start_ms=1_704_067_200_000)
    start = datetime(2024, 1, 1, tzinfo=UTC)
    end = datetime(2024, 1, 2, tzinfo=UTC)
    # Avoid network: ensure_bars should find existing parquet.
    bars = loader_mod.load_bars("BTCUSDT", "1m", start, end)
    assert isinstance(bars, Bars)
    assert bars.n == 5
    assert bars.open_time_ms.dtype == np.int64
    assert bars.close.shape == (5,)
    assert float(bars.taker_buy_volume[0]) == pytest.approx(0.4)


def test_load_bars_empty_range(vision_dir: Path) -> None:
    start = datetime(2020, 1, 1, tzinfo=UTC)
    end = datetime(2020, 1, 2, tzinfo=UTC)

    def _no_download(*_a, **_k):
        return None

    monkey_download = _no_download
    orig = loader_mod._download_day
    loader_mod._download_day = monkey_download  # type: ignore[assignment]
    try:
        bars = loader_mod.load_bars("BTCUSDT", "1m", start, end)
    finally:
        loader_mod._download_day = orig  # type: ignore[assignment]
    assert bars.n == 0
