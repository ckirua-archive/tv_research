"""Shared setup for tv_research Jupyter notebooks."""

from __future__ import annotations

import os
import sys
from datetime import UTC, datetime, timedelta
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
PYTHON_SRC = ROOT / "python" / "src"
for path in (PYTHON_SRC, ROOT):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

load_dotenv(os.path.expanduser("~/.env"))

DEFAULT_SYMBOL = os.getenv("KLINE_SYMBOL", "BTCUSDT")
DEFAULT_INTERVAL = os.getenv("KLINE_INTERVAL", "1m")


def ensure_data_dir() -> str:
    data_dir = os.getenv("BINANCE_VISION_DATA_DIR")
    if not data_dir:
        raise RuntimeError(
            "Set BINANCE_VISION_DATA_DIR in ~/.env (see docs/OPERATIONS.md)"
        )
    return data_dir


def load_sample_bars(
    *,
    lookback_days: int = 7,
    symbol: str | None = None,
    interval: str | None = None,
):
    """Load a short window for interactive work (default 7 days)."""
    from tv_research.data.loader import load_bars

    ensure_data_dir()
    symbol = symbol or DEFAULT_SYMBOL
    interval = interval or DEFAULT_INTERVAL
    end = datetime.now(UTC).replace(hour=0, minute=0, second=0, microsecond=0)
    start = end - timedelta(days=lookback_days)
    bars = load_bars(symbol, interval, start, end)
    if bars.n == 0:
        raise RuntimeError(f"no bars for {symbol} {interval}; check data dir")
    return bars


def load_full_bars(
    *,
    lookback_days: int = 90,
    symbol: str | None = None,
    interval: str | None = None,
):
    """Load the same window as prepare.py (default 90 days)."""
    return load_sample_bars(
        lookback_days=lookback_days, symbol=symbol, interval=interval
    )


def bars_to_display(bars, n: int = 5) -> str:
    """Text table for notebook output without pandas."""
    lines = ["open_time_ms      open      high       low     close"]
    for i in range(min(n, bars.n)):
        lines.append(
            f"{bars.open_time_ms[i]:14d} "
            f"{bars.open[i]:9.2f} {bars.high[i]:9.2f} "
            f"{bars.low[i]:9.2f} {bars.close[i]:9.2f}"
        )
    return "\n".join(lines)
