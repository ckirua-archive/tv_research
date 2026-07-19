"""CLI helpers for ``tv_research``."""

from __future__ import annotations

import argparse
import os
from datetime import UTC, datetime, timedelta

from dotenv import load_dotenv

from tv_research.data.loader import ensure_bars, load_bars


def main() -> None:
    load_dotenv(os.path.expanduser("~/.env"))
    parser = argparse.ArgumentParser(description="tv_research data helpers")
    parser.add_argument("--symbol", default=os.getenv("KLINE_SYMBOL", "BTCUSDT"))
    parser.add_argument("--interval", default=os.getenv("KLINE_INTERVAL", "1m"))
    parser.add_argument(
        "--lookback-days",
        type=int,
        default=int(os.getenv("KLINE_LOOKBACK_DAYS", "90")),
    )
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("ensure", help="Download missing Vision kline parquet files")
    sub.add_parser("info", help="Print loaded bar count and date range")
    args = parser.parse_args()

    end = datetime.now(UTC).replace(hour=0, minute=0, second=0, microsecond=0)
    start = end - timedelta(days=args.lookback_days)

    if args.command == "ensure":
        paths = ensure_bars(args.symbol, args.interval, start, end)
        print(f"ensured {len(paths)} daily files for {args.symbol} {args.interval}")
        return

    if args.command == "info":
        bars = load_bars(args.symbol, args.interval, start, end)
        print(f"bars: {bars.n}")
        if bars.n:
            print(f"from: {bars.open_time_ms[0]}")
            print(f"to:   {bars.open_time_ms[-1]}")


if __name__ == "__main__":
    main()
