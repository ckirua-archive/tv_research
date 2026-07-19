"""
Cross-interval comparison for OFIF + KCBands baseline.

Runs prepare.py logic across multiple kline intervals and appends to
results_intervals.tsv. Not part of the per-commit autoresearch edit loop.
"""

from __future__ import annotations

import os
import sys
import time
from datetime import UTC, datetime, timedelta
from pathlib import Path



_REPO = Path(__file__).resolve().parents[2]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from scripts.paths import RESULTS_INTERVALS, bootstrap  # noqa: E402

bootstrap()

from prepare import (  # noqa: E402
    COMPOSITE_DRAWDOWN_WEIGHT,
    EVAL_FRACTION,
    FEE_BPS,
    PRIMARY_METRIC,
    SLIPPAGE_BPS,
    _metric_value,
)
from tv_research.core.features import compute_features  # noqa: E402
from tv_research.data.loader import load_bars  # noqa: E402
from tv_research.sim.engine import run_backtest  # noqa: E402
from tv_research.sim.metrics import evaluate_metrics  # noqa: E402

import strategy  # noqa: E402

INTERVALS: tuple[str, ...] = ("1m", "5m", "15m", "1h")
RESULTS_PATH = RESULTS_INTERVALS
HEADER = (
    "interval\tmetric\tprimary\tsharpe\tcomposite\tmax_drawdown\t"
    "total_return\teval_bars\tbacktest_seconds\n"
)


def _run_interval(symbol: str, interval: str, lookback_days: int) -> dict[str, float | int | str]:
    started = time.perf_counter()
    end = datetime.now(UTC).replace(hour=0, minute=0, second=0, microsecond=0)
    start = end - timedelta(days=lookback_days)

    bars = load_bars(symbol, interval, start, end)
    if bars.n == 0:
        raise RuntimeError(f"no bars for {interval}")

    _, eval_bars = bars.split(EVAL_FRACTION)
    params = strategy.STRATEGY_PARAMS

    eval_features = compute_features(eval_bars, params)
    eval_signals = strategy.generate_signals(eval_bars, eval_features)
    eval_result = run_backtest(
        eval_bars,
        eval_signals,
        fee_bps=FEE_BPS,
        slippage_bps=SLIPPAGE_BPS,
    )
    eval_metrics = evaluate_metrics(
        eval_result,
        interval,
        composite_drawdown_weight=COMPOSITE_DRAWDOWN_WEIGHT,
    )
    elapsed = time.perf_counter() - started

    return {
        "interval": interval,
        "metric": PRIMARY_METRIC,
        "primary": _metric_value(eval_metrics, PRIMARY_METRIC),
        "sharpe": eval_metrics.sharpe,
        "composite": eval_metrics.composite,
        "max_drawdown": eval_metrics.max_drawdown,
        "total_return": eval_metrics.total_return,
        "eval_bars": eval_bars.n,
        "backtest_seconds": round(elapsed, 1),
    }


def main() -> None:
    symbol = os.getenv("KLINE_SYMBOL", "BTCUSDT")
    lookback_days = int(os.getenv("KLINE_LOOKBACK_DAYS", "90"))

    if not RESULTS_PATH.exists():
        RESULTS_PATH.write_text(HEADER, encoding="utf-8")

    for interval in INTERVALS:
        row = _run_interval(symbol, interval, lookback_days)
        line = (
            f"{row['interval']}\t{row['metric']}\t{row['primary']:.6f}\t"
            f"{row['sharpe']:.6f}\t{row['composite']:.6f}\t"
            f"{row['max_drawdown']:.6f}\t{row['total_return']:.6f}\t"
            f"{row['eval_bars']}\t{row['backtest_seconds']}\n"
        )
        with RESULTS_PATH.open("a", encoding="utf-8") as fh:
            fh.write(line)
        print(line, end="")


if __name__ == "__main__":
    main()
