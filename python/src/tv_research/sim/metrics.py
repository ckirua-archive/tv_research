"""Backtest metrics from numpy arrays."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from tv_research.sim.engine import BacktestResult

_INTERVAL_BARS_PER_YEAR: dict[str, int] = {
    "1m": 525_600,
    "3m": 175_200,
    "5m": 105_120,
    "15m": 35_040,
    "30m": 17_520,
    "1h": 8_760,
    "2h": 4_380,
    "4h": 2_190,
    "6h": 1_460,
    "8h": 1_095,
    "12h": 730,
    "1d": 365,
    "3d": 122,
    "1w": 52,
    "1mo": 12,
}


@dataclass(frozen=True, slots=True)
class MetricResult:
    sharpe: float
    composite: float
    calmar: float
    max_drawdown: float
    total_return: float


def bars_per_year(interval: str) -> int:
    if interval not in _INTERVAL_BARS_PER_YEAR:
        raise ValueError(f"unsupported interval: {interval}")
    return _INTERVAL_BARS_PER_YEAR[interval]


def max_drawdown(equity: np.ndarray) -> float:
    if equity.size == 0:
        return 0.0
    running_max = np.maximum.accumulate(equity)
    drawdown = equity / running_max - 1.0
    return float(drawdown.min())


def evaluate_metrics(
    result: BacktestResult,
    interval: str,
    *,
    composite_drawdown_weight: float = 0.5,
) -> MetricResult:
    returns = result.bar_returns
    if returns.size == 0:
        return MetricResult(0.0, 0.0, 0.0, 0.0, 0.0)

    std = float(returns.std(ddof=0))
    mean = float(returns.mean())
    annual_factor = np.sqrt(bars_per_year(interval))
    sharpe = 0.0 if std == 0.0 else (mean / std) * annual_factor

    total_return = float(result.equity[-1] - 1.0)
    drawdown = max_drawdown(result.equity)
    calmar = 0.0 if drawdown == 0.0 else total_return / abs(drawdown)
    composite = sharpe + composite_drawdown_weight * drawdown

    return MetricResult(
        sharpe=sharpe,
        composite=composite,
        calmar=calmar,
        max_drawdown=drawdown,
        total_return=total_return,
    )
