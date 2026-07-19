"""Backtest engine — Cython core."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from tv_research.core.bars import Bars
from tv_research.sim._engine import run_backtest_arrays


@dataclass(frozen=True, slots=True)
class BacktestResult:
    bar_returns: np.ndarray
    equity: np.ndarray
    positions: np.ndarray


def run_backtest(
    bars: Bars,
    signals: np.ndarray,
    *,
    fee_bps: float = 4.0,
    slippage_bps: float = 0.0,
) -> BacktestResult:
    n = bars.n
    sig = np.ascontiguousarray(signals, dtype=np.int8)
    if sig.shape[0] != n:
        raise ValueError(f"signals length {sig.shape[0]} != bars {n}")

    bar_return, equity, desired = run_backtest_arrays(
        np.ascontiguousarray(bars.open, dtype=np.float64),
        np.ascontiguousarray(bars.close, dtype=np.float64),
        sig,
        fee_bps,
        slippage_bps,
    )
    return BacktestResult(
        bar_returns=bar_return,
        equity=equity,
        positions=desired,
    )
