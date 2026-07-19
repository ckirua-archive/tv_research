"""Fractional inventory backtest engine."""

from __future__ import annotations

import numpy as np

from tv_research.core.bars import Bars
from tv_research.sim._inventory_engine import run_inventory_backtest_arrays
from tv_research.sim.engine import BacktestResult


def run_inventory_backtest(
    bars: Bars,
    targets: np.ndarray,
    *,
    fee_bps: float = 4.0,
    slippage_bps: float = 0.0,
) -> BacktestResult:
    """Backtest continuous inventory targets in [-max, +max] units."""
    n = bars.n
    tgt = np.ascontiguousarray(targets, dtype=np.float64)
    if tgt.shape[0] != n:
        raise ValueError(f"targets length {tgt.shape[0]} != bars {n}")

    bar_return, equity, inventory = run_inventory_backtest_arrays(
        np.ascontiguousarray(bars.open, dtype=np.float64),
        np.ascontiguousarray(bars.close, dtype=np.float64),
        tgt,
        fee_bps,
        slippage_bps,
    )
    return BacktestResult(
        bar_returns=bar_return,
        equity=equity,
        positions=inventory,
    )
