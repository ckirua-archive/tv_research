"""Shared eval helpers — used by prepare.py and continuous_research."""

from __future__ import annotations

import os

import numpy as np

from scripts.research.eval_cache import features_for, load_split_bars
from tv_research.sim.engine import run_backtest
from tv_research.sim.inventory_engine import run_inventory_backtest
from tv_research.sim.metrics import evaluate_metrics

import strategy


def turnover_from_positions(positions: np.ndarray) -> float:
    pos = np.asarray(positions, dtype=np.float64)
    return float(np.sum(np.abs(np.diff(np.r_[0.0, pos]))))


def eval_directional(
    *,
    fee_bps: float,
    slippage_bps: float,
    composite_drawdown_weight: float,
) -> dict[str, float | int | str]:
    train_bars, eval_bars, interval = load_split_bars()
    params = strategy.STRATEGY_PARAMS

    train_features = features_for(train_bars, params)
    eval_features = features_for(eval_bars, params)
    train_signals = strategy.generate_signals(train_bars, train_features)
    eval_signals = strategy.generate_signals(eval_bars, eval_features)

    train_result = run_backtest(
        train_bars, train_signals, fee_bps=fee_bps, slippage_bps=slippage_bps
    )
    eval_result = run_backtest(
        eval_bars, eval_signals, fee_bps=fee_bps, slippage_bps=slippage_bps
    )
    train_m = evaluate_metrics(
        train_result, interval, composite_drawdown_weight=composite_drawdown_weight
    )
    eval_m = evaluate_metrics(
        eval_result, interval, composite_drawdown_weight=composite_drawdown_weight
    )
    return {
        "mode": "directional",
        "interval": interval,
        "sharpe": float(eval_m.sharpe),
        "composite": float(eval_m.composite),
        "calmar": float(eval_m.calmar),
        "max_drawdown": float(eval_m.max_drawdown),
        "total_return": float(eval_m.total_return),
        "turnover": turnover_from_positions(eval_result.positions),
        "train_sharpe": float(train_m.sharpe),
        "train_composite": float(train_m.composite),
        "eval_bars": int(eval_bars.n),
        "train_bars": int(train_bars.n),
    }


def eval_inventory(
    *,
    fee_bps: float,
    slippage_bps: float,
    composite_drawdown_weight: float,
    preset: str | None = None,
) -> dict[str, float | int | str]:
    train_bars, eval_bars, interval = load_split_bars()
    params = strategy.resolve_strategy_params(preset=preset)
    inv_params = strategy.resolve_inventory_params(preset=preset)

    train_features = features_for(train_bars, params)
    eval_features = features_for(eval_bars, params)
    train_targets = strategy.generate_inventory_targets(
        train_bars, train_features, inventory_params=inv_params
    )
    eval_targets = strategy.generate_inventory_targets(
        eval_bars, eval_features, inventory_params=inv_params
    )

    train_result = run_inventory_backtest(
        train_bars, train_targets, fee_bps=fee_bps, slippage_bps=slippage_bps
    )
    eval_result = run_inventory_backtest(
        eval_bars, eval_targets, fee_bps=fee_bps, slippage_bps=slippage_bps
    )
    train_m = evaluate_metrics(
        train_result, interval, composite_drawdown_weight=composite_drawdown_weight
    )
    eval_m = evaluate_metrics(
        eval_result, interval, composite_drawdown_weight=composite_drawdown_weight
    )
    label = preset or os.getenv("INVENTORY_PRESET", "default")
    return {
        "mode": "inventory",
        "preset": str(label),
        "interval": interval,
        "sharpe": float(eval_m.sharpe),
        "composite": float(eval_m.composite),
        "calmar": float(eval_m.calmar),
        "max_drawdown": float(eval_m.max_drawdown),
        "total_return": float(eval_m.total_return),
        "turnover": turnover_from_positions(eval_result.positions),
        "train_sharpe": float(train_m.sharpe),
        "train_composite": float(train_m.composite),
        "eval_bars": int(eval_bars.n),
        "train_bars": int(train_bars.n),
    }
