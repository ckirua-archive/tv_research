"""
Immutable backtest harness for autoresearch experiments.

Env:
  STRATEGY_MODE=inventory|directional   (default: inventory)
  INVENTORY_PRESET=htf_ofif|signal_farm|low_gate   (inventory only)
  PRIMARY_METRIC=sharpe|composite|total_return     (directional primary line)
"""

from __future__ import annotations

import importlib
import os
import time

from scripts.paths import bootstrap

bootstrap()

from scripts.research.eval import eval_directional, eval_inventory  # noqa: E402
from scripts.research.harness_const import (  # noqa: E402
    COMPOSITE_DRAWDOWN_WEIGHT,
    EVAL_FRACTION,
    FEE_BPS,
    MAX_BACKTEST_SECONDS,
    SLIPPAGE_BPS,
)
from scripts.research.ranking import rank_value  # noqa: E402

import strategy  # noqa: E402

PRIMARY_METRIC = os.getenv("PRIMARY_METRIC", "sharpe")


def strategy_mode() -> str:
    return os.getenv("STRATEGY_MODE", "inventory").strip().lower()


def run_eval(*, reload_strategy: bool = False) -> dict[str, float | int | str]:
    """Run train+eval backtest for current strategy.py (OOS metrics on eval slice)."""
    if reload_strategy:
        importlib.reload(strategy)
    mode = strategy_mode()
    kw = dict(
        fee_bps=FEE_BPS,
        slippage_bps=SLIPPAGE_BPS,
        composite_drawdown_weight=COMPOSITE_DRAWDOWN_WEIGHT,
    )
    if mode == "inventory":
        preset = os.getenv("INVENTORY_PRESET") or None
        return eval_inventory(**kw, preset=preset)
    if mode != "directional":
        raise ValueError(f"unknown STRATEGY_MODE: {mode}")
    return eval_directional(**kw)


def main() -> None:
    started = time.perf_counter()

    metrics = run_eval()
    elapsed = time.perf_counter() - started
    if elapsed > MAX_BACKTEST_SECONDS:
        raise RuntimeError(
            f"backtest exceeded MAX_BACKTEST_SECONDS={MAX_BACKTEST_SECONDS}"
        )

    primary_key = PRIMARY_METRIC if PRIMARY_METRIC in metrics else "sharpe"
    primary = float(metrics[primary_key])  # type: ignore[arg-type]
    score = rank_value(
        sharpe=float(metrics["sharpe"]),
        total_return=float(metrics["total_return"]),
        turnover=float(metrics["turnover"]),
        max_drawdown=float(metrics["max_drawdown"]),
    )

    print("---")
    print(f"engine:           cython")
    print(f"strategy_mode:    {metrics['mode']}")
    if metrics["mode"] == "inventory":
        print(f"inventory_preset: {metrics.get('preset', 'default')}")
    print(f"metric:           {PRIMARY_METRIC}")
    print(f"primary:          {primary:.6f}")
    print(f"sharpe:           {metrics['sharpe']:.6f}")
    print(f"composite:        {metrics['composite']:.6f}")
    print(f"calmar:           {metrics['calmar']:.6f}")
    print(f"max_drawdown:     {metrics['max_drawdown']:.6f}")
    print(f"total_return:     {metrics['total_return']:.6f}")
    print(f"turnover:         {metrics['turnover']:.2f}")
    print(f"research_score:   {score:.6f}")
    print(f"train_sharpe:     {metrics['train_sharpe']:.6f}")
    print(f"train_composite:  {metrics['train_composite']:.6f}")
    print(f"eval_bars:        {metrics['eval_bars']}")
    print(f"train_bars:       {metrics['train_bars']}")
    print(f"backtest_seconds: {elapsed:.3f}")


if __name__ == "__main__":
    main()
