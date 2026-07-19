"""
Probe inventory / market-making mode vs directional signals.

Usage:
  python probe_inventory.py
  python probe_inventory.py --sweep
"""

from __future__ import annotations

import os
import sys
import time
from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np


_REPO = Path(__file__).resolve().parents[2]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from scripts.paths import bootstrap  # noqa: E402

bootstrap()

from prepare import (  # noqa: E402
    COMPOSITE_DRAWDOWN_WEIGHT,
    EVAL_FRACTION,
    FEE_BPS,
    SLIPPAGE_BPS,
)
from tv_research.core.features import compute_features  # noqa: E402
from tv_research.data.loader import load_bars  # noqa: E402
from tv_research.sim.engine import run_backtest  # noqa: E402
from tv_research.sim.inventory_engine import run_inventory_backtest  # noqa: E402
from tv_research.sim.metrics import evaluate_metrics  # noqa: E402

import strategy  # noqa: E402

SWEEP: list[dict[str, float | bool]] = [
    {"name": "default", "max_inventory": 1.0, "quote_size": 0.25, "inventory_skew_gamma": 2.0},
    {"name": "tight_inv", "max_inventory": 0.5, "quote_size": 0.1, "inventory_skew_gamma": 3.0},
    {"name": "wide_inv", "max_inventory": 1.5, "quote_size": 0.35, "inventory_skew_gamma": 1.0},
    {"name": "flow_only", "use_ofif_quotes": False, "use_flow_quotes": True},
    {"name": "ofif_only", "use_ofif_quotes": True, "use_flow_quotes": False},
    {"name": "no_vol_widen", "use_vol_widen": False},
]


def _run_eval():
    symbol = os.getenv("KLINE_SYMBOL", "BTCUSDT")
    interval = os.getenv("KLINE_INTERVAL", "1m")
    lookback_days = int(os.getenv("KLINE_LOOKBACK_DAYS", "90"))
    end = datetime.now(UTC).replace(hour=0, minute=0, second=0, microsecond=0)
    start = end - timedelta(days=lookback_days)
    bars = load_bars(symbol, interval, start, end)
    _, eval_bars = bars.split(EVAL_FRACTION)
    params = strategy.STRATEGY_PARAMS
    features = compute_features(eval_bars, params)
    return eval_bars, features, interval


def _metrics(result, interval: str):
    return evaluate_metrics(
        result, interval, composite_drawdown_weight=COMPOSITE_DRAWDOWN_WEIGHT
    )


def main() -> None:
    sweep = "--sweep" in sys.argv
    t0 = time.perf_counter()
    eval_bars, features, interval = _run_eval()

    # Directional baseline (current engine)
    sig = strategy.generate_signals(eval_bars, features)
    dir_result = run_backtest(
        eval_bars, sig, fee_bps=FEE_BPS, slippage_bps=SLIPPAGE_BPS
    )
    dir_m = _metrics(dir_result, interval)

    print(f"eval_bars={eval_bars.n}  load+features={time.perf_counter() - t0:.2f}s\n")
    print(f"{'mode':<22} {'sharpe':>10} {'return':>10} {'max_dd':>10} {'trades~':>10}")
    print("-" * 66)
    print(
        f"{'directional':<22} {dir_m.sharpe:10.4f} {dir_m.total_return:10.4f} "
        f"{dir_m.max_drawdown:10.4f} {int(np.count_nonzero(np.diff(sig))):>10}"
    )

    configs = [dict(c) for c in SWEEP] if sweep else [{"name": "inventory_default"}]
    for cfg in configs:
        name = str(cfg.pop("name", "inv"))
        inv_params = {**strategy.INVENTORY_PARAMS, **cfg}
        targets = strategy.generate_inventory_targets(
            eval_bars, features, inventory_params=inv_params
        )
        inv_result = run_inventory_backtest(
            eval_bars, targets, fee_bps=FEE_BPS, slippage_bps=SLIPPAGE_BPS
        )
        inv_m = _metrics(inv_result, interval)
        turnover = float(np.sum(np.abs(np.diff(np.r_[0.0, inv_result.positions]))))
        print(
            f"{name:<22} {inv_m.sharpe:10.4f} {inv_m.total_return:10.4f} "
            f"{inv_m.max_drawdown:10.4f} {turnover:10.2f}"
        )


if __name__ == "__main__":
    main()
