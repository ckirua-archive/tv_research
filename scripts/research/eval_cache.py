"""Shared bars + features cache for inventory sweeps / discovery.

Inventory-only overrides reuse one ``Features`` object; strategy-param changes
(OFIF / VP / MTF) recompute features.
"""

from __future__ import annotations

import os
from datetime import UTC, datetime, timedelta
from typing import Any

from scripts.research.harness_const import EVAL_FRACTION
from tv_research.core.bars import Bars
from tv_research.core.features import Features, compute_features
from tv_research.data.loader import load_bars

# Process-local caches (also filled by pool initializers).
_BARS_CACHE: dict[tuple[str, str, int, float], tuple[Bars, Bars, str]] = {}
_FEAT_CACHE: dict[tuple[int, str], Features] = {}

# Worker-state set by ProcessPoolExecutor initializer.
_WORKER_EVAL_BARS: Bars | None = None
_WORKER_INTERVAL: str | None = None
_WORKER_FEATURES: Features | None = None
_WORKER_STRAT_FP: str | None = None


def strategy_params_fingerprint(params: dict[str, Any]) -> str:
    """Stable key for feature-affecting strategy params."""
    items = sorted((str(k), repr(params[k])) for k in params)
    return "|".join(f"{k}={v}" for k, v in items)


def load_split_bars(
    *,
    symbol: str | None = None,
    interval: str | None = None,
    lookback_days: int | None = None,
    eval_fraction: float = EVAL_FRACTION,
) -> tuple[Bars, Bars, str]:
    """Load Vision klines once and split into train / eval."""
    symbol = symbol or os.getenv("KLINE_SYMBOL", "BTCUSDT")
    interval = interval or os.getenv("KLINE_INTERVAL", "1m")
    lookback_days = (
        lookback_days
        if lookback_days is not None
        else int(os.getenv("KLINE_LOOKBACK_DAYS", "90"))
    )
    key = (symbol, interval, lookback_days, float(eval_fraction))
    cached = _BARS_CACHE.get(key)
    if cached is not None:
        return cached

    end = datetime.now(UTC).replace(hour=0, minute=0, second=0, microsecond=0)
    start = end - timedelta(days=lookback_days)
    bars = load_bars(symbol, interval, start, end)
    train_bars, eval_bars = bars.split(eval_fraction)
    out = (train_bars, eval_bars, interval)
    _BARS_CACHE[key] = out
    return out


def features_for(bars: Bars, strategy_params: dict[str, Any]) -> Features:
    """Compute features, caching by id(bars) + strategy-param fingerprint."""
    fp = strategy_params_fingerprint(strategy_params)
    key = (id(bars), fp)
    hit = _FEAT_CACHE.get(key)
    if hit is not None:
        return hit
    feats = compute_features(bars, strategy_params)
    _FEAT_CACHE[key] = feats
    return feats


def clear_caches() -> None:
    _BARS_CACHE.clear()
    _FEAT_CACHE.clear()


def init_inventory_worker(
    *,
    strategy_params: dict[str, Any] | None = None,
) -> None:
    """Pool initializer: load eval bars (+ features if strategy params fixed)."""
    global _WORKER_EVAL_BARS, _WORKER_INTERVAL, _WORKER_FEATURES, _WORKER_STRAT_FP
    from scripts.paths import bootstrap

    bootstrap()
    import strategy as strat

    _, eval_bars, interval = load_split_bars()
    _WORKER_EVAL_BARS = eval_bars
    _WORKER_INTERVAL = interval
    if strategy_params is None:
        strategy_params = dict(strat.STRATEGY_PARAMS)
    _WORKER_FEATURES = features_for(eval_bars, strategy_params)
    _WORKER_STRAT_FP = strategy_params_fingerprint(strategy_params)


def worker_eval_context() -> tuple[Bars, str, Features | None, str | None]:
    if _WORKER_EVAL_BARS is None or _WORKER_INTERVAL is None:
        _, eval_bars, interval = load_split_bars()
        return eval_bars, interval, None, None
    return (
        _WORKER_EVAL_BARS,
        _WORKER_INTERVAL,
        _WORKER_FEATURES,
        _WORKER_STRAT_FP,
    )
