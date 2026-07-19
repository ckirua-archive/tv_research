"""ATR and EMA — Cython implementations."""

from __future__ import annotations

import numpy as np

from tv_research.indicators._atr import atr as _atr
from tv_research.indicators._atr import rolling_mean as _rolling_mean
from tv_research.indicators._atr import span_ema as _span_ema
from tv_research.indicators._atr import true_range as _true_range
from tv_research.indicators._atr import wilder_ema as _wilder_ema


def _f64(arr: np.ndarray) -> np.ndarray:
    return np.ascontiguousarray(arr, dtype=np.float64)


def true_range(high: np.ndarray, low: np.ndarray, close: np.ndarray) -> np.ndarray:
    return _true_range(_f64(high), _f64(low), _f64(close))


def wilder_ema(values: np.ndarray, period: int) -> np.ndarray:
    return _wilder_ema(_f64(values), period)


def span_ema(values: np.ndarray, span: int) -> np.ndarray:
    return _span_ema(_f64(values), span)


def atr(high: np.ndarray, low: np.ndarray, close: np.ndarray, period: int) -> np.ndarray:
    return _atr(_f64(high), _f64(low), _f64(close), period)


def rolling_mean(values: np.ndarray, window: int) -> np.ndarray:
    return _rolling_mean(_f64(values), window)
