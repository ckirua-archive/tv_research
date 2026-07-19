"""Order-flow and volatility features from 1m OHLCV."""

from __future__ import annotations

import numpy as np


def ema(values: np.ndarray, span: int) -> np.ndarray:
    """Exponential moving average (span-style alpha)."""
    n = values.shape[0]
    out = np.empty(n, dtype=np.float64)
    if n == 0:
        return out
    alpha = 2.0 / (max(span, 1) + 1.0)
    out[0] = values[0]
    for i in range(1, n):
        out[i] = alpha * values[i] + (1.0 - alpha) * out[i - 1]
    return out


def compute_flow_vol(
    close: np.ndarray,
    volume: np.ndarray,
    taker_buy_ratio: np.ndarray,
    rangema: np.ndarray,
    *,
    vol_window: int = 20,
    flow_window: int = 10,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Returns (realized_vol, vol_ratio, flow_imbalance, flow_ema).

    - realized_vol: EMA of |log returns| — short-horizon vol
    - vol_ratio: rangema / close — ATR fraction for inventory skew scaling
    - flow_imbalance: taker_buy_ratio - 0.5
    - flow_ema: smoothed flow for quote direction
    """
    n = close.shape[0]
    safe_close = np.maximum(close, 1e-12)
    log_ret = np.empty(n, dtype=np.float64)
    log_ret[0] = 0.0
    np.log(safe_close[1:] / safe_close[:-1], out=log_ret[1:])

    realized_vol = ema(np.abs(log_ret), vol_window)
    vol_ratio = rangema / safe_close
    flow_imbalance = taker_buy_ratio - 0.5
    flow_ema = ema(flow_imbalance, flow_window)
    return realized_vol, vol_ratio, flow_imbalance, flow_ema
