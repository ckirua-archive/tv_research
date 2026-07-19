"""KCBands signal hook — numpy only."""

from __future__ import annotations

import numpy as np

KC_SIGNAL_MODES: tuple[str, ...] = ("tbd", "band_proximity")


def kc_signal_strength(
    close: np.ndarray,
    ma: np.ndarray,
    rangema: np.ndarray,
    *,
    x: float = 1.0,
    mode: str = "tbd",
) -> np.ndarray:
    if mode not in KC_SIGNAL_MODES:
        raise ValueError(f"unsupported kc_signal mode: {mode}")

    distance = np.abs(close - ma)
    floor = np.maximum(rangema * x * 1e-6, 1e-12)
    np.maximum(distance, floor, out=distance)
    return rangema / distance


def kc_signal_gate(strength: np.ndarray, *, min_strength: float = 1.0) -> np.ndarray:
    return strength >= min_strength


def kc_band_ratio(close: np.ndarray, ma: np.ndarray, rangema: np.ndarray) -> np.ndarray:
    out = np.empty(close.shape[0], dtype=np.float64)
    safe = np.maximum(rangema, 1e-12)
    np.divide(close - ma, safe, out=out, where=safe > 0)
    out[safe <= 0] = np.nan
    return out
