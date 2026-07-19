"""KCBands on numpy arrays."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np

from tv_research.indicators.atr import atr, rolling_mean, span_ema, true_range

BandsStyle = Literal["atr", "tr", "range"]
KC_MULTIPLIERS: tuple[float, ...] = (2.0, 3.0, 5.0, 7.0, 10.0)


@dataclass(frozen=True, slots=True)
class KcBands:
    ma: np.ndarray
    rangema: np.ndarray
    upper: tuple[np.ndarray, ...]
    lower: tuple[np.ndarray, ...]


def compute_kcbands(
    high: np.ndarray,
    low: np.ndarray,
    close: np.ndarray,
    *,
    length: int = 20,
    use_ema: bool = True,
    bands_style: BandsStyle = "atr",
    atrlength: int = 10,
    multipliers: tuple[float, ...] = KC_MULTIPLIERS,
    source: np.ndarray | None = None,
) -> KcBands:
    src = close if source is None else source
    ma = span_ema(src, length) if use_ema else rolling_mean(src, length)

    if bands_style == "tr":
        rangema = true_range(high, low, close)
    elif bands_style == "atr":
        rangema = atr(high, low, close, atrlength)
    else:
        rangema = span_ema(high - low, length)

    upper = tuple(ma + rangema * m for m in multipliers)
    lower = tuple(ma - rangema * m for m in multipliers)
    return KcBands(ma=ma, rangema=rangema, upper=upper, lower=lower)
