"""OFIF — Cython-accelerated zone tracker."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from tv_research.indicators._ofif import compute_ofif_arrays


@dataclass(frozen=True, slots=True)
class OfifColumns:
    top_active: np.ndarray
    bottom_active: np.ndarray
    nearest_top_top: np.ndarray
    nearest_top_bottom: np.ndarray
    nearest_bottom_top: np.ndarray
    nearest_bottom_bottom: np.ndarray
    touch_top: np.ndarray
    touch_bottom: np.ndarray


def compute_ofif(
    open_: np.ndarray,
    high: np.ndarray,
    low: np.ndarray,
    close: np.ndarray,
    *,
    max_zones: int = 50,
) -> OfifColumns:
    arrays = compute_ofif_arrays(
        np.ascontiguousarray(open_, dtype=np.float64),
        np.ascontiguousarray(high, dtype=np.float64),
        np.ascontiguousarray(low, dtype=np.float64),
        np.ascontiguousarray(close, dtype=np.float64),
        max_zones,
    )
    return OfifColumns(*arrays)
