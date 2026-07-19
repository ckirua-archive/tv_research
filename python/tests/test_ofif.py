"""OFIF tests on numpy arrays."""

from __future__ import annotations

import numpy as np

from tv_research.indicators.ofif import compute_ofif


def _ohlc(rows: list[tuple[float, float, float, float]]) -> tuple[
    np.ndarray, np.ndarray, np.ndarray, np.ndarray
]:
    open_ = np.array([r[0] for r in rows], dtype=np.float64)
    high = np.array([r[1] for r in rows], dtype=np.float64)
    low = np.array([r[2] for r in rows], dtype=np.float64)
    close = np.array([r[3] for r in rows], dtype=np.float64)
    return open_, high, low, close


def test_top_zone_lifecycle() -> None:
    o, h, l, c = _ohlc(
        [
            (98, 100, 102, 99),
            (102, 103, 98, 100),
            (100, 100, 98, 99),
            (99, 103, 101, 102),
        ]
    )
    out = compute_ofif(o, h, l, c, max_zones=10)
    assert out.top_active[2] == 1
    assert out.touch_top[3]
    assert out.top_active[3] == 0
