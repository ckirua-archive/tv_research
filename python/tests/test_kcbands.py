"""KCBands tests."""

from __future__ import annotations

import numpy as np

from tv_research.indicators.kcbands import compute_kcbands


def test_bands_symmetric() -> None:
    n = 30
    close = np.linspace(100.0, 110.0, n)
    high = close + 1.0
    low = close - 1.0
    kc = compute_kcbands(high, low, close, length=5, bands_style="range")
    mid = (kc.upper[0] + kc.lower[0]) / 2.0
    np.testing.assert_allclose(mid, kc.ma, rtol=1e-10)
