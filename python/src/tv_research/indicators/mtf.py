"""Multi-timeframe features from 1m klines — resample, compute, align back."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from tv_research.core.bars import Bars
from tv_research.indicators.flow_vol import compute_flow_vol
from tv_research.indicators.kcbands import compute_kcbands
from tv_research.indicators.ofif import compute_ofif
from tv_research.indicators.volume_profile import compute_volume_profile

DEFAULT_MTF_PERIODS: tuple[int, ...] = (5, 15, 60)


@dataclass(frozen=True, slots=True)
class MtfSlice:
    """HTF indicators forward-filled to 1m bar index."""

    period: int
    poc: np.ndarray
    below_poc: np.ndarray
    vol_ratio: np.ndarray
    flow_ema: np.ndarray
    in_value_area: np.ndarray
    ofif_touch_bottom: np.ndarray
    ofif_touch_top: np.ndarray
    ofif_bottom_active: np.ndarray
    ofif_top_active: np.ndarray


def resample_bars(bars: Bars, period: int) -> tuple[Bars, np.ndarray]:
    """
    Aggregate ``period`` consecutive 1m bars into HTF bars.

    Returns (htf_bars, htf_index_for_each_1m_bar) where htf_index[i] maps 1m bar
    i to its HTF bucket (clipped).
    """
    period = max(int(period), 1)
    n = bars.n
    n_htf = n // period
    if n_htf == 0:
        return Bars.empty(), np.zeros(n, dtype=np.intp)

    trim = n_htf * period
    idx_1m = np.arange(trim, dtype=np.intp)
    bucket = idx_1m // period

    o = bars.open[:trim].reshape(n_htf, period)[:, 0]
    h = bars.high[:trim].reshape(n_htf, period).max(axis=1)
    l = bars.low[:trim].reshape(n_htf, period).min(axis=1)
    c = bars.close[:trim].reshape(n_htf, period)[:, -1]
    v = bars.volume[:trim].reshape(n_htf, period).sum(axis=1)
    tb = bars.taker_buy_volume[:trim].reshape(n_htf, period).sum(axis=1)
    t = bars.open_time_ms[:trim].reshape(n_htf, period)[:, 0]

    htf = Bars(t, o, h, l, c, v, tb)

    full_bucket = np.zeros(n, dtype=np.intp)
    full_bucket[:trim] = bucket
    full_bucket[trim:] = n_htf - 1
    return htf, full_bucket


def compute_mtf_slice(
    bars: Bars,
    period: int,
    params: dict[str, Any],
) -> MtfSlice:
    """Build one MTF feature slice aligned to 1m bars."""
    htf, bucket = resample_bars(bars, period)
    n = bars.n
    if htf.n == 0:
        nan = np.full(n, np.nan, dtype=np.float64)
        fals = np.zeros(n, dtype=np.bool_)
        return MtfSlice(
            period, nan, fals, nan, nan, fals, fals, fals, fals, fals
        )

    kc_length = max(int(params.get("kc_length", 20)) // max(period // 5, 1), 3)
    vp_lookback = max(int(params.get("vp_lookback", 120)) // period, 4)
    vp_bins = int(params.get("vp_bins", 24))
    vp_va_pct = float(params.get("vp_va_pct", 0.70))
    touch_pct = float(params.get("vp_touch_pct", 0.001))
    vol_window = max(int(params.get("vol_window", 20)) // max(period // 5, 1), 3)
    flow_window = max(int(params.get("flow_window", 10)) // max(period // 5, 1), 2)

    kc = compute_kcbands(htf.high, htf.low, htf.close, length=kc_length)
    safe_vol = np.maximum(htf.volume, 1e-12)
    taker_buy_ratio = htf.taker_buy_volume / safe_vol

    _, vol_ratio_h, _, flow_ema_h = compute_flow_vol(
        htf.close,
        htf.volume,
        taker_buy_ratio,
        kc.rangema,
        vol_window=vol_window,
        flow_window=flow_window,
    )

    vp = compute_volume_profile(
        htf.high,
        htf.low,
        htf.close,
        htf.volume,
        lookback=vp_lookback,
        n_bins=vp_bins,
        va_pct=vp_va_pct,
        touch_pct=touch_pct,
    )

    max_zones = int(params.get("ofif_max_zones", 50))
    ofif = compute_ofif(
        htf.open, htf.high, htf.low, htf.close, max_zones=max_zones
    )

    # Align HTF → 1m via bucket index (forward-filled within each HTF bar).
    poc = vp.poc[bucket]
    below_poc = vp.below_poc[bucket]
    vol_ratio = vol_ratio_h[bucket]
    flow_ema = flow_ema_h[bucket]
    in_va = vp.in_value_area[bucket]
    ofif_touch_bottom = ofif.touch_bottom[bucket]
    ofif_touch_top = ofif.touch_top[bucket]
    ofif_bottom_active = ofif.bottom_active[bucket] > 0
    ofif_top_active = ofif.top_active[bucket] > 0

    return MtfSlice(
        period,
        poc,
        below_poc,
        vol_ratio,
        flow_ema,
        in_va,
        ofif_touch_bottom,
        ofif_touch_top,
        ofif_bottom_active,
        ofif_top_active,
    )


def compute_mtf_slices(
    bars: Bars,
    params: dict[str, Any],
    periods: tuple[int, ...] | None = None,
) -> dict[int, MtfSlice]:
    raw = params.get("mtf_periods", DEFAULT_MTF_PERIODS)
    if periods is None:
        if isinstance(raw, str):
            periods = tuple(int(p.strip()) for p in raw.split(",") if p.strip())
        else:
            periods = tuple(int(p) for p in raw)
    return {p: compute_mtf_slice(bars, p, params) for p in periods}
