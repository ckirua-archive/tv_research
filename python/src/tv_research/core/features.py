"""Feature bundle — Cython-backed indicator pipeline."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from tv_research.core.bars import Bars
from tv_research.indicators.flow_vol import compute_flow_vol
from tv_research.indicators.kc_signal import kc_band_ratio, kc_signal_gate, kc_signal_strength
from tv_research.indicators.kcbands import KC_MULTIPLIERS, compute_kcbands
from tv_research.indicators.mtf import MtfSlice, compute_mtf_slices
from tv_research.indicators.ofif import compute_ofif
from tv_research.indicators.volume_profile import compute_volume_profile


@dataclass(frozen=True, slots=True)
class Features:
    open: np.ndarray
    high: np.ndarray
    low: np.ndarray
    close: np.ndarray
    ofif_top_active: np.ndarray
    ofif_bottom_active: np.ndarray
    ofif_nearest_top_top: np.ndarray
    ofif_nearest_top_bottom: np.ndarray
    ofif_nearest_bottom_top: np.ndarray
    ofif_nearest_bottom_bottom: np.ndarray
    ofif_touch_top: np.ndarray
    ofif_touch_bottom: np.ndarray
    kc_ma: np.ndarray
    kc_rangema: np.ndarray
    kc_upper: tuple[np.ndarray, ...]
    kc_lower: tuple[np.ndarray, ...]
    kc_band_ratio: np.ndarray
    kc_signal_strength: np.ndarray
    kc_signal: np.ndarray
    volume: np.ndarray
    taker_buy_ratio: np.ndarray
    vp_poc: np.ndarray
    vp_vah: np.ndarray
    vp_val: np.ndarray
    vp_in_value_area: np.ndarray
    vp_near_poc: np.ndarray
    vp_val_touch: np.ndarray
    vp_below_poc: np.ndarray
    vp_hvn_strength: np.ndarray
    realized_vol: np.ndarray
    vol_ratio: np.ndarray
    flow_imbalance: np.ndarray
    flow_ema: np.ndarray
    mtf: dict[int, MtfSlice]


def compute_features(bars: Bars, params: dict[str, Any]) -> Features:
    max_zones = int(params.get("ofif_max_zones", 50))
    kc_length = int(params.get("kc_length", 20))
    use_ema = bool(params.get("kc_use_ema", True))
    bands_style = str(params.get("kc_bands_style", "atr"))
    atrlength = int(params.get("kc_atrlength", 10))
    kc_signal_x = float(params.get("kc_signal_x", 1.0))
    kc_signal_mode = str(params.get("kc_signal_mode", "tbd"))
    kc_signal_min = float(params.get("kc_signal_min_strength", 1.0))
    vp_lookback = int(params.get("vp_lookback", 120))
    vp_bins = int(params.get("vp_bins", 24))
    vp_va_pct = float(params.get("vp_va_pct", 0.70))
    vp_touch_pct = float(params.get("vp_touch_pct", params.get("zone_touch_pct", 0.001)))
    vol_window = int(params.get("vol_window", 20))
    flow_window = int(params.get("flow_window", 10))

    if bands_style not in ("atr", "tr", "range"):
        raise ValueError(f"unsupported kc_bands_style: {bands_style}")

    ofif = compute_ofif(
        bars.open, bars.high, bars.low, bars.close, max_zones=max_zones
    )
    kc = compute_kcbands(
        bars.high,
        bars.low,
        bars.close,
        length=kc_length,
        use_ema=use_ema,
        bands_style=bands_style,  # type: ignore[arg-type]
        atrlength=atrlength,
    )

    band_ratio = kc_band_ratio(bars.close, kc.ma, kc.rangema)
    strength = kc_signal_strength(
        bars.close, kc.ma, kc.rangema, x=kc_signal_x, mode=kc_signal_mode
    )
    signal = kc_signal_gate(strength, min_strength=kc_signal_min)

    vol = bars.volume
    safe_vol = np.maximum(vol, 1e-12)
    taker_buy_ratio = bars.taker_buy_volume / safe_vol

    realized_vol, vol_ratio, flow_imbalance, flow_ema = compute_flow_vol(
        bars.close,
        vol,
        taker_buy_ratio,
        kc.rangema,
        vol_window=vol_window,
        flow_window=flow_window,
    )

    vp = compute_volume_profile(
        bars.high,
        bars.low,
        bars.close,
        vol,
        lookback=vp_lookback,
        n_bins=vp_bins,
        va_pct=vp_va_pct,
        touch_pct=vp_touch_pct,
    )

    mtf = compute_mtf_slices(bars, params)

    return Features(
        open=bars.open,
        high=bars.high,
        low=bars.low,
        close=bars.close,
        ofif_top_active=ofif.top_active,
        ofif_bottom_active=ofif.bottom_active,
        ofif_nearest_top_top=ofif.nearest_top_top,
        ofif_nearest_top_bottom=ofif.nearest_top_bottom,
        ofif_nearest_bottom_top=ofif.nearest_bottom_top,
        ofif_nearest_bottom_bottom=ofif.nearest_bottom_bottom,
        ofif_touch_top=ofif.touch_top,
        ofif_touch_bottom=ofif.touch_bottom,
        kc_ma=kc.ma,
        kc_rangema=kc.rangema,
        kc_upper=kc.upper,
        kc_lower=kc.lower,
        kc_band_ratio=band_ratio,
        kc_signal_strength=strength,
        kc_signal=signal,
        volume=vol,
        taker_buy_ratio=taker_buy_ratio,
        vp_poc=vp.poc,
        vp_vah=vp.vah,
        vp_val=vp.val,
        vp_in_value_area=vp.in_value_area,
        vp_near_poc=vp.near_poc,
        vp_val_touch=vp.val_touch,
        vp_below_poc=vp.below_poc,
        vp_hvn_strength=vp.hvn_strength,
        realized_vol=realized_vol,
        vol_ratio=vol_ratio,
        flow_imbalance=flow_imbalance,
        flow_ema=flow_ema,
        mtf=mtf,
    )
