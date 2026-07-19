"""
OFIF + KCBands strategy — autoresearch target file.

Research model (params + features, not number gambling):
  1. PARAMS  — OFIF zone touch, KCBand tier, kc_signal_x (atr/x placeholder).
  2. GATES   — boolean hypotheses about WHEN features matter.
  3. FEATURES — ``Features`` from ``compute_features``; gates compose them.

``kc_signal_mode`` is ``tbd`` until the user defines the exact atr/x formula.
Change ONE hypothesis per commit.
"""

from __future__ import annotations

import numpy as np

from tv_research.core.bars import Bars
from tv_research.core.features import Features
from tv_research.indicators.mtf import MtfSlice

STRATEGY_PARAMS: dict[str, float | int | str | bool] = {
    "ofif_max_zones": 6,
    "kc_length": 21,
    "kc_use_ema": True,
    "kc_bands_style": "atr",
    "kc_atrlength": 10,
    "kc_band_entry": 2,
    "kc_signal_x": 0.28125,
    "kc_signal_mode": "tbd",
    "kc_signal_min_strength": 116.25,
    "zone_touch_pct": 7.5e-05,
    "vp_lookback": 240,
    "vp_bins": 24,
    "vp_va_pct": 0.70,
    "vp_touch_pct": 0.001,
    "min_buy_ratio": 0.55,
    "mtf_periods": '15,60',
}

# Inventory / MTF market-making (1m execution, HTF features from resampled klines).
INVENTORY_PARAMS: dict[str, float | int | str | bool] = {
    "max_inventory": 0.105469,
    "quote_size": 0.25,
    "inventory_skew_gamma": 5.0,
    "flow_quote_thresh": 0.05,
    "vol_quote_scale": 1.0,
    "use_ofif_quotes": False,
    "use_flow_quotes": True,
    "use_vol_widen": True,
    "require_mtf_below_poc": False,
    "require_mtf_in_value_area": False,
    "require_mtf_flow_align": True,
    "mtf_flow_thresh": 0.01,
    "require_mtf_ofif_align": False,
    "mtf_ofif_mode": "active",
    "use_mtf_ofif_quotes": True,
}

# Frozen sleeves for portfolio / parallel tracks (see .plan.md Phase 3).
INVENTORY_PRESETS: dict[str, dict[str, float | int | str | bool]] = {
    "htf_ofif": {},
    "signal_farm": {
        "use_ofif_quotes": True,
        "use_mtf_ofif_quotes": True,
        "use_flow_quotes": True,
        "max_inventory": 0.5,
        "quote_size": 0.25,
    },
    "low_gate": {
        "use_ofif_quotes": False,
        "use_mtf_ofif_quotes": False,
        "use_flow_quotes": False,
        "require_mtf_ofif_align": True,
        "require_mtf_flow_align": False,
        "max_inventory": 0.25,
        "quote_size": 0.05,
    },
}

STRATEGY_PRESETS: dict[str, dict[str, float | int | str | bool]] = {
    "low_gate": {"mtf_periods": "60"},
}

FEATURE_GATES: dict[str, bool] = {
    "require_kc_signal": True,
    "only_unfilled_zones": False,
    "allow_shorts": False,
    "require_band_extreme": False,
    "require_val_touch": False,
    "require_poc_magnet": False,
    "require_in_value_area": True,
    "require_below_poc": True,
    "require_buy_imbalance": True,
}


def _near(price: np.ndarray, edge: np.ndarray, touch_pct: float) -> np.ndarray:
    tol = np.abs(price) * touch_pct
    return np.abs(price - edge) <= tol


def _touch_bottom(f: Features, touch_pct: float) -> np.ndarray:
    in_zone = f.low <= f.ofif_nearest_bottom_top
    near = (_near(f.low, f.ofif_nearest_bottom_top, touch_pct) & in_zone) | (
        _near(f.low, f.ofif_nearest_bottom_bottom, touch_pct) & in_zone
    )
    return near & (f.ofif_bottom_active > 0)


def _touch_top(f: Features, touch_pct: float) -> np.ndarray:
    in_zone = f.high >= f.ofif_nearest_top_bottom
    near = (_near(f.high, f.ofif_nearest_top_top, touch_pct) & in_zone) | (
        _near(f.high, f.ofif_nearest_top_bottom, touch_pct) & in_zone
    )
    return near & (f.ofif_top_active > 0)


def _resolve_params(
    params: dict[str, float | int | str | bool] | None,
    gates: dict[str, bool] | None,
) -> tuple[dict[str, float | int | str | bool], dict[str, bool]]:
    p = STRATEGY_PARAMS if params is None else params
    g = FEATURE_GATES if gates is None else gates
    return p, g


def resolve_strategy_params(
    preset: str | None = None,
    overrides: dict[str, float | int | str | bool] | None = None,
) -> dict[str, float | int | str | bool]:
    p = dict(STRATEGY_PARAMS)
    if preset and preset in STRATEGY_PRESETS:
        p.update(STRATEGY_PRESETS[preset])
    if overrides:
        p.update(overrides)
    return p


def resolve_inventory_params(
    preset: str | None = None,
    inventory_params: dict[str, float | int | str | bool] | None = None,
) -> dict[str, float | int | str | bool]:
    ip = dict(INVENTORY_PARAMS)
    if preset and preset in INVENTORY_PRESETS:
        ip.update(INVENTORY_PRESETS[preset])
    if inventory_params:
        ip.update(inventory_params)
    return ip


def compute_zone_setups(
    features: Features,
    *,
    params: dict[str, float | int | str | bool] | None = None,
    gates: dict[str, bool] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Long/short zone setups before the KC signal gate."""
    p, g = _resolve_params(params, gates)
    touch_pct = float(p["zone_touch_pct"])
    tier = int(p["kc_band_entry"])

    long_setup = _touch_bottom(features, touch_pct)
    short_setup = _touch_top(features, touch_pct)

    if g["only_unfilled_zones"]:
        long_setup &= ~features.ofif_touch_bottom
        short_setup &= ~features.ofif_touch_top

    if g["require_band_extreme"]:
        ratio = features.kc_band_ratio
        band_gate = (ratio >= tier) | (ratio <= -tier)
        long_setup &= (ratio <= -tier * 0.5) & band_gate
        short_setup &= (ratio >= tier * 0.5) & band_gate

    if g.get("require_val_touch", False):
        long_setup &= features.vp_val_touch
    if g.get("require_poc_magnet", False):
        long_setup &= features.vp_near_poc
    if g.get("require_in_value_area", False):
        long_setup &= features.vp_in_value_area
    if g.get("require_below_poc", False):
        long_setup &= features.vp_below_poc
    if g.get("require_buy_imbalance", False):
        min_buy = float(p.get("min_buy_ratio", 0.52))
        long_setup &= features.taker_buy_ratio >= min_buy

    return long_setup, short_setup


def _mtf_ofif_support(sl: MtfSlice, i: int, mode: str) -> bool:
    """HTF bottom magnet present — structural bid-side support."""
    if mode == "touch":
        return bool(sl.ofif_touch_bottom[i])
    return bool(sl.ofif_bottom_active[i])


def _mtf_ofif_resistance(sl: MtfSlice, i: int, mode: str) -> bool:
    """HTF top magnet present — structural ask-side resistance."""
    if mode == "touch":
        return bool(sl.ofif_touch_top[i])
    return bool(sl.ofif_top_active[i])


def _mtf_bid_at(
    features: Features, i: int, ip: dict[str, float | int | str | bool]
) -> bool:
    if not features.mtf:
        return True
    mtf_flow = float(ip.get("mtf_flow_thresh", 0.01))
    ofif_mode = str(ip.get("mtf_ofif_mode", "active"))
    for sl in features.mtf.values():
        if bool(ip.get("require_mtf_below_poc", False)):
            if not bool(sl.below_poc[i]):
                return False
        if bool(ip.get("require_mtf_in_value_area", False)):
            if not bool(sl.in_value_area[i]):
                return False
        if bool(ip.get("require_mtf_flow_align", False)):
            if float(sl.flow_ema[i]) < mtf_flow:
                return False
        if bool(ip.get("require_mtf_ofif_align", False)):
            if not _mtf_ofif_support(sl, i, ofif_mode):
                return False
    return True


def _mtf_ask_at(
    features: Features, i: int, ip: dict[str, float | int | str | bool]
) -> bool:
    if not features.mtf:
        return True
    mtf_flow = float(ip.get("mtf_flow_thresh", 0.01))
    ofif_mode = str(ip.get("mtf_ofif_mode", "active"))
    for sl in features.mtf.values():
        if bool(ip.get("require_mtf_below_poc", False)):
            if bool(sl.below_poc[i]):
                return False  # still discount on HTF — don't offer
        if bool(ip.get("require_mtf_flow_align", False)):
            if float(sl.flow_ema[i]) > -mtf_flow:
                return False
        if bool(ip.get("require_mtf_ofif_align", False)):
            if not _mtf_ofif_resistance(sl, i, ofif_mode):
                return False
    return True


def generate_signals(
    bars: Bars,
    features: Features,
    *,
    params: dict[str, float | int | str | bool] | None = None,
    gates: dict[str, bool] | None = None,
    kc_gate: np.ndarray | None = None,
) -> np.ndarray:
    """Return int8 signal array: -1 short, 0 flat, +1 long."""
    n = bars.n
    p, g = _resolve_params(params, gates)

    if kc_gate is None:
        kc_gate = (
            features.kc_signal
            if g["require_kc_signal"]
            else np.ones(n, dtype=np.bool_)
        )

    long_setup, short_setup = compute_zone_setups(features, params=p, gates=g)
    long_setup &= kc_gate
    short_setup &= kc_gate

    signals = np.zeros(n, dtype=np.int8)
    signals[long_setup] = 1
    if g["allow_shorts"]:
        signals[short_setup] = -1
    signals[long_setup & short_setup] = 0
    return signals


def generate_inventory_targets(
    bars: Bars,
    features: Features,
    *,
    inventory_params: dict[str, float | int | str | bool] | None = None,
    gates: dict[str, bool] | None = None,
) -> np.ndarray:
    """
    Market-maker style fractional inventory targets in [-max, +max].

    Quotes (add size) on OFIF zone touches + buy/sell flow; skew inventory
    toward flat using vol-scaled penalty (Avellaneda-Stoikov lite).
    """
    p, g = _resolve_params(None, gates)
    ip = {**INVENTORY_PARAMS, **(inventory_params or {})}

    max_inv = float(ip["max_inventory"])
    quote_size = float(ip["quote_size"])
    gamma = float(ip["inventory_skew_gamma"])
    flow_thresh = float(ip["flow_quote_thresh"])
    vol_scale = float(ip["vol_quote_scale"])
    use_ofif = bool(ip["use_ofif_quotes"])
    use_flow = bool(ip["use_flow_quotes"])
    use_vol_widen = bool(ip["use_vol_widen"])
    use_mtf_ofif = bool(ip.get("use_mtf_ofif_quotes", False))
    mtf_ofif_mode = str(ip.get("mtf_ofif_mode", "active"))

    touch_pct = float(p["zone_touch_pct"])
    n = bars.n
    targets = np.zeros(n, dtype=np.float64)
    inventory = 0.0

    long_setup, short_setup = compute_zone_setups(features, params=p, gates=g)

    for i in range(n):
        vol_r = float(features.vol_ratio[i]) if np.isfinite(features.vol_ratio[i]) else 0.0
        flow = float(features.flow_ema[i]) if np.isfinite(features.flow_ema[i]) else 0.0

        # Vol widens effective skew — quote less aggressively in high vol.
        vol_mult = 1.0 + vol_scale * vol_r if use_vol_widen else 1.0
        eff_gamma = gamma * vol_mult

        # Inventory skew: push target toward zero when loaded (risk).
        skew = -eff_gamma * inventory * vol_r * vol_r

        bid = ask = False
        if use_ofif:
            bid = bool(long_setup[i])
            ask = bool(short_setup[i])
        if use_mtf_ofif and features.mtf:
            for sl in features.mtf.values():
                if _mtf_ofif_support(sl, i, mtf_ofif_mode):
                    bid = True
                if _mtf_ofif_resistance(sl, i, mtf_ofif_mode):
                    ask = True
        if use_flow:
            bid = bid or flow >= flow_thresh
            ask = ask or flow <= -flow_thresh

        if bid and not _mtf_bid_at(features, i, ip):
            bid = False
        if ask and not _mtf_ask_at(features, i, ip):
            ask = False

        target = inventory + skew
        if bid and inventory < max_inv:
            target = min(max_inv, target + quote_size)
        if ask and inventory > -max_inv:
            target = max(-max_inv, target - quote_size)

        target = float(np.clip(target, -max_inv, max_inv))
        targets[i] = target
        inventory = target

    return targets
