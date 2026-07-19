"""Rolling volume profile — Cython-backed POC / VAH / VAL."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from tv_research.indicators._volume_profile import compute_volume_profile_arrays


@dataclass(frozen=True, slots=True)
class VolumeProfileResult:
    """Per-bar volume profile levels and touch flags."""

    poc: np.ndarray
    vah: np.ndarray
    val: np.ndarray
    in_value_area: np.ndarray
    near_poc: np.ndarray
    val_touch: np.ndarray
    below_poc: np.ndarray
    hvn_strength: np.ndarray


def compute_volume_profile(
    high: np.ndarray,
    low: np.ndarray,
    close: np.ndarray,
    volume: np.ndarray,
    *,
    lookback: int = 120,
    n_bins: int = 24,
    va_pct: float = 0.70,
    touch_pct: float = 0.001,
) -> VolumeProfileResult:
    """
    Rolling session-style volume profile on binned price intervals.

    POC = point of control (max volume node). VAH/VAL = value area bounds.
    """
    poc, vah, val, in_va, near_poc, val_touch, below_poc, hvn = (
        compute_volume_profile_arrays(
            np.ascontiguousarray(high, dtype=np.float64),
            np.ascontiguousarray(low, dtype=np.float64),
            np.ascontiguousarray(close, dtype=np.float64),
            np.ascontiguousarray(volume, dtype=np.float64),
            max(int(lookback), 2),
            max(int(n_bins), 4),
            float(np.clip(va_pct, 0.5, 0.95)),
            float(touch_pct),
        )
    )
    return VolumeProfileResult(
        poc=poc,
        vah=vah,
        val=val,
        in_value_area=in_va,
        near_poc=near_poc,
        val_touch=val_touch,
        below_poc=below_poc,
        hvn_strength=hvn,
    )
