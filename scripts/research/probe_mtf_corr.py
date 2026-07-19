"""MTF feature correlation — spot redundant dimensions before portfolio work."""

from __future__ import annotations

import os
import sys
from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np


_REPO = Path(__file__).resolve().parents[2]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from scripts.paths import bootstrap  # noqa: E402

bootstrap()

import strategy  # noqa: E402
from prepare import EVAL_FRACTION  # noqa: E402
from tv_research.core.features import compute_features  # noqa: E402
from tv_research.data.loader import load_bars  # noqa: E402


def _load_eval():
    symbol = os.getenv("KLINE_SYMBOL", "BTCUSDT")
    interval = os.getenv("KLINE_INTERVAL", "1m")
    lookback_days = int(os.getenv("KLINE_LOOKBACK_DAYS", "90"))
    end = datetime.now(UTC).replace(hour=0, minute=0, second=0, microsecond=0)
    start = end - timedelta(days=lookback_days)
    bars = load_bars(symbol, interval, start, end)
    _, eval_bars = bars.split(EVAL_FRACTION)
    return eval_bars


def _col(name: str, arr: np.ndarray) -> np.ndarray:
    if arr.dtype == np.bool_:
        return arr.astype(np.float64)
    return np.asarray(arr, dtype=np.float64)


def main() -> None:
    bars = _load_eval()
    features = compute_features(bars, strategy.STRATEGY_PARAMS)

    cols: dict[str, np.ndarray] = {
        "1m_flow": _col("flow", features.flow_ema),
        "1m_vol_ratio": _col("vol", features.vol_ratio),
        "1m_below_poc": _col("bp", features.vp_below_poc),
        "1m_ofif_bot": _col("ob", features.ofif_bottom_active),
        "1m_ofif_top": _col("ot", features.ofif_top_active),
    }
    for period, sl in sorted(features.mtf.items()):
        p = f"{period}m"
        cols[f"{p}_flow"] = _col("f", sl.flow_ema)
        cols[f"{p}_below_poc"] = _col("b", sl.below_poc)
        cols[f"{p}_ofif_bot"] = _col("ob", sl.ofif_bottom_active)
        cols[f"{p}_ofif_top"] = _col("ot", sl.ofif_top_active)

    names = list(cols.keys())
    mat = np.column_stack([cols[n] for n in names])
    mask = np.all(np.isfinite(mat), axis=1)
    mat = mat[mask]
    if mat.shape[0] < 10:
        print("not enough finite rows for correlation")
        return

    corr = np.corrcoef(mat, rowvar=False)
    print(f"MTF feature correlation ({mat.shape[0]} bars, {len(names)} cols)\n")
    header = f"{'':>16}" + "".join(f"{n:>12}" for n in names)
    print(header)
    for i, row_name in enumerate(names):
        cells = "".join(f"{corr[i, j]:12.3f}" for j in range(len(names)))
        print(f"{row_name:>16}{cells}")

    print("\nhigh |r|>0.85 pairs (likely redundant):")
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            r = corr[i, j]
            if abs(r) > 0.85:
                print(f"  {names[i]} <-> {names[j]}: {r:.3f}")


if __name__ == "__main__":
    main()
