"""Export MTF + 1m feature matrix for ML / ablation."""

from __future__ import annotations

import os
import sys
from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np


_REPO = Path(__file__).resolve().parents[2]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from scripts.paths import RESULTS_DIR, bootstrap  # noqa: E402

bootstrap()

import strategy  # noqa: E402
from prepare import EVAL_FRACTION  # noqa: E402
from tv_research.core.features import compute_features  # noqa: E402
from tv_research.data.loader import load_bars  # noqa: E402


def _col_bool(arr: np.ndarray) -> np.ndarray:
    return np.asarray(arr, dtype=np.float64)


def build_feature_matrix(bars, features) -> tuple[list[str], np.ndarray]:
    """Return (column_names, float64 matrix n x d)."""
    cols: dict[str, np.ndarray] = {
        "1m_flow": features.flow_ema,
        "1m_vol_ratio": features.vol_ratio,
        "1m_below_poc": _col_bool(features.vp_below_poc),
        "1m_ofif_bot": _col_bool(features.ofif_bottom_active),
        "1m_ofif_top": _col_bool(features.ofif_top_active),
        "1m_taker_buy": features.taker_buy_ratio,
    }
    for period, sl in sorted(features.mtf.items()):
        tag = f"{period}m"
        cols[f"{tag}_flow"] = sl.flow_ema
        cols[f"{tag}_vol_ratio"] = sl.vol_ratio
        cols[f"{tag}_below_poc"] = _col_bool(sl.below_poc)
        cols[f"{tag}_ofif_bot"] = _col_bool(sl.ofif_bottom_active)
        cols[f"{tag}_ofif_top"] = _col_bool(sl.ofif_top_active)

    close = bars.close
    cols["fwd_ret_1"] = np.r_[np.diff(close) / close[:-1], 0.0]
    cols["fwd_ret_5"] = np.full(bars.n, np.nan)
    cols["fwd_ret_15"] = np.full(bars.n, np.nan)
    for h in (5, 15):
        if bars.n > h:
            r = (close[h:] - close[:-h]) / close[:-h]
            cols[f"fwd_ret_{h}"][: bars.n - h] = r

    names = list(cols.keys())
    mat = np.column_stack([cols[n] for n in names])
    return names, mat


def main() -> None:
    symbol = os.getenv("KLINE_SYMBOL", "BTCUSDT")
    interval = os.getenv("KLINE_INTERVAL", "1m")
    lookback_days = int(os.getenv("KLINE_LOOKBACK_DAYS", "90"))
    end = datetime.now(UTC).replace(hour=0, minute=0, second=0, microsecond=0)
    start = end - timedelta(days=lookback_days)

    bars = load_bars(symbol, interval, start, end)
    _, eval_bars = bars.split(EVAL_FRACTION)
    features = compute_features(eval_bars, strategy.STRATEGY_PARAMS)
    names, mat = build_feature_matrix(eval_bars, features)

    out = RESULTS_DIR / f"features_{symbol.lower()}_{interval}_{lookback_days}d.npz"
    np.savez_compressed(out, data=mat, columns=np.array(names, dtype=object))
    manifest = RESULTS_DIR / f"features_{symbol.lower()}_{interval}_{lookback_days}d.columns.txt"
    manifest.write_text("\n".join(names) + "\n", encoding="utf-8")

    finite_rows = int(np.sum(np.all(np.isfinite(mat), axis=1)))
    print(f"exported {mat.shape[0]} bars x {mat.shape[1]} cols → {out}")
    print(f"columns: {manifest}")
    print(f"finite rows: {finite_rows}")


if __name__ == "__main__":
    main()
