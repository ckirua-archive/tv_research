"""
Parallel / vectorized parameter sweep for autoresearch.

Loads bars and features once, then evaluates many param values per run.
Fast paths avoid recomputing OFIF/KC when only the gate or touch tolerance changes.

Usage:
  python sweep_params.py --param kc_signal_min_strength
  python sweep_params.py --param zone_touch_pct --jobs 4
  python sweep_params.py --all
  python sweep_params.py --apply-best kc_signal_min_strength
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass, replace
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np


_REPO = Path(__file__).resolve().parents[2]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from scripts.paths import RESULTS_SWEEP, STRATEGY_PY, bootstrap  # noqa: E402

bootstrap()

from prepare import (  # noqa: E402
    COMPOSITE_DRAWDOWN_WEIGHT,
    EVAL_FRACTION,
    FEE_BPS,
    SLIPPAGE_BPS,
)
from tv_research.core.features import Features, compute_features  # noqa: E402
from tv_research.data.loader import load_bars  # noqa: E402
from tv_research.indicators.kc_signal import kc_signal_gate  # noqa: E402
from tv_research.sim.engine import run_backtest  # noqa: E402
from tv_research.sim.metrics import evaluate_metrics  # noqa: E402

import strategy  # noqa: E402

RESULTS_PATH = RESULTS_SWEEP
HEADER = (
    "param\tvalue\tsharpe\tcomposite\tmax_drawdown\ttotal_return\t"
    "eval_bars\tbacktest_seconds\tstatus\n"
)

# Preset grids — extend as research progresses.
SWEEP_GRIDS: dict[str, list[float | int | str | bool]] = {
    "kc_signal_min_strength": [
        25, 28, 30, 32, 35, 38, 40, 45, 50, 55, 60, 70, 80, 100, 120, 150,
    ],
    "zone_touch_pct": [0.0003, 0.0005, 0.0008, 0.001, 0.0015, 0.002, 0.003],
    "kc_band_entry": [2, 3, 5],
    "kc_length": [10, 15, 20, 30],
    "ofif_max_zones": [10, 25, 50, 100],
    "kc_signal_x": [0.5, 1.0, 1.5, 2.0],
}

FAST_PATH_PARAMS: frozenset[str] = frozenset(
    {"kc_signal_min_strength", "zone_touch_pct"}
)


@dataclass(frozen=True, slots=True)
class SweepRow:
    param: str
    value: str
    sharpe: float
    composite: float
    max_drawdown: float
    total_return: float
    eval_bars: int
    backtest_seconds: float
    status: str = "ok"


@dataclass(frozen=True, slots=True)
class EvalContext:
    interval: str
    eval_bars_bytes: bytes
    base_params: dict[str, Any]
    gates: dict[str, bool]
    features_bytes: bytes | None = None


def _serialize_bars(bars) -> bytes:
    import pickle

    return pickle.dumps(bars, protocol=pickle.HIGHEST_PROTOCOL)


def _deserialize_bars(data: bytes):
    import pickle

    return pickle.loads(data)


def _serialize_features(features: Features) -> bytes:
    import pickle

    return pickle.dumps(features, protocol=pickle.HIGHEST_PROTOCOL)


def _deserialize_features(data: bytes) -> Features:
    import pickle

    return pickle.loads(data)


def _load_context() -> tuple[Any, Any, str, dict[str, Any], dict[str, bool]]:
    symbol = os.getenv("KLINE_SYMBOL", "BTCUSDT")
    interval = os.getenv("KLINE_INTERVAL", "1m")
    lookback_days = int(os.getenv("KLINE_LOOKBACK_DAYS", "90"))

    end = datetime.now(UTC).replace(hour=0, minute=0, second=0, microsecond=0)
    start = end - timedelta(days=lookback_days)

    bars = load_bars(symbol, interval, start, end)
    if bars.n == 0:
        raise RuntimeError("no bars loaded; check BINANCE_VISION_DATA_DIR")

    _, eval_bars = bars.split(EVAL_FRACTION)
    base_params = dict(strategy.STRATEGY_PARAMS)
    gates = dict(strategy.FEATURE_GATES)
    return eval_bars, interval, base_params, gates


def _eval_signals(
    eval_bars,
    features: Features,
    params: dict[str, Any],
    gates: dict[str, bool],
    *,
    kc_gate: np.ndarray | None = None,
) -> SweepRow:
    started = time.perf_counter()
    signals = strategy.generate_signals(
        eval_bars, features, params=params, gates=gates, kc_gate=kc_gate
    )
    result = run_backtest(
        eval_bars, signals, fee_bps=FEE_BPS, slippage_bps=SLIPPAGE_BPS
    )
    metrics = evaluate_metrics(
        result, "1m", composite_drawdown_weight=COMPOSITE_DRAWDOWN_WEIGHT
    )
    elapsed = time.perf_counter() - started
    return metrics, elapsed


def _row_from_metrics(
    param: str,
    value: Any,
    metrics,
    eval_bars_n: int,
    elapsed: float,
) -> SweepRow:
    return SweepRow(
        param=param,
        value=str(value),
        sharpe=float(metrics.sharpe),
        composite=float(metrics.composite),
        max_drawdown=float(metrics.max_drawdown),
        total_return=float(metrics.total_return),
        eval_bars=eval_bars_n,
        backtest_seconds=round(elapsed, 4),
    )


def _sweep_kc_signal_min_strength(
    values: list[float],
    eval_bars,
    interval: str,
    base_params: dict[str, Any],
    gates: dict[str, bool],
) -> list[SweepRow]:
    """One feature pass; vectorized gate across thresholds."""
    params = dict(base_params)
    params["kc_signal_min_strength"] = 0.0
    features = compute_features(eval_bars, params)
    strength = features.kc_signal_strength
    long_base, short_base = strategy.compute_zone_setups(
        features, params=base_params, gates=gates
    )
    n = eval_bars.n
    allow_shorts = gates["allow_shorts"]
    rows: list[SweepRow] = []

    for val in values:
        started = time.perf_counter()
        kc_gate = kc_signal_gate(strength, min_strength=float(val))
        long_setup = long_base & kc_gate
        short_setup = short_base & kc_gate
        signals = np.zeros(n, dtype=np.int8)
        signals[long_setup] = 1
        if allow_shorts:
            signals[short_setup] = -1
        signals[long_setup & short_setup] = 0

        result = run_backtest(
            eval_bars, signals, fee_bps=FEE_BPS, slippage_bps=SLIPPAGE_BPS
        )
        metrics = evaluate_metrics(
            result, interval, composite_drawdown_weight=COMPOSITE_DRAWDOWN_WEIGHT
        )
        elapsed = time.perf_counter() - started
        rows.append(
            _row_from_metrics("kc_signal_min_strength", val, metrics, n, elapsed)
        )
    return rows


def _sweep_zone_touch_pct(
    values: list[float],
    eval_bars,
    interval: str,
    base_params: dict[str, Any],
    gates: dict[str, bool],
) -> list[SweepRow]:
    """One feature pass; only touch tolerance changes in signal logic."""
    features = compute_features(eval_bars, base_params)
    strength = features.kc_signal_strength
    min_strength = float(base_params["kc_signal_min_strength"])
    kc_gate = (
        kc_signal_gate(strength, min_strength=min_strength)
        if gates["require_kc_signal"]
        else np.ones(eval_bars.n, dtype=np.bool_)
    )
    rows: list[SweepRow] = []

    for val in values:
        started = time.perf_counter()
        params = dict(base_params)
        params["zone_touch_pct"] = val
        signals = strategy.generate_signals(
            eval_bars, features, params=params, gates=gates, kc_gate=kc_gate
        )
        result = run_backtest(
            eval_bars, signals, fee_bps=FEE_BPS, slippage_bps=SLIPPAGE_BPS
        )
        metrics = evaluate_metrics(
            result, interval, composite_drawdown_weight=COMPOSITE_DRAWDOWN_WEIGHT
        )
        elapsed = time.perf_counter() - started
        rows.append(_row_from_metrics("zone_touch_pct", val, metrics, eval_bars.n, elapsed))
    return rows


def _worker_eval(task: tuple[str, Any, bytes, str, dict, dict]) -> SweepRow:
    """Process-pool worker for full recompute params."""
    param, value, eval_bars_bytes, interval, base_params, gates = task
    eval_bars = _deserialize_bars(eval_bars_bytes)
    params = dict(base_params)
    params[param] = value
    started = time.perf_counter()
    try:
        features = compute_features(eval_bars, params)
        signals = strategy.generate_signals(eval_bars, features, params=params, gates=gates)
        result = run_backtest(
            eval_bars, signals, fee_bps=FEE_BPS, slippage_bps=SLIPPAGE_BPS
        )
        metrics = evaluate_metrics(
            result, interval, composite_drawdown_weight=COMPOSITE_DRAWDOWN_WEIGHT
        )
        status = "ok"
    except Exception as exc:
        metrics = type(
            "M",
            (),
            {
                "sharpe": 0.0,
                "composite": 0.0,
                "max_drawdown": 0.0,
                "total_return": 0.0,
            },
        )()
        status = f"crash:{exc.__class__.__name__}"
    elapsed = time.perf_counter() - started
    row = _row_from_metrics(param, value, metrics, eval_bars.n, elapsed)
    return replace(row, status=status)


def sweep_param(
    param: str,
    values: list[Any],
    *,
    jobs: int = 1,
) -> list[SweepRow]:
    eval_bars, interval, base_params, gates = _load_context()
    print(f"sweep {param}: {len(values)} values, eval_bars={eval_bars.n}")

    if param == "kc_signal_min_strength":
        return _sweep_kc_signal_min_strength(
            [float(v) for v in values], eval_bars, interval, base_params, gates
        )

    if param == "zone_touch_pct":
        return _sweep_zone_touch_pct(
            [float(v) for v in values], eval_bars, interval, base_params, gates
        )

    eval_bytes = _serialize_bars(eval_bars)
    tasks = [
        (param, val, eval_bytes, interval, base_params, gates) for val in values
    ]
    rows: list[SweepRow] = []
    workers = max(1, min(jobs, len(tasks)))
    if workers == 1:
        for task in tasks:
            rows.append(_worker_eval(task))
        return rows

    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(_worker_eval, t) for t in tasks]
        for fut in as_completed(futures):
            rows.append(fut.result())
    rows.sort(key=lambda r: values.index(type(values[0])(r.value)))
    return rows


def _append_results(rows: list[SweepRow]) -> None:
    if not RESULTS_PATH.exists():
        RESULTS_PATH.write_text(HEADER, encoding="utf-8")
    with RESULTS_PATH.open("a", encoding="utf-8") as fh:
        for row in rows:
            fh.write(
                f"{row.param}\t{row.value}\t{row.sharpe:.6f}\t{row.composite:.6f}\t"
                f"{row.max_drawdown:.6f}\t{row.total_return:.6f}\t"
                f"{row.eval_bars}\t{row.backtest_seconds}\t{row.status}\n"
            )


def _print_table(rows: list[SweepRow]) -> None:
    best = max((r for r in rows if r.status == "ok"), key=lambda r: r.sharpe, default=None)
    print(f"{'param':<26} {'value':>10} {'sharpe':>12} {'composite':>12} {'max_dd':>10}")
    print("-" * 74)
    for row in sorted(rows, key=lambda r: r.sharpe, reverse=True):
        mark = " *" if best and row is best else ""
        print(
            f"{row.param:<26} {row.value:>10} {row.sharpe:12.6f} "
            f"{row.composite:12.6f} {row.max_drawdown:10.6f}{mark}"
        )
    if best:
        print(
            f"\nbest: {best.param}={best.value} sharpe={best.sharpe:.6f} "
            f"composite={best.composite:.6f}"
        )


def _parse_values(raw: str | None, param: str) -> list[Any]:
    if raw:
        parts = [p.strip() for p in raw.split(",") if p.strip()]
        if param in ("kc_band_entry", "kc_length", "ofif_max_zones"):
            return [int(p) for p in parts]
        if param in ("allow_shorts", "require_kc_signal", "only_unfilled_zones"):
            return [p.lower() in ("1", "true", "yes") for p in parts]
        return [float(p) for p in parts]
    return list(SWEEP_GRIDS[param])


def _apply_best(param: str, value: str) -> None:
    path = STRATEGY_PY
    text = path.read_text(encoding="utf-8")
    if param not in SWEEP_GRIDS and param not in strategy.FEATURE_GATES:
        raise ValueError(f"unknown param: {param}")

    if param in strategy.FEATURE_GATES:
        old = f'"{param}": {strategy.FEATURE_GATES[param]}'
        new_val = value.lower() in ("1", "true", "yes")
        new = f'"{param}": {new_val}'
    elif isinstance(strategy.STRATEGY_PARAMS[param], int):
        new = f'"{param}": {int(float(value))}'
        old = f'"{param}": {strategy.STRATEGY_PARAMS[param]}'
    elif isinstance(strategy.STRATEGY_PARAMS[param], float):
        new = f'"{param}": {float(value)}'
        old = f'"{param}": {strategy.STRATEGY_PARAMS[param]}'
    else:
        new = f'"{param}": {value!r}'
        old = f'"{param}": {strategy.STRATEGY_PARAMS[param]!r}'

    if old not in text:
        raise RuntimeError(f"could not locate {old!r} in strategy.py")
    path.write_text(text.replace(old, new, 1), encoding="utf-8")
    print(f"updated strategy.py: {param} -> {value}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Parallel parameter sweep")
    parser.add_argument(
        "--param",
        action="append",
        dest="params",
        help="Parameter to sweep (repeatable). Default grid from SWEEP_GRIDS.",
    )
    parser.add_argument(
        "--values",
        help="Comma-separated override values for the last --param",
    )
    parser.add_argument(
        "--all",
        action="store_true",
        help="Sweep every preset grid in SWEEP_GRIDS",
    )
    parser.add_argument("-j", "--jobs", type=int, default=os.cpu_count() or 4)
    parser.add_argument(
        "--apply-best",
        metavar="PARAM",
        help="Write best value from last sweep of PARAM into strategy.py",
    )
    args = parser.parse_args()

    if args.apply_best:
        if not RESULTS_PATH.exists():
            raise SystemExit("no results_sweep.tsv — run a sweep first")
        lines = RESULTS_PATH.read_text(encoding="utf-8").strip().splitlines()[1:]
        param = args.apply_best
        candidates = [
            ln.split("\t")
            for ln in lines
            if ln.startswith(f"{param}\t") and ln.split("\t")[8] == "ok"
        ]
        if not candidates:
            raise SystemExit(f"no ok rows for {param}")
        best = max(candidates, key=lambda c: float(c[2]))
        _apply_best(param, best[1])
        return

    param_list = list(SWEEP_GRIDS.keys()) if args.all else (args.params or ["kc_signal_min_strength"])
    pending_values = args.values

    all_rows: list[SweepRow] = []
    for param in param_list:
        values = _parse_values(pending_values if param == param_list[-1] else None, param)
        pending_values = None
        started = time.perf_counter()
        rows = sweep_param(param, values, jobs=args.jobs)
        elapsed = time.perf_counter() - started
        print(f"done {param} in {elapsed:.2f}s ({len(values)} values)\n")
        _print_table(rows)
        _append_results(rows)
        all_rows.extend(rows)
        print()

    if len(param_list) > 1 and all_rows:
        best = max((r for r in all_rows if r.status == "ok"), key=lambda r: r.sharpe)
        print(f"overall best: {best.param}={best.value} sharpe={best.sharpe:.6f}")


if __name__ == "__main__":
    main()
