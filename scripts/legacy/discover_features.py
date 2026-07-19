"""
Batch feature / gate discovery when param sweeps plateau.

Tests volume-profile gates, taker-buy imbalance, and VP binning params in one pass.

Usage:
  python discover_features.py
  python discover_features.py --apply-best
"""

from __future__ import annotations

import argparse
import importlib
import os
import re
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any



_REPO = Path(__file__).resolve().parents[2]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from scripts.paths import RESULTS_FEATURES, STRATEGY_PY, bootstrap  # noqa: E402

bootstrap()

from prepare import (  # noqa: E402
    COMPOSITE_DRAWDOWN_WEIGHT,
    EVAL_FRACTION,
    FEE_BPS,
    SLIPPAGE_BPS,
)
from tv_research.core.features import compute_features  # noqa: E402
from tv_research.data.loader import load_bars  # noqa: E402
from tv_research.sim.engine import run_backtest  # noqa: E402
from tv_research.sim.metrics import evaluate_metrics  # noqa: E402

import strategy  # noqa: E402

RESULTS_PATH = RESULTS_FEATURES
HEADER = (
    "hypothesis\tsharpe\tcomposite\tmax_drawdown\ttotal_return\t"
    "backtest_seconds\tstatus\n"
)

# One hypothesis per row — gate toggles and VP param overrides.
FEATURE_HYPOTHESES: list[dict[str, Any]] = [
    {"name": "baseline_gates", "gates": {}},
    {"name": "val_touch", "gates": {"require_val_touch": True}},
    {"name": "poc_magnet", "gates": {"require_poc_magnet": True}},
    {"name": "in_value_area", "gates": {"require_in_value_area": True}},
    {"name": "below_poc", "gates": {"require_below_poc": True}},
    {"name": "buy_imbalance", "gates": {"require_buy_imbalance": True}},
    {"name": "val_touch+buy_imbalance", "gates": {
        "require_val_touch": True, "require_buy_imbalance": True,
    }},
    {"name": "below_poc+val_touch", "gates": {
        "require_below_poc": True, "require_val_touch": True,
    }},
    {"name": "below_poc+buy_imbalance", "gates": {
        "require_below_poc": True, "require_buy_imbalance": True,
    }},
    {"name": "vp_lookback_60", "params": {"vp_lookback": 60}},
    {"name": "vp_lookback_240", "params": {"vp_lookback": 240}},
    {"name": "vp_lookback_480", "params": {"vp_lookback": 480}},
    {"name": "vp_bins_16", "params": {"vp_bins": 16}},
    {"name": "vp_bins_32", "params": {"vp_bins": 32}},
    {"name": "vp_va_65", "params": {"vp_va_pct": 0.65}},
    {"name": "vp_va_75", "params": {"vp_va_pct": 0.75}},
    {"name": "min_buy_0.55", "params": {"min_buy_ratio": 0.55},
     "gates": {"require_buy_imbalance": True}},
    {"name": "min_buy_0.48", "params": {"min_buy_ratio": 0.48},
     "gates": {"require_buy_imbalance": True}},
    {"name": "val_touch+vp240", "params": {"vp_lookback": 240},
     "gates": {"require_val_touch": True}},
    {"name": "below_poc+vp480", "params": {"vp_lookback": 480},
     "gates": {"require_below_poc": True}},
]


@dataclass(frozen=True, slots=True)
class FeatureResult:
    hypothesis: str
    sharpe: float
    composite: float
    max_drawdown: float
    total_return: float
    backtest_seconds: float
    status: str
    params: dict[str, Any]
    gates: dict[str, bool]


def _load_eval():
    symbol = os.getenv("KLINE_SYMBOL", "BTCUSDT")
    interval = os.getenv("KLINE_INTERVAL", "1m")
    lookback_days = int(os.getenv("KLINE_LOOKBACK_DAYS", "90"))
    end = datetime.now(UTC).replace(hour=0, minute=0, second=0, microsecond=0)
    start = end - timedelta(days=lookback_days)
    bars = load_bars(symbol, interval, start, end)
    _, eval_bars = bars.split(EVAL_FRACTION)
    return eval_bars, interval


def _eval_hypothesis(
    hypothesis: dict[str, Any],
    base_params: dict[str, Any],
    base_gates: dict[str, bool],
) -> FeatureResult:
    name = str(hypothesis["name"])
    params = dict(base_params)
    params.update(hypothesis.get("params", {}))
    gates = dict(base_gates)
    gates.update(hypothesis.get("gates", {}))

    started = time.perf_counter()
    try:
        eval_bars, interval = _load_eval()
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
        metrics = type("M", (), {
            "sharpe": 0.0, "composite": 0.0, "max_drawdown": 0.0, "total_return": 0.0,
        })()
        status = f"crash:{exc.__class__.__name__}"

    elapsed = time.perf_counter() - started
    gate_subset = {k: v for k, v in gates.items() if k in hypothesis.get("gates", {})}
    param_subset = dict(hypothesis.get("params", {}))
    return FeatureResult(
        hypothesis=name,
        sharpe=float(metrics.sharpe),
        composite=float(metrics.composite),
        max_drawdown=float(metrics.max_drawdown),
        total_return=float(metrics.total_return),
        backtest_seconds=round(elapsed, 3),
        status=status,
        params=param_subset,
        gates=gate_subset,
    )


def _worker(task: tuple[dict, dict, dict]) -> FeatureResult:
    hyp, base_params, base_gates = task
    return _eval_hypothesis(hyp, base_params, base_gates)


def discover(*, jobs: int = 4) -> list[FeatureResult]:
    importlib.reload(strategy)
    base_params = dict(strategy.STRATEGY_PARAMS)
    base_gates = dict(strategy.FEATURE_GATES)
    tasks = [(h, base_params, base_gates) for h in FEATURE_HYPOTHESES]

    rows: list[FeatureResult] = []
    workers = max(1, min(jobs, len(tasks)))
    if workers == 1:
        for t in tasks:
            rows.append(_worker(t))
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            futs = [pool.submit(_worker, t) for t in tasks]
            for fut in as_completed(futs):
                rows.append(fut.result())
    rows.sort(key=lambda r: r.sharpe, reverse=True)
    return rows


def _append_results(rows: list[FeatureResult]) -> None:
    if not RESULTS_PATH.exists():
        RESULTS_PATH.write_text(HEADER, encoding="utf-8")
    with RESULTS_PATH.open("a", encoding="utf-8") as fh:
        for row in rows:
            fh.write(
                f"{row.hypothesis}\t{row.sharpe:.6f}\t{row.composite:.6f}\t"
                f"{row.max_drawdown:.6f}\t{row.total_return:.6f}\t"
                f"{row.backtest_seconds}\t{row.status}\n"
            )


def _print_table(rows: list[FeatureResult]) -> None:
    print(f"{'hypothesis':<28} {'sharpe':>10} {'return':>10} {'max_dd':>10}")
    print("-" * 62)
    for row in rows:
        mark = " *" if row is rows[0] else ""
        print(
            f"{row.hypothesis:<28} {row.sharpe:10.4f} "
            f"{row.total_return:10.4f} {row.max_drawdown:10.4f}{mark}"
        )


def _apply_hypothesis(winner: FeatureResult) -> None:
    path = STRATEGY_PY
    text = path.read_text(encoding="utf-8")

    for gate, val in winner.gates.items():
        pattern = rf'("{re.escape(gate)}":\s*)(?:True|False)'
        repl = rf'\1{val}'
        text, n = re.subn(pattern, repl, text, count=1)
        if n == 0:
            raise RuntimeError(f"could not patch gate {gate}")

    import strategy as strat_mod

    for param, val in winner.params.items():
        if param not in strat_mod.STRATEGY_PARAMS:
            continue
        current = strat_mod.STRATEGY_PARAMS[param]
        if isinstance(current, int):
            pattern = rf'("{re.escape(param)}":\s*){current}\b'
            repl = rf'\g<1>{int(val)}'
        elif isinstance(current, float):
            pattern = rf'("{re.escape(param)}":\s*){re.escape(str(current))}'
            repl = rf'\g<1>{float(val)}'
        else:
            continue
        text, n = re.subn(pattern, repl, text, count=1)
        if n == 0:
            raise RuntimeError(f"could not patch param {param}")

    path.write_text(text, encoding="utf-8")
    print(f"applied hypothesis: {winner.hypothesis}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Feature gate discovery")
    parser.add_argument("-j", "--jobs", type=int, default=os.cpu_count() or 4)
    parser.add_argument("--apply-best", action="store_true")
    args = parser.parse_args()

    t0 = time.perf_counter()
    rows = discover(jobs=args.jobs)
    print(f"discovered {len(rows)} hypotheses in {time.perf_counter() - t0:.1f}s\n")
    _print_table(rows)
    _append_results(rows)

    ok = [r for r in rows if r.status == "ok"]
    if args.apply_best and ok:
        _apply_hypothesis(ok[0])


if __name__ == "__main__":
    main()
