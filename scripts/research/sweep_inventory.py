"""
Batch sweep for MTF inventory / market-making params.

Usage:
  python scripts/research/sweep_inventory.py
  python scripts/research/sweep_inventory.py --apply-best max_inventory
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Any

import numpy as np

_REPO = Path(__file__).resolve().parents[2]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from scripts.paths import RESULTS_INVENTORY, STRATEGY_PY, bootstrap  # noqa: E402

bootstrap()

from scripts.research.eval_cache import (  # noqa: E402
    features_for,
    init_inventory_worker,
    load_split_bars,
    strategy_params_fingerprint,
    worker_eval_context,
)
from scripts.research.harness_const import (  # noqa: E402
    COMPOSITE_DRAWDOWN_WEIGHT,
    FEE_BPS,
    SLIPPAGE_BPS,
)
from tv_research.core.features import Features  # noqa: E402
from tv_research.sim.inventory_engine import run_inventory_backtest  # noqa: E402
from tv_research.sim.metrics import evaluate_metrics  # noqa: E402

import strategy  # noqa: E402

RESULTS_PATH = RESULTS_INVENTORY
HEADER = (
    "param\tvalue\tsharpe\tcomposite\tmax_drawdown\ttotal_return\t"
    "turnover\tbacktest_seconds\tstatus\n"
)

SWEEP_GRIDS: dict[str, list[Any]] = {
    "max_inventory": [0.25, 0.5, 0.75, 1.0],
    "quote_size": [0.05, 0.1, 0.15, 0.2, 0.25],
    "inventory_skew_gamma": [1.0, 2.0, 3.0, 5.0, 8.0],
    "flow_quote_thresh": [0.03, 0.05, 0.08, 0.12],
    "vol_quote_scale": [0.5, 1.0, 2.0],
    "mtf_periods": ["5", "5,15", "5,15,60", "15,60"],
    "mtf_flow_thresh": [0.0, 0.01, 0.02, 0.05],
    "require_mtf_ofif_align": [False, True],
    "use_mtf_ofif_quotes": [False, True],
    "mtf_ofif_mode": ["active", "touch"],
}


@dataclass(frozen=True, slots=True)
class InvRow:
    param: str
    value: str
    sharpe: float
    composite: float
    max_drawdown: float
    total_return: float
    turnover: float
    backtest_seconds: float
    status: str = "ok"


def _override_touches_strategy(inv_override: dict[str, Any]) -> bool:
    return any(k in strategy.STRATEGY_PARAMS for k in inv_override if k != "_label")


def _eval_inventory(
    eval_bars,
    interval: str,
    inv_override: dict[str, Any],
    *,
    features: Features | None = None,
) -> InvRow:
    import importlib

    strat = importlib.import_module("strategy")

    params = dict(strat.STRATEGY_PARAMS)
    inv_params = dict(strat.INVENTORY_PARAMS)
    for k, v in inv_override.items():
        if k == "_label":
            continue
        if k in params:
            params[k] = v
        if k in inv_params:
            inv_params[k] = v

    started = time.perf_counter()
    label = inv_override.get("_label", next(iter(inv_override), "run"))
    try:
        if features is None or _override_touches_strategy(inv_override):
            features = features_for(eval_bars, params)
        targets = strat.generate_inventory_targets(
            eval_bars, features, inventory_params=inv_params
        )
        result = run_inventory_backtest(
            eval_bars, targets, fee_bps=FEE_BPS, slippage_bps=SLIPPAGE_BPS
        )
        metrics = evaluate_metrics(
            result, interval, composite_drawdown_weight=COMPOSITE_DRAWDOWN_WEIGHT
        )
        turnover = float(np.sum(np.abs(np.diff(np.r_[0.0, result.positions]))))
        status = "ok"
    except Exception as exc:
        metrics = type("M", (), {
            "sharpe": 0.0, "composite": 0.0, "max_drawdown": 0.0, "total_return": 0.0,
        })()
        turnover = 0.0
        status = f"crash:{exc.__class__.__name__}"

    elapsed = time.perf_counter() - started
    keys = [k for k in inv_override if k != "_label"]
    if len(keys) == 1:
        param = keys[0]
        val = inv_override[param]
    else:
        param = str(label)
        val = str(inv_override)
    return InvRow(
        param=str(param),
        value=str(val),
        sharpe=float(metrics.sharpe),
        composite=float(metrics.composite),
        max_drawdown=float(metrics.max_drawdown),
        total_return=float(metrics.total_return),
        turnover=turnover,
        backtest_seconds=round(elapsed, 3),
        status=status,
    )


def _worker_eval(val: Any, param: str) -> InvRow:
    eval_bars, interval, features, strat_fp = worker_eval_context()
    override = {param: val}
    # Reuse worker features only when strategy params are unchanged.
    use_feat = features
    if param in strategy.STRATEGY_PARAMS:
        use_feat = None
    elif features is not None and strat_fp is not None:
        base_fp = strategy_params_fingerprint(strategy.STRATEGY_PARAMS)
        if strat_fp != base_fp:
            use_feat = None
    return _eval_inventory(eval_bars, interval, override, features=use_feat)


def sweep_param(param: str, values: list[Any], *, jobs: int = 4) -> list[InvRow]:
    _, eval_bars, interval = load_split_bars()
    base_params = dict(strategy.STRATEGY_PARAMS)
    # Precompute features when the swept knobs are inventory-only.
    shared_features: Features | None = None
    if param not in strategy.STRATEGY_PARAMS:
        shared_features = features_for(eval_bars, base_params)

    tasks = [{param: v} for v in values]
    rows: list[InvRow] = []
    if jobs <= 1 or len(tasks) == 1:
        for t in tasks:
            rows.append(
                _eval_inventory(eval_bars, interval, t, features=shared_features)
            )
        return rows

    init = partial(init_inventory_worker, strategy_params=base_params)
    with ProcessPoolExecutor(
        max_workers=min(jobs, len(tasks)), initializer=init
    ) as pool:
        futs = [pool.submit(_worker_eval, v, param) for v in values]
        for fut in as_completed(futs):
            rows.append(fut.result())
    val_index = {str(v): i for i, v in enumerate(values)}
    rows.sort(key=lambda r: val_index.get(r.value, 0))
    return rows


def _append_results(rows: list[InvRow]) -> None:
    if not RESULTS_PATH.exists():
        RESULTS_PATH.write_text(HEADER, encoding="utf-8")
    with RESULTS_PATH.open("a", encoding="utf-8") as fh:
        for row in rows:
            fh.write(
                f"{row.param}\t{row.value}\t{row.sharpe:.6f}\t{row.composite:.6f}\t"
                f"{row.max_drawdown:.6f}\t{row.total_return:.6f}\t"
                f"{row.turnover:.2f}\t{row.backtest_seconds}\t{row.status}\n"
            )


def _print_table(rows: list[InvRow]) -> None:
    ok = [r for r in rows if r.status == "ok"]
    best = max(ok, key=lambda r: r.sharpe, default=None)
    print(f"{'param':<22} {'value':>12} {'sharpe':>10} {'return':>10} {'turnover':>10}")
    print("-" * 68)
    for row in sorted(ok, key=lambda r: r.sharpe, reverse=True):
        mark = " *" if row is best else ""
        print(
            f"{row.param:<22} {row.value:>12} {row.sharpe:10.4f} "
            f"{row.total_return:10.4f} {row.turnover:10.1f}{mark}"
        )
    if best:
        print(f"\nbest: {best.param}={best.value} sharpe={best.sharpe:.6f}")


def apply_inventory_param(param: str, value: str) -> None:
    import re

    path = STRATEGY_PY
    text = path.read_text(encoding="utf-8")
    target = (
        strategy.INVENTORY_PARAMS
        if param in strategy.INVENTORY_PARAMS
        else strategy.STRATEGY_PARAMS
    )
    if param not in target:
        raise ValueError(f"unknown param: {param}")

    current = target[param]
    if isinstance(current, bool):
        new_val = value.lower() in ("1", "true", "yes")
        pattern = rf'("{re.escape(param)}":\s*)(?:True|False)'
        text, n = re.subn(pattern, rf"\g<1>{new_val}", text, count=1)
        if n:
            path.write_text(text, encoding="utf-8")
            return
        new = f'"{param}": {new_val}'
    elif isinstance(current, int):
        new = f'"{param}": {int(float(value))}'
    elif isinstance(current, float):
        new = f'"{param}": {float(value)}'
    else:
        new = f'"{param}": {value!r}'

    old = (
        f'"{param}": {current!r}'
        if isinstance(current, str)
        else f'"{param}": {current}'
    )
    if old not in text:
        pattern = rf'("{re.escape(param)}":\s*)(?:True|False|\d+\.?\d*|"[^"]*")'
        text, n = re.subn(pattern, rf"\g<1>{new.split(': ', 1)[1]}", text, count=1)
        if n == 0:
            raise RuntimeError(f"could not patch {param}")
    else:
        text = text.replace(old, new, 1)
    path.write_text(text, encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Inventory param sweep")
    parser.add_argument("--param", default="max_inventory")
    parser.add_argument("--values", help="Comma-separated override")
    parser.add_argument("--all", action="store_true")
    parser.add_argument("-j", "--jobs", type=int, default=os.cpu_count() or 4)
    parser.add_argument("--apply-best", metavar="PARAM")
    args = parser.parse_args()

    if args.apply_best:
        lines = RESULTS_PATH.read_text(encoding="utf-8").strip().splitlines()[1:]
        candidates = [
            ln.split("\t")
            for ln in lines
            if ln.startswith(f"{args.apply_best}\t") and ln.split("\t")[8] == "ok"
        ]
        best = max(candidates, key=lambda c: float(c[2]))
        apply_inventory_param(args.apply_best, best[1])
        print(f"applied {args.apply_best}={best[1]}")
        return

    params = list(SWEEP_GRIDS.keys()) if args.all else [args.param]
    for param in params:
        if args.values and param == params[-1]:
            values = [v.strip() for v in args.values.split(",")]
        else:
            values = SWEEP_GRIDS[param]
        rows = sweep_param(param, values, jobs=args.jobs)
        _print_table(rows)
        _append_results(rows)
        print()


if __name__ == "__main__":
    main()
