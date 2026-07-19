"""MTF gate / period discovery for inventory market-making."""

from __future__ import annotations

import importlib
import os
import sys
import time
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any



_REPO = Path(__file__).resolve().parents[2]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from scripts.paths import RESULTS_INVENTORY_DISCOVER, bootstrap  # noqa: E402

bootstrap()

import strategy  # noqa: E402
from scripts.research.sweep_inventory import (  # noqa: E402
    InvRow,
    _append_results,
    _eval_inventory,
    _print_table,
)

RESULTS_PATH = RESULTS_INVENTORY_DISCOVER
HEADER = "hypothesis\tsharpe\tcomposite\tmax_drawdown\ttotal_return\tturnover\tstatus\n"

INVENTORY_HYPOTHESES: list[dict[str, Any]] = [
    {"name": "baseline", "inv": {}, "strat": {}},
    {"name": "mtf_5_only", "inv": {}, "strat": {"mtf_periods": "5"}},
    {"name": "mtf_5_15", "inv": {}, "strat": {"mtf_periods": "5,15"}},
    {"name": "mtf_5_15_60", "inv": {}, "strat": {"mtf_periods": "5,15,60"}},
    {"name": "mtf_15_60", "inv": {}, "strat": {"mtf_periods": "15,60"}},
    {"name": "no_mtf_poc", "inv": {"require_mtf_below_poc": False}},
    {"name": "mtf_va_only", "inv": {
        "require_mtf_below_poc": False, "require_mtf_in_value_area": True,
    }},
    {"name": "mtf_flow_only", "inv": {
        "require_mtf_below_poc": False, "require_mtf_flow_align": True,
    }},
    {"name": "mtf_poc+flow", "inv": {
        "require_mtf_below_poc": True, "require_mtf_flow_align": True,
    }},
    {"name": "mtf_all_gates", "inv": {
        "require_mtf_below_poc": True,
        "require_mtf_in_value_area": True,
        "require_mtf_flow_align": True,
    }},
    {"name": "flow_1m+mtf", "inv": {
        "use_flow_quotes": True, "require_mtf_flow_align": True,
    }},
    {"name": "mtf_ofif_align", "inv": {"require_mtf_ofif_align": True}},
    {"name": "mtf_ofif_touch", "inv": {
        "require_mtf_ofif_align": True, "mtf_ofif_mode": "touch",
    }},
    {"name": "mtf_ofif_quotes", "inv": {"use_mtf_ofif_quotes": True}},
    {"name": "mtf_ofif+flow", "inv": {
        "require_mtf_ofif_align": True, "require_mtf_flow_align": True,
    }},
    {"name": "htf_ofif_only", "inv": {
        "use_ofif_quotes": False, "use_mtf_ofif_quotes": True,
    }},
    {"name": "mtf_ofif_60", "inv": {"require_mtf_ofif_align": True}, "strat": {"mtf_periods": "60"}},
    {"name": "mtf_ofif_15_60", "inv": {"require_mtf_ofif_align": True}, "strat": {"mtf_periods": "15,60"}},
    {"name": "tight_gamma", "inv": {"inventory_skew_gamma": 5.0}},
    {"name": "small_quotes", "inv": {"quote_size": 0.05, "max_inventory": 0.25}},
]


@dataclass(frozen=True, slots=True)
class DiscoverRow:
    hypothesis: str
    sharpe: float
    composite: float
    max_drawdown: float
    total_return: float
    turnover: float
    status: str
    inv_patch: dict[str, Any]
    strat_patch: dict[str, Any]


def _load_eval():
    from scripts.research.eval_cache import load_split_bars

    _, eval_bars, interval = load_split_bars()
    return eval_bars, interval


def discover() -> list[DiscoverRow]:
    importlib.reload(strategy)
    from scripts.research.eval_cache import features_for

    eval_bars, interval = _load_eval()
    base_features = features_for(eval_bars, dict(strategy.STRATEGY_PARAMS))
    rows: list[DiscoverRow] = []

    for hyp in INVENTORY_HYPOTHESES:
        name = str(hyp["name"])
        inv_patch = dict(hyp.get("inv", {}))
        strat_patch = dict(hyp.get("strat", {}))
        merged = {**inv_patch, **strat_patch, "_label": name}
        feats = None if strat_patch else base_features
        row = _eval_inventory(eval_bars, interval, merged, features=feats)

        rows.append(
            DiscoverRow(
                hypothesis=name,
                sharpe=row.sharpe,
                composite=row.composite,
                max_drawdown=row.max_drawdown,
                total_return=row.total_return,
                turnover=row.turnover,
                status=row.status,
                inv_patch=inv_patch,
                strat_patch=strat_patch,
            )
        )

    rows.sort(key=lambda r: r.sharpe, reverse=True)
    return rows


def apply_hypothesis(winner: DiscoverRow) -> None:
    from scripts.research.sweep_inventory import apply_inventory_param

    for k, v in winner.strat_patch.items():
        apply_inventory_param(k, str(v))
    for k, v in winner.inv_patch.items():
        apply_inventory_param(k, str(v).lower() if isinstance(v, bool) else str(v))


def _append_discover(rows: list[DiscoverRow]) -> None:
    if not RESULTS_PATH.exists():
        RESULTS_PATH.write_text(HEADER, encoding="utf-8")
    with RESULTS_PATH.open("a", encoding="utf-8") as fh:
        for row in rows:
            fh.write(
                f"{row.hypothesis}\t{row.sharpe:.6f}\t{row.composite:.6f}\t"
                f"{row.max_drawdown:.6f}\t{row.total_return:.6f}\t"
                f"{row.turnover:.2f}\t{row.status}\n"
            )


def main() -> None:
    t0 = time.perf_counter()
    rows = discover()
    print(f"discovered {len(rows)} MTF inventory hypotheses in {time.perf_counter() - t0:.1f}s\n")
    print(f"{'hypothesis':<22} {'sharpe':>10} {'return':>10} {'turnover':>10}")
    print("-" * 56)
    for row in rows:
        mark = " *" if row is rows[0] else ""
        print(
            f"{row.hypothesis:<22} {row.sharpe:10.4f} "
            f"{row.total_return:10.4f} {row.turnover:10.1f}{mark}"
        )
    _append_discover(rows)


if __name__ == "__main__":
    main()
