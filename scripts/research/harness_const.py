"""Harness constants shared by prepare.py and research scripts.

Keep fee / split / metric weights here so eval helpers avoid circular imports
from prepare.py while preserving identical semantics.
"""

from __future__ import annotations

FEE_BPS = 4.0
SLIPPAGE_BPS = 0.0
EVAL_FRACTION = 0.20
MAX_BACKTEST_SECONDS = 120.0
COMPOSITE_DRAWDOWN_WEIGHT = 0.5
