"""Shared repo paths — single source for scripts and the continuous daemon."""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PYTHON_SRC = ROOT / "python" / "src"
STRATEGY_PY = ROOT / "strategy.py"
RESULTS_DIR = ROOT / "results"

RESULTS_DIR.mkdir(parents=True, exist_ok=True)

# Commit log (continuous daemon)
RESULTS_TSV = RESULTS_DIR / "results.tsv"

# Sweep / discovery outputs
RESULTS_SWEEP = RESULTS_DIR / "results_sweep.tsv"
RESULTS_FEATURES = RESULTS_DIR / "results_features.tsv"
RESULTS_INVENTORY = RESULTS_DIR / "results_inventory.tsv"
RESULTS_INVENTORY_DISCOVER = RESULTS_DIR / "results_inventory_discover.tsv"
RESULTS_INTERVALS = RESULTS_DIR / "results_intervals.tsv"

# Runtime
RESEARCH_LOG = RESULTS_DIR / "research.log"
RESEARCH_PID = RESULTS_DIR / "research.pid"
RUN_LOG = RESULTS_DIR / "run.log"


def setup_import_paths() -> None:
    """Ensure repo root (strategy) and package src are importable."""
    import sys

    root_s = str(ROOT)
    src_s = str(PYTHON_SRC)
    if root_s not in sys.path:
        sys.path.insert(0, root_s)
    if src_s not in sys.path:
        sys.path.insert(0, src_s)


def bootstrap() -> None:
    """Import paths + load ``~/.env`` (call once at script entry)."""
    import os

    from dotenv import load_dotenv

    setup_import_paths()
    load_dotenv(os.path.expanduser("~/.env"))
