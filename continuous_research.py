"""
Continuous autoresearch daemon — MTF inventory market-making on 1m klines.

Runs inventory param sweeps and MTF gate discovery in a loop.

Usage:
  python continuous_research.py --bg
  python continuous_research.py --status
  python continuous_research.py --stop

Env:
  RESEARCH_RANK=sharpe|return|score   (keep/discard metric, default sharpe)
"""

from __future__ import annotations

import argparse
import importlib
import os
import signal
import subprocess
import sys
import time
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

_REPO = Path(__file__).resolve().parent
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from scripts.paths import (  # noqa: E402
    RESEARCH_LOG,
    RESEARCH_PID,
    RESULTS_TSV,
    ROOT,
    bootstrap,
)

bootstrap()

from scripts.research import discover_inventory, sweep_inventory  # noqa: E402
from scripts.research.ranking import rank_label, rank_value  # noqa: E402

import strategy  # noqa: E402

LOG_PATH = RESEARCH_LOG
PID_PATH = RESEARCH_PID

RESULTS_HEADER = (
    "commit\tsharpe\tcomposite\tmax_drawdown\ttotal_return\tturnover\t"
    "score\tstatus\tdescription\n"
)

_STOP = False
_STALE_CYCLES = 0
PLATEAU_THRESHOLD = 8


@dataclass(frozen=True, slots=True)
class BestRow:
    score: float
    sharpe: float
    total_return: float
    turnover: float
    description: str


def _ts() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%d %H:%M:%S UTC")


def _log(msg: str) -> None:
    line = f"[{_ts()}] {msg}"
    print(line, flush=True)
    with LOG_PATH.open("a", encoding="utf-8") as fh:
        fh.write(line + "\n")


def _best_from_results() -> BestRow:
    if not RESULTS_TSV.exists():
        return BestRow(float("-inf"), 0.0, 0.0, 0.0, "")
    best = BestRow(float("-inf"), 0.0, 0.0, 0.0, "")
    for ln in RESULTS_TSV.read_text(encoding="utf-8").strip().splitlines()[1:]:
        parts = ln.split("\t")
        if len(parts) < 6:
            continue
        if len(parts) >= 9:
            if parts[7] == "crash":
                continue
            sharpe = float(parts[1])
            max_dd = float(parts[3])
            ret = float(parts[4])
            turn = float(parts[5])
            score = float(parts[6])
            desc = parts[8]
        else:
            if parts[4] == "crash":
                continue
            sharpe = float(parts[1])
            max_dd = float(parts[3])
            ret, turn = 0.0, 0.0
            score = rank_value(
                sharpe=sharpe, total_return=0.0, turnover=0.0, max_drawdown=max_dd
            )
            desc = parts[5] if len(parts) > 5 else ""
        if score > best.score:
            best = BestRow(score, sharpe, ret, turn, desc)
    return best


def _append_results_tsv(
    commit: str,
    sharpe: float,
    composite: float,
    max_dd: float,
    total_return: float,
    turnover: float,
    description: str,
) -> None:
    score = rank_value(
        sharpe=sharpe,
        total_return=total_return,
        turnover=turnover,
        max_drawdown=max_dd,
    )
    if not RESULTS_TSV.exists():
        RESULTS_TSV.write_text(RESULTS_HEADER, encoding="utf-8")
    with RESULTS_TSV.open("a", encoding="utf-8") as fh:
        fh.write(
            f"{commit}\t{sharpe:.6f}\t{composite:.6f}\t{max_dd:.6f}\t"
            f"{total_return:.6f}\t{turnover:.2f}\t{score:.6f}\t"
            f"keep\t{description}\n"
        )


def _git_commit(message: str) -> str | None:
    subprocess.run(["git", "add", "strategy.py"], cwd=ROOT, check=True)
    r = subprocess.run(
        ["git", "commit", "-m", message], cwd=ROOT, capture_output=True, text=True
    )
    if r.returncode != 0:
        if "nothing to commit" in (r.stdout + r.stderr):
            return None
        raise RuntimeError(r.stderr or r.stdout)
    out = subprocess.run(
        ["git", "rev-parse", "--short", "HEAD"],
        cwd=ROOT, capture_output=True, text=True, check=True,
    )
    return out.stdout.strip()


def _row_rank(row: sweep_inventory.InvRow) -> float:
    return rank_value(
        sharpe=row.sharpe,
        total_return=row.total_return,
        turnover=row.turnover,
        max_drawdown=row.max_drawdown,
    )


def _adaptive_values(param: str) -> list[Any]:
    grid = list(sweep_inventory.SWEEP_GRIDS[param])
    if param in strategy.INVENTORY_PARAMS:
        current = strategy.INVENTORY_PARAMS[param]
    elif param in strategy.STRATEGY_PARAMS:
        current = strategy.STRATEGY_PARAMS[param]
    else:
        return grid

    if isinstance(current, bool) or isinstance(current, str):
        return grid
    if not isinstance(current, (int, float)):
        return grid

    c = float(current)
    extra = [c * f for f in (0.75, 0.85, 0.95, 1.05, 1.15, 1.25)]
    if param == "flow_quote_thresh":
        extra.extend([c + d for d in (-0.02, -0.01, 0.01, 0.02)])
    elif param == "mtf_flow_thresh":
        extra.extend([c + d for d in (-0.005, 0.005, 0.01)])

    merged = grid + extra
    if param in ("inventory_skew_gamma", "vol_quote_scale"):
        return sorted({round(v, 4) for v in merged if v > 0})
    return sorted({round(v, 6) for v in merged if v > 0})


def _inventory_cycle(param: str, jobs: int) -> bool:
    importlib.reload(strategy)
    importlib.reload(sweep_inventory)

    best_before = _best_from_results()
    values = _adaptive_values(param)
    rk = rank_label()

    _log(
        f"inventory sweep {param}: {len(values)} values "
        f"best_{rk}={best_before.score:.6f} mtf={strategy.STRATEGY_PARAMS.get('mtf_periods')}"
    )
    t0 = time.perf_counter()
    rows = sweep_inventory.sweep_param(param, values, jobs=jobs)
    sweep_inventory._append_results(rows)
    ok = [r for r in rows if r.status == "ok"]
    if not ok:
        _log(f"  all failed for {param}")
        return False

    best = max(ok, key=_row_rank)
    best_score = _row_rank(best)
    _log(
        f"  done in {time.perf_counter() - t0:.2f}s — best {best.value} "
        f"sharpe={best.sharpe:.6f} return={best.total_return:.6f} "
        f"turnover={best.turnover:.1f} {rk}={best_score:.6f}"
    )

    if best_score <= best_before.score:
        _log(f"  no improvement vs best ({best_before.score:.6f})")
        return False

    sweep_inventory.apply_inventory_param(param, best.value)
    commit = _git_commit(f"inv:{param}={best.value}")
    if commit:
        _log(
            f"  KEEP commit={commit} {rk}={best_score:.6f} "
            f"return={best.total_return:.6f} turnover={best.turnover:.1f} "
            f"(inv:{param}={best.value})"
        )
        _append_results_tsv(
            commit,
            best.sharpe,
            best.composite,
            best.max_drawdown,
            best.total_return,
            best.turnover,
            f"inv:{param}={best.value}",
        )
        return True

    subprocess.run(["git", "checkout", "--", "strategy.py"], cwd=ROOT, check=True)
    return False


def _mtf_discovery_cycle(jobs: int) -> bool:
    global _STALE_CYCLES
    importlib.reload(strategy)
    importlib.reload(discover_inventory)

    best_before = _best_from_results()
    rk = rank_label()
    _log("MTF inventory discovery cycle")
    t0 = time.perf_counter()
    rows = discover_inventory.discover()
    discover_inventory._append_discover(rows)
    winner = max(
        rows,
        key=lambda r: rank_value(
            sharpe=r.sharpe,
            total_return=r.total_return,
            turnover=r.turnover,
            max_drawdown=r.max_drawdown,
        ),
    )
    win_score = rank_value(
        sharpe=winner.sharpe,
        total_return=winner.total_return,
        turnover=winner.turnover,
        max_drawdown=winner.max_drawdown,
    )
    _log(
        f"  discovery done in {time.perf_counter() - t0:.1f}s — "
        f"winner {winner.hypothesis} {rk}={win_score:.6f} "
        f"return={winner.total_return:.6f} turnover={winner.turnover:.1f}"
    )

    if win_score <= best_before.score:
        _log(f"  no improvement vs best ({best_before.score:.6f})")
        _STALE_CYCLES = 0
        return False

    discover_inventory.apply_hypothesis(winner)
    desc = f"inv_mtf:{winner.hypothesis}"
    commit = _git_commit(desc)
    if commit:
        _log(f"  KEEP commit={commit} {rk}={win_score:.6f} ({desc})")
        _append_results_tsv(
            commit,
            winner.sharpe,
            winner.composite,
            winner.max_drawdown,
            winner.total_return,
            winner.turnover,
            desc,
        )
        return True

    subprocess.run(["git", "checkout", "--", "strategy.py"], cwd=ROOT, check=True)
    return False


def _handle_stop(signum: int, _frame) -> None:
    global _STOP
    _log(f"received signal {signum}, stopping after current cycle")
    _STOP = True


def run_daemon(*, jobs: int, pause_sec: float) -> None:
    global _STALE_CYCLES
    signal.signal(signal.SIGTERM, _handle_stop)
    signal.signal(signal.SIGINT, _handle_stop)

    params = list(sweep_inventory.SWEEP_GRIDS.keys())
    cycle_idx = 0
    _log(
        f"continuous MTF inventory research pid={os.getpid()} jobs={jobs} "
        f"rank={rank_label()} params={params} plateau={PLATEAU_THRESHOLD}"
    )

    while not _STOP:
        if _STALE_CYCLES >= PLATEAU_THRESHOLD:
            try:
                if _mtf_discovery_cycle(jobs):
                    continue
            except Exception as exc:
                _log(f"MTF discovery error: {exc.__class__.__name__}: {exc}")

        param = params[cycle_idx % len(params)]
        cycle_idx += 1
        try:
            improved = _inventory_cycle(param, jobs)
            _STALE_CYCLES = 0 if improved else _STALE_CYCLES + 1
        except Exception as exc:
            _log(f"cycle error {param}: {exc.__class__.__name__}: {exc}")
            _STALE_CYCLES += 1
        if not _STOP and pause_sec > 0:
            time.sleep(pause_sec)

    _log("continuous research stopped")
    PID_PATH.unlink(missing_ok=True)


def _start_background(jobs: int, pause_sec: float) -> None:
    if PID_PATH.exists():
        pid = int(PID_PATH.read_text(encoding="utf-8").strip())
        if Path(f"/proc/{pid}").exists():
            print(f"already running pid={pid}")
            return
        PID_PATH.unlink()

    env = os.environ.copy()
    env.setdefault("STRATEGY_MODE", "inventory")
    if "BINANCE_VISION_DATA_DIR" not in env:
        print(
            "warning: BINANCE_VISION_DATA_DIR unset; "
            "set it in the environment or ~/.env before starting",
            flush=True,
        )
    log_fh = LOG_PATH.open("a", encoding="utf-8")
    proc = subprocess.Popen(
        [sys.executable, __file__, "--jobs", str(jobs), "--pause", str(pause_sec)],
        cwd=ROOT, stdout=log_fh, stderr=subprocess.STDOUT,
        start_new_session=True, env=env,
    )
    PID_PATH.write_text(str(proc.pid), encoding="utf-8")
    print(f"started MTF inventory research pid={proc.pid}")
    print(f"log: {LOG_PATH}")


def _status() -> None:
    if PID_PATH.exists():
        pid = PID_PATH.read_text(encoding="utf-8").strip()
        print(f"pid={pid} running={Path(f'/proc/{pid}').exists()}")
    else:
        print("not running")
    if LOG_PATH.exists():
        print("\n--- last 8 log lines ---")
        for ln in LOG_PATH.read_text(encoding="utf-8").strip().splitlines()[-8:]:
            print(ln)
    best = _best_from_results()
    if best.score > float("-inf"):
        rk = rank_label()
        print(
            f"\nbest {rk}={best.score:.6f} sharpe={best.sharpe:.6f} "
            f"return={best.total_return:.6f} turnover={best.turnover:.1f} ({best.description})"
        )


def _stop() -> None:
    if not PID_PATH.exists():
        print("not running")
        return
    os.kill(int(PID_PATH.read_text(encoding="utf-8").strip()), signal.SIGTERM)
    print("sent SIGTERM")


def main() -> None:
    parser = argparse.ArgumentParser(description="Continuous MTF inventory research")
    parser.add_argument("--bg", action="store_true")
    parser.add_argument("--status", action="store_true")
    parser.add_argument("--stop", action="store_true")
    parser.add_argument("-j", "--jobs", type=int, default=min(8, os.cpu_count() or 4))
    parser.add_argument("--pause", type=float, default=2.0)
    args = parser.parse_args()

    if args.status:
        _status()
        return
    if args.stop:
        _stop()
        return
    if args.bg:
        _start_background(args.jobs, args.pause)
        return

    PID_PATH.write_text(str(os.getpid()), encoding="utf-8")
    try:
        run_daemon(jobs=args.jobs, pause_sec=args.pause)
    finally:
        PID_PATH.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
