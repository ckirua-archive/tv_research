# Operations

## Environment

```bash
python -m venv .venv && source .venv/bin/activate
cd /path/to/tv_research
pip install -e python/   # (re)build Cython extensions after .pyx changes

export BINANCE_VISION_DATA_DIR=/path/to/vision/data   # required
export KLINE_SYMBOL=BTCUSDT
export KLINE_INTERVAL=1m
export KLINE_LOOKBACK_DAYS=90
```

Config also loads from `~/.env`.

### Data layout

`BINANCE_VISION_DATA_DIR` holds a Vision USDM daily kline cache:

```text
{BINANCE_VISION_DATA_DIR}/futures/um/daily/klines/{SYMBOL}/{interval}/
  {SYMBOL}-{interval}-{YYYY-MM-DD}.parquet
```

`python -m tv_research ensure` downloads missing days from `data.binance.vision`
(ZIP CSV → parquet). `load_bars` calls ensure automatically.

## Strategy mode & ranking

```bash
python prepare.py                              # inventory MM (default)
STRATEGY_MODE=directional python prepare.py    # legacy signals
INVENTORY_PRESET=htf_ofif|signal_farm|low_gate # inventory sleeves

RESEARCH_RANK=sharpe|return|score              # daemon keep metric
RESEARCH_TURNOVER_PENALTY=0.001                # optional, score mode
```

## Continuous research (primary)

```bash
# Start daemon (background)
python continuous_research.py --bg -j 4 --pause 2

# Status + last log lines + best sharpe
python continuous_research.py --status

# Stop gracefully
python continuous_research.py --stop
```

**Logs:** `results/research.log`  
**PID:** `results/research.pid`  
**Commit log:** `results/results.tsv`

The daemon sweeps inventory params, then runs MTF discovery after 8 plateau cycles.

## Manual backtests

```bash
# Inventory (default harness)
python prepare.py | tee results/run.log

# Compare directional vs inventory
python scripts/research/probe_inventory.py
python scripts/research/probe_inventory.py --sweep

# MTF feature correlation / feature export
python scripts/research/probe_mtf_corr.py
python scripts/research/export_mtf_features.py   # → results/features_*.npz
```

## Batch sweeps & discovery

```bash
# Inventory params
python scripts/research/sweep_inventory.py --param max_inventory -j 4
python scripts/research/sweep_inventory.py --all

# MTF / gate hypotheses (one shot)
python scripts/research/discover_inventory.py

# Legacy directional sweeps
python scripts/legacy/sweep_params.py --param kc_signal_min_strength
python scripts/legacy/discover_features.py

# Cross-interval comparison
python scripts/research/sweep_intervals.py
```

Apply best from a sweep TSV:

```bash
python scripts/research/sweep_inventory.py --apply-best quote_size
```

## Reading results

| File | Contents |
|------|----------|
| `results/results.tsv` | Git commits kept by continuous daemon |
| `results/results_inventory.tsv` | Every inventory sweep row |
| `results/results_inventory_discover.tsv` | MTF / gate hypothesis runs |
| `results/results_sweep.tsv` | Directional param sweeps |
| `results/results_features.tsv` | Feature gate discovery |

## Repo hygiene

- **Edit for experiments:** `strategy.py` only (daemon auto-commits on improvement)
- **Do not edit:** `prepare.py` fees/split/metrics
- **Outputs:** all under `results/` (gitignored except `results/README.md`)
- **Docs:** update `docs/JOURNAL.md` when you finish a research phase

## Troubleshooting

| Symptom | Fix |
|---------|-----|
| Daemon “already running” but dead | `rm results/research.pid` |
| Pickling error in sweep | Use `-j 1` or ensure workers use module-level functions |
| Cython import error | `pip install -e python/` from repo root |
| Empty metrics | Check `BINANCE_VISION_DATA_DIR` and symbol/date range |
| Missing data dir | Set `BINANCE_VISION_DATA_DIR`; run `python -m tv_research ensure` |
