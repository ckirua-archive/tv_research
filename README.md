# tv_research

OFIF + KCBands research on Binance USDM klines — directional backtests and **MTF inventory market-making** with a continuous autoresearch daemon.

**Stack:** numpy + pyarrow (no pandas), Cython (`_ofif`, `_atr`, `_volume_profile`, `_engine`, `_inventory_engine`).

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate
cd /path/to/tv_research
pip install -e python/

export BINANCE_VISION_DATA_DIR=/path/to/vision/data
python continuous_research.py --bg -j 4    # start research daemon
python continuous_research.py --status     # check progress
```

Inventory eval (default): `python prepare.py`  
Directional baseline: `STRATEGY_MODE=directional python prepare.py`

## Documentation

| Doc | What |
|-----|------|
| **[.plan.md](.plan.md)** | **Roadmap & todos** — phased plan to proceed |
| **[docs/README.md](docs/README.md)** | Doc index |
| [docs/JOURNAL.md](docs/JOURNAL.md) | Research timeline + current snapshot |
| [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) | System design, MTF, inventory model |
| [docs/OPERATIONS.md](docs/OPERATIONS.md) | Commands & troubleshooting |
| [program.md](program.md) | Autoresearch agent rules |

## Layout

| Path | Role |
|------|------|
| `prepare.py` | Immutable harness — do not edit fees/split |
| `strategy.py` | Params, gates, signals — **experiment target** |
| `continuous_research.py` | MTF inventory daemon |
| `scripts/research/` | Sweeps, discovery, probes |
| `scripts/legacy/` | Directional param/feature sweeps |
| `results/` | TSV logs + `research.log` (gitignored) |
| `notebooks/` | Jupyter walkthroughs — indicators → backtest → research loop |
| `python/src/tv_research/` | Bars, data loader, indicators, sim |

## Current research mode

**1m execution**, **MTF features** from resampled klines (15m + 60m):

- Volume profile, flow, **OFIF magnets** on each timeframe
- **Best so far:** HTF OFIF-only inventory MM — sharpe **28.3**, return **+8.4%**, turnover **~29** (OOS eval)
- Directional baseline still available via `STRATEGY_MODE=directional` (sharpe ~3.3)

Continuous loop: param sweeps → MTF discovery on plateau. See [docs/JOURNAL.md](docs/JOURNAL.md) for the research timeline.

## Phase 2 (planned)

Tick/order book quotes, ML feature export, multi-strategy portfolio.
