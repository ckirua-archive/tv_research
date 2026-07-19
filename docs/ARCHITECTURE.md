# Architecture

## Overview

`tv_research` backtests **OFIF + KCBands** strategies on **Binance USDM klines** (default: BTCUSDT 1m, 90-day lookback). Execution is always on **1m bars**; higher timeframes are built by **resampling** 1m klines (no separate 5m/15m files).

Two strategy modes share the same feature pipeline:

| Mode | Entry point | Output | Status |
|------|-------------|--------|--------|
| **Directional** | `prepare.py` → `generate_signals()` | int8 {-1, 0, +1} | Original autoresearch path |
| **Inventory MM** | `generate_inventory_targets()` | float targets in [-max, +max] | **Active** — best sharpe ~28 (HTF OFIF) |

## Directory layout

```
tv_research/
├── prepare.py              # Immutable harness (directional backtest)
├── strategy.py             # Mutable params, gates, signal logic
├── continuous_research.py  # MTF inventory daemon (start here)
├── program.md              # Autoresearch rules
├── docs/                   # Human docs (you are here)
├── results/                # All TSV + runtime logs (gitignored)
├── scripts/
│   ├── paths.py            # Shared ROOT / results paths
│   └── research/           # Sweeps, discovery, probes
└── python/src/tv_research/ # Package: bars, data, indicators, sim (Cython)
```

## Data flow

```mermaid
flowchart LR
  Klines[1m Vision klines] --> Loader[data.loader]
  Loader --> Bars[Bars]
  Bars --> Features[compute_features]
  Features --> Strategy[strategy.py]
  Strategy --> Dir[generate_signals]
  Strategy --> Inv[generate_inventory_targets]
  Dir --> Engine[sim/engine]
  Inv --> InvEngine[sim/inventory_engine]
  Engine --> Metrics[metrics]
  InvEngine --> Metrics
```

## Feature layers (1m native)

Computed in `python/src/tv_research/core/features.py`:

| Layer | Module | Role |
|-------|--------|------|
| **OFIF** | `_ofif.pyx` | 3-bar imbalance zones (“magnets”) |
| **KCBands** | `_atr.pyx`, `kcbands.py` | Band position + signal gate |
| **Volume profile** | `_volume_profile.pyx` | POC, VAH, VAL, value area |
| **Flow / vol** | `flow_vol.py` | Taker-buy EMA, vol ratio |
| **MTF** | `mtf.py` | Resample 1m→N, VP + flow + **OFIF**, align back |

## MTF (multi-timeframe)

`indicators/mtf.py` buckets consecutive 1m bars into 5 / 15 / 60m (configurable via `STRATEGY_PARAMS["mtf_periods"]`).

Each `MtfSlice` (per period) exposes on every 1m bar:

- Volume profile: `poc`, `below_poc`, `in_value_area`
- Flow: `flow_ema`, `vol_ratio`
- OFIF: `ofif_touch_bottom/top`, `ofif_bottom/top_active`

**Strategy use (current winner: `htf_ofif_only`):**

- **1m OFIF** — off (`use_ofif_quotes=False`)
- **HTF OFIF** — primary quote triggers (`use_mtf_ofif_quotes=True`)
- **1m + MTF flow** — extra triggers / gates
- **MTF gates** — flow align on; POC gates off (over-filter)

## Inventory market-making model

`generate_inventory_targets()` in `strategy.py`:

1. Quote on HTF OFIF magnets + optional 1m flow; MTF flow gates
2. Apply MTF gates (flow, POC, OFIF alignment)
3. Skew inventory toward flat (Avellaneda–Stoikov lite) using `inventory_skew_gamma` and vol

Simulated in `sim/inventory_engine.py` (Cython): partial fills, fees on turnover.

## Research tooling

| Script | Role |
|--------|------|
| `continuous_research.py` | Daemon: param sweeps → plateau → MTF discovery |
| `scripts/research/sweep_inventory.py` | Batch inventory param grid |
| `scripts/research/discover_inventory.py` | MTF / gate hypotheses |
| `scripts/legacy/sweep_params.py` | Directional param sweeps (legacy) |
| `scripts/legacy/discover_features.py` | VP / flow gate discovery (legacy) |
| `scripts/research/probe_mtf_corr.py` | Feature correlation matrix |

## Phase 2 (planned)

- Tick + order book data for true quote-level MM
- ML on exported MTF feature matrix
- Portfolio of multiple strategy sleeves (high vs low turnover)
