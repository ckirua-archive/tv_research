# tv_research autoresearch

Autonomous strategy experiments on Binance USDM klines.

> **Human docs:** [docs/README.md](docs/README.md) · **Timeline:** [docs/JOURNAL.md](docs/JOURNAL.md) · **Commands:** [docs/OPERATIONS.md](docs/OPERATIONS.md)

## Setup

1. **Run tag** (e.g. `jun12`). Branch `autoresearch/<tag>`.
2. **Read:** `README.md`, `docs/ARCHITECTURE.md`, `prepare.py`, `strategy.py`.
3. **Data:** `BINANCE_VISION_DATA_DIR` in `~/.env`.
4. **Results:** `results/results.tsv` (header only at init; gitignored).

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e python/
export BINANCE_VISION_DATA_DIR=/path/to/data
```

## Research modes

### A — Directional (original)

```bash
STRATEGY_MODE=directional python prepare.py
```

- Edit **`strategy.py` only** (`STRATEGY_PARAMS`, `FEATURE_GATES`, `generate_signals`).
- One hypothesis per commit.
- Metric: sharpe on OOS eval slice (`prepare.py`).

### B — Inventory MTF (current default)

```bash
python continuous_research.py --bg
```

- **`generate_inventory_targets()`** + MTF features from 1m resample.
- Daemon sweeps `INVENTORY_PARAMS` + `mtf_periods`; discovery batch for gates.
- Commits on improvement to `results/results.tsv`.

## Methodology

Each experiment states a **hypothesis** in the commit message. Prefer **one** change:

| Change type | Example | Where |
|-------------|---------|--------|
| Param | `quote_size` for fill granularity | `INVENTORY_PARAMS` / `STRATEGY_PARAMS` |
| Gate | MTF flow must align before bid | `INVENTORY_PARAMS` |
| Feature | HTF OFIF as quote trigger | `use_mtf_ofif_quotes` |

**Do not** blindly sweep many unrelated knobs in one commit. Use `scripts/research/sweep_*.py` for batch search; apply winner as one commit.

## Fixed constraints

- **Do not modify** `prepare.py` (fees, split, metrics).
- No new dependencies without approval.
- Time budget: `MAX_BACKTEST_SECONDS` in `prepare.py` (120s).

## Output

Metrics from `prepare.py` or inventory eval. Log commits to `results/results.tsv`:

```
commit	sharpe	composite	max_drawdown	status	description
```

## Batch tools

| Script | Use when |
|--------|----------|
| `scripts/legacy/sweep_params.py` | Directional param plateau |
| `scripts/legacy/discover_features.py` | VP / flow gates |
| `scripts/research/sweep_inventory.py` | Inventory / MTF params |
| `scripts/research/discover_inventory.py` | MTF / OFIF hypotheses |

## Phase 2 (deferred)

Tick + book data for quote-level MM; ML on MTF feature matrix; portfolio of sleeves.
