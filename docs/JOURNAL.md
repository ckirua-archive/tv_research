# Research journal

Chronological log on branch **`autoresearch/jun12`** (Jun 2026).  
Raw commit log: `results/results.tsv`.

---

## Current snapshot (Jun 12, 2026)

**Daemon:** stopped.

**One-command eval:**

```bash
python prepare.py                              # inventory (default)
STRATEGY_MODE=inventory python prepare.py
INVENTORY_PRESET=signal_farm python prepare.py   # high turnover sleeve
```

| Model | Sharpe | Return | Turnover |
|-------|--------|--------|----------|
| **Inventory (htf_ofif / default)** | **28.26** | **+8.4%** | **~29** |
| signal_farm preset | 23.1 | +36.0% | ~136 |
| Directional (`prepare.py`) | 3.27 | +0.2% | ~6 |

**Winning idea:** quote from **HTF OFIF magnets only** (15m + 60m), not 1m zone touches.  
1m flow + MTF flow gate still on; small `max_inventory` (~0.11) after sweep.

**Where to look:**

| What | Path |
|------|------|
| Live params | `strategy.py` → `INVENTORY_PARAMS` |
| Commit history | `results/results.tsv` |
| Sweep history | `results/results_inventory.tsv` |
| Gate experiments | `results/results_inventory_discover.tsv` |
| Daemon log | `results/research.log` |

---

## Phase 0 — Baseline directional (OFIF + KCBands)

**Goal:** Karpathy-style autoresearch on `strategy.py` only via `prepare.py`.

- Started from broken baseline (negative sharpe, sparse trades).
- Batch **KC signal min strength** sweeps (`sweep_params.py`) instead of one commit per value.
- Best directional OOS: **sharpe ~3.27**, return ~+0.2%, ~6 trades.
- Winning hypothesis: volume profile **`vp_lookback=240`** + gates `below_poc`, `buy_imbalance`, `in_value_area`.

**Lesson:** Sharpe alone misleading with very few trades; always check `total_return` and trade count.

---

## Phase 1 — Feature discovery

Added Cython **volume profile** + **flow/vol** features (`flow_vol.py`, `_volume_profile.pyx`).

- `discover_features.py` batch-tested VP gates.
- Breakthrough: **`below_poc + buy_imbalance`** → first positive sharpe (~0.86) before VP lookback tuning.

---

## Phase 2 — Inventory / market-making

Pivoted from full in/out signals to **fractional inventory targets**:

- `generate_inventory_targets()` — OFIF quotes + flow + vol skew
- `inventory_engine` — turnover-aware sim with fees
- Initial tuned config (OFIF only): sharpe ~**3.99**, return ~+5%

---

## Phase 3 — Continuous research

Replaced periodic agent loops with **`continuous_research.py`** daemon:

- Rotates inventory param sweeps (adaptive grid around current value)
- After **8 stale cycles** → `discover_inventory.py` MTF gate batch
- Commits to `strategy.py` when sharpe beats `results/results.tsv` best

---

## Phase 4 — MTF from 1m klines

**No separate interval files** — resample 1m → 5/15/60m for HTF features.

- MTF **flow alignment** helped; MTF **below POC on all periods** over-filtered.
- **`mtf_periods=15,60`** beat including 5m (5m-only hurt badly).
- **`require_mtf_below_poc=False`**, **`require_mtf_flow_align=True`**

| Milestone | Sharpe | Return | Notes |
|-----------|--------|--------|-------|
| inv max_inventory=0.425 | 6.64 | +7% | First inventory keep |
| mtf 15,60 | 10.33 | +12% | Dropped 5m |
| flow_1m + mtf | 20.43 | +26% | High turnover ~114 |

---

## Phase 5 — MTF OFIF magnets

OFIF zones on each HTF, aligned back to 1m (`MtfSlice`: touch + active flags).

New inventory params:

- `require_mtf_ofif_align` — gate bids/asks on HTF magnets
- `use_mtf_ofif_quotes` — HTF magnets as quote triggers
- `mtf_ofif_mode` — `active` vs `touch`

Discovery (eval slice):

| Hypothesis | Sharpe | Turnover | Takeaway |
|------------|--------|----------|----------|
| mtf_ofif_quotes | ~24 | ~115 | Max signal density; high turnover |
| **htf_ofif_only** | **~28** | **~29** | **Winner** — drop 1m OFIF, HTF magnets only |
| mtf_ofif_align (gate) | ~7 | ~5 | Ultra-low turnover sleeve |
| mtf_ofif_60 | ~12 | ~6 | 60m-only filter |

**Correlation** (`probe_mtf_corr.py`):

- POC position overlaps across TFs (r≈0.83 for 1m↔15m `below_poc`)
- OFIF magnets **mostly independent** across TFs → keep MTF OFIF, don’t stack POC gates

Continuous loop then tuned **`max_inventory`** down (0.425 → 0.11) and enabled **`use_mtf_ofif_quotes`**.

---

## Phase 6 — Repo organization

Clean layout for humans + daemon:

- `docs/` — architecture, journal, operations
- `scripts/research/` — sweeps, discovery, probes
- `scripts/paths.py` — shared paths
- `results/` — all TSV + `research.log` (gitignored)

---

## Current defaults (`strategy.py`)

**Directional gates:** KC signal, value area, below POC, buy imbalance  

**Inventory (HTF OFIF winner):**

```text
max_inventory=0.105469
use_ofif_quotes=False          # 1m OFIF off
use_mtf_ofif_quotes=True       # 15m+60m OFIF on
use_flow_quotes=True
require_mtf_flow_align=True
require_mtf_below_poc=False
mtf_periods=15,60
```

---

## Open threads

See **[.plan.md](.plan.md)** for the full phased roadmap. Summary:

1. **Phase 1** — `prepare.py` inventory mode + return/turnover ranking
2. **Phase 2** — MTF feature export + ablation (ML prep)
3. **Phase 3** — Three strategy sleeves + portfolio sim
4. **Phase 4** — Tick + book quote-level MM

---

## How to resume

```bash
python -m venv .venv && source .venv/bin/activate
cd /path/to/tv_research
export BINANCE_VISION_DATA_DIR=/path/to/vision/data
python continuous_research.py --bg -j 4
python continuous_research.py --status
```

Stop: `python continuous_research.py --stop`

---

## Cleanup (Jul 2026)

- Restored `tv_research.data.loader` (Vision ZIP → parquet → `Bars`)
- Default `STRATEGY_MODE=inventory`; legacy directional sweeps under `scripts/legacy/`
- Shared `scripts.paths.bootstrap()`; bar/feature cache for inventory sweeps
- Dropped tracked Cython `.so` / generated `.c` from git

---

*Update the **Current snapshot** section when a new best lands in `results/results.tsv`.*
