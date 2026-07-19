# Scripts

| Path | Purpose |
|------|---------|
| `paths.py` | Shared `ROOT`, `results/` paths + `bootstrap()` |
| `research/sweep_inventory.py` | Inventory / MTF param sweeps |
| `research/discover_inventory.py` | MTF gate & OFIF hypothesis batch |
| `research/sweep_intervals.py` | Compare 1m / 5m / 15m / 1h |
| `research/probe_inventory.py` | Directional vs inventory compare |
| `research/probe_mtf_corr.py` | MTF feature correlation matrix |
| `research/export_mtf_features.py` | Export 1m+MTF feature matrix (.npz) |
| `research/ranking.py` | Keep/discard ranking for continuous loop |
| `research/eval.py` | Shared eval used by prepare.py |
| `research/eval_cache.py` | Shared bars/features cache for sweeps |
| `legacy/sweep_params.py` | Directional param sweeps |
| `legacy/discover_features.py` | VP / flow gate discovery |

Run from repo root:

```bash
python scripts/research/discover_inventory.py
```

The continuous daemon lives at repo root: `python continuous_research.py`.
