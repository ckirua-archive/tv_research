# Results directory

Runtime outputs and experiment logs. **Not committed to git** (except this README).

| File | Written by | Description |
|------|------------|-------------|
| `results.tsv` | `continuous_research.py` | Best commits: sharpe, return, turnover, score, description |
| `features_*.npz` | `export_mtf_features.py` | MTF feature matrix for ML |
| `results_inventory.tsv` | `sweep_inventory.py` | Full inventory param sweep history |
| `results_inventory_discover.tsv` | `discover_inventory.py` | MTF / gate hypothesis batch results |
| `results_sweep.tsv` | `sweep_params.py` | Directional param sweeps |
| `results_features.tsv` | `discover_features.py` | Feature gate discovery |
| `results_intervals.tsv` | `sweep_intervals.py` | Cross-interval comparison |
| `research.log` | Continuous daemon | Timestamped cycle log |
| `research.pid` | Continuous daemon | Background process id |
| `run.log` | Manual `prepare.py` runs | Last directional backtest stdout |

Quick check:

```bash
tail -f results/research.log
python continuous_research.py --status
tail -5 results/results.tsv
```
