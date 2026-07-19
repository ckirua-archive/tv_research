# tv_research notebooks

Interactive walkthroughs of the research stack. Run in order or jump to a topic.

| Notebook | Topic |
|----------|--------|
| [00_getting_started.ipynb](00_getting_started.ipynb) | Env, data load, `Bars` |
| [01_ofif_magnets.ipynb](01_ofif_magnets.ipynb) | OFIF imbalance zones |
| [02_kcbands_signal.ipynb](02_kcbands_signal.ipynb) | KCBands + `kc_signal` gate |
| [03_volume_profile_flow.ipynb](03_volume_profile_flow.ipynb) | VP, flow, MTF slices |
| [04_directional_backtest.ipynb](04_directional_backtest.ipynb) | Signals → backtest → metrics |
| [05_inventory_mtf.ipynb](05_inventory_mtf.ipynb) | Inventory MM + HTF OFIF |
| [06_research_workflow.ipynb](06_research_workflow.ipynb) | Eval helpers, results TSV, one-param tweak |

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e python/
pip install -e "python/[notebooks]"   # matplotlib + jupyter
export BINANCE_VISION_DATA_DIR=/path/to/vision/data

cd notebooks
jupyter lab   # or: jupyter notebook
```

Notebooks default to **7 days** of 1m data for speed. Set `lookback_days=90` in a cell to match `prepare.py`.
