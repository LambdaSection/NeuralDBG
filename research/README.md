# Research Scripts

Scripts used to generate training data, train the optional classifier, and reproduce paper post-mortems. They are not required to use the `neuraldbg` package.

| Script | Purpose | Default output |
|---|---|---|
| `export_v5_data.py` | Export training data across families | `data/training/v5_training_data.json` |
| `generate_rnn_training_data.py` | Generate RNN-enriched examples | `data/training/all_archs_train.jsonl` |
| `train_v5.py` | Train the optional Qwen2 + LoRA classifier | `training_config.json` (output directory) |
| `predictive_detector.py` | Tier 3 predictive detector using family profiles | reads `data/healthy_training_profile.json` |
| `scrape_paper_archs.py` | Scrape arXiv architecture configs | `data/paper_arch_configs.json` |
| `evolve.py` | Daily self-evolution pipeline (scrape, fuzz, test, train, report) | `docs/daily_evolution_report.md` |
| `reproduce_post_mortems.py` | Reproduce catalogued bugs and write post-mortems | `docs/post_mortems/` |

## Run

```bash
python research/export_v5_data.py --families all
python research/reproduce_post_mortems.py --all
```

Some scripts optionally call the sibling `Neural-Agent` checkout at `~/Documents/Neural-Agent` when present; NeuralDBG itself does not depend on it.

Results and validation suites live in [`benchmarks/`](../benchmarks/README.md). Tracked datasets live in [`data/`](../data/).
