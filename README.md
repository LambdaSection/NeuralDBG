# NeuralDBG

**Causal debugging for PyTorch training.** NeuralDBG hooks into your training loop, turns training dynamics into semantic events, and builds causal chains that point to the layer and step where a run started to fail.

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/downloads/)
[![PyPI](https://img.shields.io/pypi/v/neuraldbg.svg)](https://pypi.org/project/neuraldbg/)
[![CI](https://github.com/LambdaSection/NeuralDBG/actions/workflows/ci.yml/badge.svg)](https://github.com/LambdaSection/NeuralDBG/actions/workflows/ci.yml)
[![Docs](https://img.shields.io/badge/docs-GitHub%20Pages-blue)](https://lambdasection.github.io/NeuralDBG/)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/LambdaSection/NeuralDBG/blob/main/notebooks/quickstart.ipynb)
[![Lightning](https://img.shields.io/badge/-Lightning-792ee5?logo=pytorchlightning&logoColor=white)](https://lightning.ai)
[![W&B](https://img.shields.io/badge/-W%26B-FFCC00?logo=weightsandbiases&logoColor=black)](https://wandb.ai)

![NeuralDBG logo](docs/assets/neuraldbg-logo.svg)

NeuralDBG is a local-first, MIT-licensed Python library. Wrap any `nn.Module` with `NeuralDbg`, keep your training loop, and get structured diagnostics when things go wrong:

- **Semantic events** captured from forward and backward hooks: gradient health, activation regimes, optimizer stability, data anomalies, sample independence.
- **Causal chains** linking a root cause to its final symptom across layers and steps (`explain_causal()`).
- **Ranked hypotheses** with layer and step localization (`explain_failure()`, `get_causal_hypotheses()`, `get_root_causes()`).
- **Diagnostic exports** for the zero-dependency Aquarium viewer (`export_aquarium_package()`) and Mermaid causal graphs (`export_mermaid_causal_graph()`).
- **The causal engine is bundled** in the package under the same MIT license — there is no separate proprietary package to install.

## Why NeuralDBG

| | Metrics dashboards (TensorBoard, W&B, MLflow) | NeuralDBG |
|---|---|---|
| What you see | Curves of loss and metrics | Semantic events and causal chains |
| Question answered | *When* did the loss spike? | *Why* did it spike, and where did it start? |
| Localization | You inspect layers manually | Layer and step are reported in the hypothesis |
| Integration | Separate dashboard | One context manager around your model |

> TensorBoard tells you *when* it failed. NeuralDBG tells you *why*.

## Installation

```bash
pip install neuraldbg
```

Requirements: Python 3.11+ and PyTorch 2.0+. Optional integrations:

```bash
pip install "neuraldbg[integrations]"  # Weights & Biases callback + PyTorch Lightning callback
```

See the [PyTorch compatibility matrix](docs/PYTORCH_SUPPORT.md) for the tested versions.

## Quickstart

```python
import torch
import torch.nn as nn
from neuraldbg import NeuralDbg

torch.manual_seed(0)
model = nn.Sequential(nn.Linear(10, 8), nn.Tanh(), nn.Linear(8, 1))
optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
criterion = nn.MSELoss()
x, y = torch.randn(16, 10), torch.randn(16, 1)

with NeuralDbg(model, family="MLP") as dbg:
    for step in range(15):
        optimizer.zero_grad()
        if step == 3:  # injected failure: shrink weights to force vanishing gradients
            with torch.no_grad():
                for p in model.parameters():
                    p.mul_(1e-4)
        outputs = model(x)
        loss = criterion(outputs, y)
        loss.backward()
        dbg.record_loss(loss.item())
        optimizer.step()
        dbg.step_iteration()

for hypothesis in dbg.get_causal_hypotheses()[:3]:
    print(f"{hypothesis.confidence:.2f}  {hypothesis.description}")
```

The snippet injects a vanishing-gradient failure at step 3 so it prints hypotheses. On a healthy run, `get_causal_hypotheses()` can return an empty list.

- Interactive failure demo: `python examples/quickstart_interactive.py`
- Walkthrough: [Debug your PyTorch training in 30 seconds](docs/tutorials/debug_pytorch_30s.md)
- Colab notebook: [notebooks/quickstart.ipynb](notebooks/quickstart.ipynb)
- Zero-dependency HTML viewer: [docs/aquarium.html](docs/aquarium.html)

## What it detects

| Failure family | Examples | Triggered by |
|---|---|---|
| `gradient_health_transition` | Vanishing, exploding, saturated gradients | Backward hooks |
| `activation_regime_shift` | Dead neurons, saturated activations | Forward hooks |
| `optimizer_instability` | Loss plateaus, spikes, divergence | `dbg.record_loss()` |
| `data_anomaly` | NaN, Inf, distribution shift in inputs | Forward hooks |
| `sample_independence_violation` | Cross-sample contamination | `dbg.record_sample_independence_violation()` |

`dbg.explain_failure(failure_type)` accepts the failure keys `vanishing_gradients`, `exploding_gradients`, `dead_neurons`, `saturated_activations`, `optimizer_instability`, and `data_anomaly`.

## API overview

| API | Purpose |
|---|---|
| `NeuralDbg(model, family=None, strict_mode=False)` | Context manager that installs forward/backward hooks on your model |
| `dbg.record_loss(value)` | Feed the training loss for optimizer instability detection |
| `dbg.step_iteration()` | Increment the internal step counter and run post-backward checks |
| `dbg.explain_failure(failure_type)` | Ranked causal hypotheses for a failure family |
| `dbg.explain_causal()` | Directed causal chains built from captured events |
| `dbg.get_causal_hypotheses()` / `dbg.get_root_causes()` | Hypotheses and root-cause candidates |
| `dbg.trace_causal_chain(event_type)` / `dbg.detect_coupled_failures()` | Chain tracing and coupled-failure detection |
| `dbg.register_composite_hook(module)` | Instrument composite modules such as `nn.MultiheadAttention` |
| `dbg.export_aquarium_package(path)` / `dbg.export_mermaid_causal_graph()` | Diagnostic exports |
| `dbg.get_events()` / `dbg.dump_events()` | Captured events as objects or JSON-serializable dicts |

`family` calibrates thresholds for an architecture family (for example `MLP`, `CNN`, `RNN`, `TF`, `Hybrid`, `ResNet`, `ViT`, `LLM`). `strict_mode=True` raises thresholds to reduce false positives.

## Integrations

| Integration | Import | Usage |
|---|---|---|
| Weights & Biases | `from neuraldbg.integrations.wandb import NeuralDBGCallback` | `with NeuralDBGCallback(model, family="Transformer") as cb: ... cb.step(loss)` |
| PyTorch Lightning | `from neuraldbg.integrations.lightning import NeuralDBGLightningCallback` | `pl.Trainer(callbacks=[NeuralDBGLightningCallback(family="Transformer")])` |
| AirLLM | `from neuraldbg.integrations.airllm import AirLLMObserver` | `with AirLLMObserver(airllm_wrapper=model) as obs: ... obs.report()` |

The W&B and Lightning callbacks are optional extras. `AirLLMObserver` is a non-intrusive observer for layer-streamed inference (it never installs auto-hooks on a model living on `meta`); AirLLM itself is optional.

## Command line

```bash
neuraldbg run train.py                                # auto-inject NeuralDBG hooks and print a report
neuraldbg run train.py --export aquarium.json         # also export events for Aquarium
neuraldbg run train.py --dry-run                      # show the injected code without running
```

## NeuralPrune

`neuraldbg.prune.NeuralPrune` is a non-destructive redundancy diagnostic that reports dead neurons, dead MoE experts, low-rank or static weights, and quantization opportunities without modifying your model.

## Validation and benchmarks

Every number below is backed by a committed artifact or reproducible command. Historical and superseded claims live in [CHANGELOG.md](CHANGELOG.md).

- **Public synthetic benchmark** — 5 scenarios scored on detection, localization, and step accuracy; the committed [benchmark_public/results.json](benchmark_public/results.json) reports 1.0 for all three metrics. Reproduce with `python -m benchmark_public.run` (see [benchmark_public/README.md](benchmark_public/README.md)).
- **Combinatorial stress sweep** — the committed `--quick` sweep (50 configurations x 6 injected bugs = 300 runs) in [benchmarks/results/combinatorial_results.json](benchmarks/results/combinatorial_results.json) reports 286/300 detections (95.3%). Run `python benchmarks/validate_combinatorial.py --full` for the 200-configuration sweep.
- **Black-swan runs** — [benchmarks/results/blackswan_results.json](benchmarks/results/blackswan_results.json) reports 104/108 (96.3%) and [benchmarks/results/blackswan_tier2_results.json](benchmarks/results/blackswan_tier2_results.json) reports 94.4%.
- **Real-bug post-mortems** — reproduced PyTorch and Hugging Face failures are documented in [docs/blog/README.md](docs/blog/README.md) and tracked in [docs/SOLUTIONS.md](docs/SOLUTIONS.md).

## Documentation

The documentation index is [docs/README.md](docs/README.md). Start with:

- [Newcomer guide: LambdaSection, Enter Real AI and NeuralSuite](docs/ONBOARDING.md)
- [Tutorial: debug your PyTorch training in 30 seconds](docs/tutorials/debug_pytorch_30s.md)
- [PyTorch compatibility](docs/PYTORCH_SUPPORT.md)
- [Architecture and logic graph](docs/architecture/logic_graph.md)
- [Inference flow](docs/architecture/INFERENCE_FLOW.md)
- [Dogfooding scenarios](docs/PHASE2_DOGFOODING.md)
- [Black-swan architecture catalog](docs/black_swan_catalog.md)
- [Blog and post-mortems](docs/blog/README.md)
- [Public benchmark](benchmark_public/README.md)
- [Benchmark and validation suites](benchmarks/README.md)
- [Research scripts](research/README.md)
- [Changelog](CHANGELOG.md)
- [Public roadmap](ROADMAP.md)

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md). Every user-visible change updates `README.md`, `CHANGELOG.md` under `[Unreleased]`, and the relevant page in `docs/` in the same pull request. Link and version consistency are checked by `pytest tests/unit/test_docs_consistency.py`.

- [Governance](GOVERNANCE.md)
- [Security policy](SECURITY.md)
- [Code of conduct](CODE_OF_CONDUCT.md)

## License

MIT License — see [LICENSE.md](LICENSE.md).

## Citation

```bibtex
@misc{neuraldbg2026,
  title={NeuralDBG: A Causal Inference Engine for Deep Learning Training Dynamics},
  author={SENOUVO Jacques-Charles Gad},
  year={2026},
  url={https://github.com/LambdaSection/NeuralDBG}
}
```
