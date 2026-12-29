# NeuralSuite — Integration Contract

> Owner: LambdaSection
> Status: ACTIVE
> Scope: public components of the NeuralSuite training-failure toolkit
> Newcomer overview: [docs/ONBOARDING.md](ONBOARDING.md)

## Vision

**NeuralSuite** is the umbrella brand for the toolkit that diagnoses, explains, and remediates deep-learning training failures. NeuralDBG is the open-source entry point.

```text
+------------------+    events / JSON    +------------------+
|    NeuralDBG     | ------------------> |     Aquarium     |
|   (diagnostic)   |                     |  (visualizer)    |
+--------+---------+                     +------------------+
         | explain_failure()
         | CausalHypothesis
         v
+------------------+
|   Neural-Agent   |   (auto-remediation, closed beta)
+------------------+

+------------------+
|   NeuralPrune    |   (redundancy diagnostic, bundled in neuraldbg.prune)
+------------------+

+------------------+
| neuraldbg.engine |   (causal engine, bundled in the MIT package)
+------------------+
```

## Components

### 1. NeuralDBG — Diagnostic Engine

- **Package**: `neuraldbg` (PyPI, MIT)
- **Role**: instrument PyTorch training, capture semantic events, produce causal chains and ranked hypotheses, export JSON for Aquarium
- **Public API**: `dbg.explain_failure()`, `dbg.explain_causal()`, `dbg.get_causal_hypotheses()`, `dbg.export_aquarium_package()`, `dbg.export_mermaid_causal_graph()`
- **Works standalone**: yes; the causal engine is bundled in `neuraldbg/engine/`

### 2. Neural-Agent — Auto-Remediation

- **Repository**: `LambdaSection/Neural-Agent` (closed beta, not on public PyPI)
- **Role**: consume NeuralDBG hypotheses or an Aquarium JSON package and apply remediation rules to a training setup
- **Interface**: in-process Python hypotheses or exported JSON package

### 3. Aquarium — Visualizer

- **Repository**: `LambdaSection/Aquarium` (private beta desktop app)
- **Public artifact**: [docs/aquarium.html](aquarium.html), a zero-dependency HTML viewer that loads NeuralDBG exports
- **Input**: `events` / `hypotheses` JSON written by `export_aquarium_package()`

### 4. neuraldbg.engine — Bundled Causal Engine

- **Location**: `neuraldbg/engine/` in this repository (MIT)
- **Role**: activation statistics, gradient health transitions, data anomaly detection, coupling detection, hypothesis ranking, exports
- **Interface**: used by `NeuralDbg` automatically; no separate package or license is required

### 5. NeuralPrune — Redundancy Diagnostic

- **Location**: `neuraldbg/prune.py` (`neuraldbg.prune.NeuralPrune`)
- **Role**: non-destructive diagnostic for dead neurons, dead MoE experts, low-rank or static weights, and quantization opportunities

### 6. Optional Integrations

- **Weights & Biases**: `neuraldbg.integrations.wandb.NeuralDBGCallback`
- **PyTorch Lightning**: `neuraldbg.integrations.lightning.NeuralDBGLightningCallback`
- **AirLLM**: `neuraldbg.integrations.airllm.AirLLMObserver`

## Inter-component contracts

### NeuralDBG to Neural-Agent (in-process, Python)

```python
from neuraldbg import NeuralDbg

with NeuralDbg(model) as dbg:
    for step in range(N):
        loss = train_step(x, y)
        loss.backward()
        dbg.record_loss(loss.item())
        optimizer.step()
        dbg.step_iteration()

hypotheses = dbg.get_causal_hypotheses()
```

Neural-Agent consumes the hypothesis objects (description, confidence, causal chain) through its remediation runner.

### NeuralDBG to Aquarium (out-of-process, JSON)

```python
dbg.export_aquarium_package("examples/aquarium_exports/events.json")
```

Open [docs/aquarium.html](aquarium.html) and load the exported JSON file. Example exports live in `examples/aquarium_exports/`.

### NeuralDBG to Neural-Agent to Aquarium (full pipeline)

```bash
# Export from NeuralDBG, then hand the package to Neural-Agent
neuralagent remediate-package examples/aquarium_exports/events.json
```

## Dependency direction

- `neuraldbg` has no runtime dependency on `neural-agent` or Aquarium.
- `neural-agent` depends on `neuraldbg` when used in-process.
- Aquarium consumes only the exported JSON schema.
- The bundled engine and NeuralPrune ship inside `neuraldbg`; nothing else is required.

## Branding rules

- Public-facing umbrella brand: **NeuralSuite**.
- Component names stay standalone: **NeuralDBG**, **Neural-Agent**, **Aquarium**, **NeuralPrune**.
- Package names stay `neuraldbg` and `neural-agent`.

## Governance

- Repository governance: [GOVERNANCE.md](../GOVERNANCE.md)
- Cross-repo compatibility contract: [docs/COMPATIBILITY_MATRIX.md](COMPATIBILITY_MATRIX.md)
- Release history: [CHANGELOG.md](../CHANGELOG.md)
