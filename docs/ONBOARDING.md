# Newcomer Guide: LambdaSection, Enter Real AI and NeuralSuite

This page is the short version for someone who just arrived: who publishes NeuralDBG, what "Enter Real AI" means, how the NeuralSuite projects fit together, and where to start in this repository.

## LambdaSection in one paragraph

**LambdaSection** is the GitHub organization (`https://github.com/LambdaSection`)
that publishes the open-source projects of the lambda-Section studio. The studio
runs a portfolio organized in thematic sections (AI, quantitative research,
biohacking, fintech, blockchain, physics, audio/art, CAD, and more). Public projects
live under `LambdaSection` or `Lemniscate-world`; the portfolio dashboard is at
`https://lemniscate-world.github.io/Lemniscate-world/`.

## What "Enter Real AI" means

**Enter Real AI** (historically written **User Lambda Enter Real AI**, section S-1 of the portfolio) is the AI and neural-networks section. It gathers the projects that work on model training, neural architectures, and AI tooling. Its flagship is **NeuralDBG**.

The AI section is split into three groups:

| Group | Focus | Projects |
|---|---|---|
| **S-1 User Lambda Enter Real AI** | Neural networks and training | NeuralDBG, Neural-Agent, Aquarium, NeuralDBG-Engine (bundled), NeuralPrune, Aladin |
| **S-1b Intelligence** | Data and observability | Astral, Datalint, TokenWise |
| **S-1c LLM Tools** | Codegen and assistants | Metatron, Sugar, Logos |

## The NeuralSuite projects

**NeuralSuite** is the umbrella brand for the training-failure toolkit. The components share one pipeline:

```text
NeuralDBG (diagnose) --> Neural-Agent (remediate) --> Aquarium (visualize)
        |
        +--> NeuralPrune (optimize)
```

| Project | Role | Where it lives |
|---|---|---|
| **NeuralDBG** | Hooks into PyTorch training, extracts semantic events, ranks causal hypotheses, exports Aquarium JSON and Mermaid graphs | This repository, `pip install neuraldbg` |
| **Neural-Agent** | Consumes NeuralDBG hypotheses and applies remediation rules to the training setup | `LambdaSection/Neural-Agent` (closed beta) |
| **Aquarium** | Visualizer for NeuralDBG diagnostic exports; a zero-dependency HTML viewer ships in this repository | `LambdaSection/Aquarium` + [docs/aquarium.html](aquarium.html) |
| **NeuralDBG-Engine** | Causal engine that powers hypotheses; it is now bundled inside NeuralDBG under the MIT license (no separate install required) | `neuraldbg/engine/` in this repository |
| **NeuralPrune** | Non-destructive redundancy diagnostic (dead neurons, low-rank weights, quantization opportunities) | `neuraldbg/prune.py` in this repository |
| **Aladin** | Transformer and LLM research | `Lemniscate-world` / LambdaSection portfolio |

## Other LambdaSection sections at a glance

The portfolio dashboard tracks the full list. The main sections are:

| Section | Domain | Representative projects |
|---|---|---|
| S-2 Quant-Search | Algorithmic trading | OpenQuant, Console |
| S-3 Hackin Life | Biohacking, habits, focus | LifeTrack, EchoX, Flow-Regulator, Charmed |
| S-4 G&S Solutions | Fintech and field services | Hermes, Epure, Forma, Iroko, Kapok, DevisPro |
| S-5 Eclipse | Aerospace engineering | Bad Bunny |
| S-7 Helium Chain | Blockchain and DeFi | Helium, GALT-Flatcoin-Concept |
| S-8 AI8 | Algorithms and data structures | Dissect, BloomDB, Odin |
| S-9 Network Euler | Automation and DevOps | KuroGuardian, lambda-ESN |
| S-10 QuSolve | Quantum mechanics research | QuSolve studies |
| S-11 SaaS X | SaaS tooling | SaasX, OpenCMO (archived) |
| S-12 Hypatia | Physics and mathematics | AEther, SOLARIS, Project-Dirac |
| S-13 Dexter.pwn | Security research | Sybil |
| S-14 Charles | Music, art, writing | OpenMind, driftscape, Interpoem |
| S-15 XCAD | CAD and engineering | Epure, Mori |

Internal portfolio tracking (scores, private roadmaps) stays in the private workspace; this page only summarizes what is public.

## Where to start in this repository

```text
neuraldbg/        Installable package (hooks, events, bundled engine, integrations)
tests/            Unit and integration tests
examples/         Runnable demos and quickstarts
benchmarks/       Validation suites, fuzzers and their results (benchmarks/results/)
research/         Training-data generation, evolution and paper reproduction scripts
data/             Tracked datasets, profiles and DVC pointers
docs/             Documentation (start with docs/README.md)
scripts/          Maintenance, CI and release helpers
```

Recommended first steps:

1. Install and run the quickstart from [README.md](../README.md).
2. Read [docs/README.md](README.md) to see every documentation page.
3. Run the test suite: `pytest tests/unit -q`.
4. Explore reproducible evidence: [benchmark_public/README.md](../benchmark_public/README.md) and [benchmarks/README.md](../benchmarks/README.md).
5. Read [CONTRIBUTING.md](../CONTRIBUTING.md) and [GOVERNANCE.md](../GOVERNANCE.md) before opening a pull request.

## How the pieces talk to each other

- `NeuralDBG` emits events and hypotheses in-process (`explain_failure()`, `explain_causal()`).
- `export_aquarium_package()` writes a JSON file that Aquarium can load.
- `Neural-Agent` can consume that same JSON package to apply remediation rules.
- `neuraldbg.engine` is bundled in the package; there is no proprietary add-on to install.
- Optional integrations live in `neuraldbg.integrations` (Weights & Biases, PyTorch Lightning, AirLLM).

See [docs/ecosystem.md](ecosystem.md) for the detailed component contract.
