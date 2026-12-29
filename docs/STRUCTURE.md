# Repository Structure

This page describes the tracked layout of the NeuralDBG repository. The documentation index lives in [docs/README.md](README.md).

## Top-level layout

The repository root is kept minimal: only entry-point documents, build configuration, and tooling files live there.

```text
NeuralDBG/
├── neuraldbg/              # Installable Python package (MIT)
├── tests/                  # Unit and integration tests
├── examples/               # Runnable demos, quickstarts, example exports
├── benchmarks/             # Validation, benchmark and fuzzing suites
│   └── results/            # Committed benchmark/validation result artifacts
├── research/               # Data generation, evolution, paper reproduction scripts
├── benchmark_public/       # Reproducible public causal benchmark
├── data/                   # Tracked datasets, profiles and DVC pointers
│   └── training/           # Training datasets (JSONL / JSON)
├── notebooks/              # Colab / Kaggle notebooks
├── docs/                   # Public documentation (see docs/README.md)
├── scripts/                # Maintenance and CI helpers
│   └── manual/             # Manual scratch/validation scripts
├── infrastructure/         # Bootstrap, validation and CI helper scripts
├── arxiv/                  # arXiv submission package notes and source
├── dashboard/              # Early static dashboard preview (legacy)
├── .github/                # Workflows, templates and CODEOWNERS
├── CHANGELOG.md            # Release history ([Unreleased] updated per PR)
├── CONTRIBUTING.md         # Contribution workflow and documentation rules
├── GOVERNANCE.md           # Maintainers and decision making
├── SECURITY.md             # Vulnerability reporting policy
├── ROADMAP.md              # Public roadmap
├── pyproject.toml          # Package metadata, dependencies, tool config
└── Makefile                # Local onboarding and QA shortcuts
```

Local-only directories such as `.venv/`, `artifacts/`, `outputs/`, `mlruns/`, `hf_space/`, and `.private/` are gitignored and are not part of the public repository. Regenerable local caches and temporary outputs should be deleted rather than kept.

## Package layout

```text
neuraldbg/
├── __init__.py             # NeuralDbg API: hooks, events, hypotheses, exports
├── cli.py                  # `neuraldbg run <script>` wrapper
├── causal_chain.py         # Causal graph construction and chain ranking
├── enhanced_causality.py   # Extended causal attribution helpers
├── injector.py             # Zero-code hook injection used by the CLI
├── prune.py                # NeuralPrune redundancy diagnostics
├── rl_detector.py          # RL-specific failure detector
├── engine/                 # Bundled causal engine (MIT)
│   ├── activation.py       # Activation statistics and regime detection
│   ├── coupling.py         # Coupled-failure detection
│   ├── data.py             # Data anomaly detection
│   ├── explain.py          # Hypothesis ranking, Aquarium/Mermaid export
│   └── gradient.py         # Gradient health transitions
├── integrations/           # Optional framework adapters
│   ├── wandb.py            # NeuralDBGCallback (Weights & Biases)
│   ├── lightning.py        # NeuralDBGLightningCallback (PyTorch Lightning)
│   └── airllm.py           # AirLLMObserver (layer-streamed inference)
└── schema/
    └── events.json         # Event schema
```

## Documentation layout

```text
docs/
├── README.md               # Documentation index and rules
├── ONBOARDING.md           # Newcomer guide: LambdaSection, Enter Real AI, NeuralSuite
├── STRUCTURE.md            # This page
├── ecosystem.md            # NeuralSuite integration contract
├── COMPATIBILITY_MATRIX.md # Cross-repo compatibility contract
├── DEV_RULES.md            # Project development rules
├── tutorials/              # Step-by-step user guides
├── architecture/           # Logic graph and inference flow
├── blog/                   # Technical posts and real-bug post-mortems
├── bugs/                   # Catalogued real PyTorch / HF bugs
├── post_mortems/           # Failure-mode post-mortems
├── decisions/              # Public decision records
├── posts/                  # Community post drafts
├── upstream_prs/           # Upstream contribution notes
└── assets/                 # Documentation images and logos
```

## Layout rules

- Root contains only entry-point documents, governance files, build configuration, and tooling dotfiles.
- Executable validation and benchmark code lives in `benchmarks/`; its results live in `benchmarks/results/`.
- Research and data-generation scripts live in `research/`; tracked datasets live in `data/`.
- Runnable demos live in `examples/`; maintenance scripts live in `scripts/`.
- The canonical agent rules are `.agents/rules/` (synced from kuro-rules); there is no duplicate local `rules/` directory.

The layout above changes only when directories are added, renamed, or removed. Any such change updates this page, [docs/README.md](README.md), and `CHANGELOG.md` in the same pull request, as required by Rule R131.
