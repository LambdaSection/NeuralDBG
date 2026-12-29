# NeuralDBG Documentation

This is the index of the public documentation. Each fact has one source of truth, and every changed page is updated in the same pull request as the code it describes.

## Start here

- **New to the project?** Read [ONBOARDING.md](ONBOARDING.md) for LambdaSection, Enter Real AI, and how the NeuralSuite projects fit together.
- **Want to use NeuralDBG?** Follow the [README quickstart](../README.md) and the [30-second tutorial](tutorials/debug_pytorch_30s.md).
- **Want to contribute?** Read [CONTRIBUTING.md](../CONTRIBUTING.md) and [docs/DEV_RULES.md](DEV_RULES.md).

## Documentation map

| Document | What it covers | Update when |
|---|---|---|
| [README.md](../README.md) | Overview, install, quickstart, public API summary | Any user-visible change (API, install, integration, limitation) |
| [ONBOARDING.md](ONBOARDING.md) | Newcomer guide: LambdaSection, Enter Real AI, NeuralSuite projects, repository tour | Projects, organization, or repository layout change |
| [CHANGELOG.md](../CHANGELOG.md) | Release history and `[Unreleased]` changes | Every pull request |
| [ROADMAP.md](../ROADMAP.md) | Public roadmap | Milestones or priorities change |
| [CONTRIBUTING.md](../CONTRIBUTING.md) | Development workflow, tests, documentation requirements | Workflow or tooling changes |
| [DEV_RULES.md](DEV_RULES.md) | Project-specific development rules | Development policy changes |
| [GOVERNANCE.md](../GOVERNANCE.md) | Maintainers and decision making | Governance changes |
| [SECURITY.md](../SECURITY.md) | Supported versions and vulnerability reporting | Supported versions change |
| [ecosystem.md](ecosystem.md) | NeuralSuite integration contract and component status | Component interfaces or status change |
| [COMPATIBILITY_MATRIX.md](COMPATIBILITY_MATRIX.md) | Cross-repo compatibility tracking | Component versions or APIs change |
| [Tutorial: debug PyTorch in 30 seconds](tutorials/debug_pytorch_30s.md) | Step-by-step debugging walkthrough | Detection or explanation output changes |
| [PyTorch compatibility](PYTORCH_SUPPORT.md) | Tested PyTorch and Python versions | CI matrix or supported range changes |
| [Architecture: logic graph](architecture/logic_graph.md) | Event and causal pipeline diagrams | Event extraction or causal flow changes |
| [Architecture: inference flow](architecture/INFERENCE_FLOW.md) | End-to-end inference data flow | Engine or hook flow changes |
| [Dogfooding scenarios](PHASE2_DOGFOODING.md) | Worked failure scenarios | New scenario or behavior change |
| [Black-swan catalog](black_swan_catalog.md) | Exotic architectures and failure modes | Catalog or tested families change |
| [Solutions and bug catalog](SOLUTIONS.md) | Bugs diagnosed and fixes validated | New reproduced bug or fix |
| [Blog and post-mortems](blog/README.md) | Long-form failure analyses | New post published |
| [Blog policy](blog/REAL_BUGS.md) | Rules for real-bug post-mortems | Policy changes |
| [Public benchmark](../benchmark_public/README.md) | Reproducible scoring methodology | Benchmark scenarios or scoring change |
| [Benchmark and validation suites](../benchmarks/README.md) | Validation scripts and committed results | Suite, threshold, or result changes |
| [Research scripts](../research/README.md) | Data generation, evolution and post-mortem reproduction scripts | Research workflow changes |
| [Paper draft](paper_draft.md) | Research manuscript source | Claims, results, or related work change |
| [LaTeX paper](paper.tex) | Compiled manuscript source | Same as the paper draft |
| [arXiv packaging](../arxiv/README.md) | Submission package notes | Submission process changes |
| [Repository structure](STRUCTURE.md) | Layout of code and docs | Directory layout changes |
| [Aquarium viewer](aquarium.html) | Zero-dependency HTML diagnostic viewer | Export format or viewer changes |
| [Quickstart notebook](../notebooks/quickstart.ipynb) | Colab quickstart | Public API or quickstart changes |

## Documentation rules

These rules are mandatory for every contribution (Kuro Rule R131):

1. **Update docs in the same pull request.** A change to a public API, install step, integration, limitation, benchmark result, or repository structure updates the affected page, `CHANGELOG.md` under `[Unreleased]`, and `README.md` when it is user-visible. There is no "documentation later".
2. **Keep one source of truth.** The version lives in `pyproject.toml`, `neuraldbg.__version__`, and `CHANGELOG.md` only. `README.md` does not hardcode a version banner or a number that no committed artifact supports.
3. **Back claims with evidence.** A number or claim links to a tracked artifact, a test, or a runnable command. Results from unmerged branches or local-only runs are not copied into public docs.
4. **Keep links real.** Every relative link and image resolves to a tracked file. Public docs never link private or gitignored files (for example `PLAN.md`, `SESSION_SUMMARY.md`, `docs/tracking/`).
5. **Mark decisions, do not hide them.** When a claim is withdrawn or superseded, record it in `CHANGELOG.md` instead of leaving stale text in place.

## Automated check

Run the documentation consistency check before opening a pull request:

```bash
pytest tests/unit/test_docs_consistency.py -q
```

It verifies that relative links in the checked public docs exist, that the package version matches `pyproject.toml` and `CHANGELOG.md`, that `[Unreleased]` exists, and that public docs do not link ignored files.
