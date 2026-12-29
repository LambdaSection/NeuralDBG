# Contributing to NeuralDBG

Thank you for considering contributing to NeuralDBG!

## Quick Start

```bash
make bootstrap
source .venv/bin/activate  # Linux/macOS
# or .venv\Scripts\activate  # Windows
pytest tests/unit -q
```

## Development Workflow

1. Fork the repository and create a feature branch (`feat/my-feature` or `fix/my-fix`).
2. Make your changes with tests.
3. Ensure CI passes locally:
   ```bash
   pytest tests/unit --cov=neuraldbg --cov-fail-under=75 -q
   python -m bandit -r neuraldbg -ll
   ```
4. Update documentation in the same PR (mandatory, see [docs/README.md](docs/README.md) and Rule R131):
   - `README.md` if the change is user-visible;
   - `CHANGELOG.md` under `[Unreleased]`;
   - the relevant page under `docs/`, and `docs/README.md` if a page is added or renamed.
5. Run the documentation check: `pytest tests/unit/test_docs_consistency.py -q`.
6. Submit a pull request using the template in `.github/PR_TEMPLATES/default.md`.

## Branch Naming

See `RULE 30` in [docs/DEV_RULES.md](docs/DEV_RULES.md): `feat/`, `fix/`, `docs/`, `chore/` prefixes.

## Code Style

- Python 3.11+, typed (`mypy` optional)
- `ruff` for linting, `black` compatible formatting
- No `assert` in production paths (use explicit `raise`)
- Windows/Linux compatible (no hardcoded `/tmp`, handle `cp1252`)

## Testing

- Unit tests: `tests/unit/` (required, coverage gate 75%)
- Integration: `tests/` + root `validate_*.py` scripts
- 4-stage validation pipeline (R108): `benchmarks/stress_test_suite.py` → `benchmarks/validate_combinatorial.py` → `benchmarks/validate_oos.py` → `benchmarks/benchmark_honest.py`

Run the full pipeline:

```bash
python benchmarks/stress_test_suite.py
python benchmarks/validate_combinatorial.py --full
python benchmarks/validate_oos.py
python benchmarks/benchmark_honest.py
```

## Reporting Issues

Use the templates in `.github/ISSUE_TEMPLATE/`:

- `bug_report.md` — training failure not detected or false positive
- `false_positive.md` — spurious detection on healthy run
- `feature_request.md` — new architecture or failure type

For security issues, see `SECURITY.md` — do not file public issues.

## PyTorch Compatibility

Tested against PyTorch 2.0.1 to 2.6.0 in CI (see `.github/workflows/ci.yml` matrix and [docs/PYTORCH_SUPPORT.md](docs/PYTORCH_SUPPORT.md)). When adding hooks, verify:

- `register_full_backward_hook` vs `register_backward_hook` semantics
- `torch.compile` compatibility (operate at module boundaries)
- RNN tuple outputs `(output, (h_n, c_n))`

## Release Process

Releases follow SemVer (`CHANGELOG.md`). Cadence: monthly minor, patch as needed for fixes. See `GOVERNANCE.md` for decision process.

**Contributor credit**: at release time, run `python scripts/contributors_credits.py` and paste the generated section into the GitHub Release notes — every human contributor since the previous tag is credited.

## Good First Issues

Issues labeled [`good first issue`](https://github.com/LambdaSection/NeuralDBG/labels/good%20first%20issue) are scoped for a first contribution: small surface, clear acceptance criteria, pointers to the exact files. Ask questions directly in the issue — no need to ask permission to start.

## Questions

Open a discussion or contact `neuraldbg@lemniscate.ai`.
