# Benchmarks and Validation Suites

This directory contains the reproducible validation, benchmark, and fuzzing scripts. All result artifacts are written to `benchmarks/results/`.

## Suites

| Script | What it validates | Output |
|---|---|---|
| `stress_test_suite.py` | Resilience (15 extreme scenarios) | stdout (CI captures `results/stress_output.txt`) |
| `validate_combinatorial.py` | Architecture sweep (`--quick` 50 configs, default 100, `--full` 200) | `results/combinatorial_results.json` |
| `validate_oos.py` | Out-of-sample architectures | `results/oos_validation_report.json` |
| `validate_blackswans.py` | Tier 1 black-swan families | `results/blackswan_results.json` |
| `validate_blackswans_tier2.py` | Tier 2 black-swan families | `results/blackswan_tier2_results.json` |
| `validate_blackswans_tier4.py` | Tier 4 black-swan families | `results/blackswan_tier4_results.json` |
| `validate_blackswans_federated.py` | Federated learning validation | `results/blackswan_federated_results.json` |
| `validate_resnet.py`, `validate_real_architectures.py`, `validate_all_bugs.py`, `validate_bug006_proof.py` | Architecture and bug-specific reproductions | stdout |
| `benchmark_comparison.py` | NeuralDBG vs threshold baseline | `results/benchmark_comparison.json` |
| `benchmark_honest.py` | Honest benchmark vs monitoring baseline | `results/benchmark_honest.json` |
| `arch_fuzzer.py` | Random architecture fuzzing | `results/fuzz_report.json` |
| `run_pipeline.py` | Full R108 pipeline orchestration | `results/pipeline_report.json` |

The public causal benchmark (5 scenarios, committed results) lives separately in [`benchmark_public/`](../benchmark_public/README.md).

## Run

```bash
python benchmarks/validate_combinatorial.py --quick
python benchmarks/stress_test_suite.py
python benchmarks/benchmark_comparison.py
python benchmarks/benchmark_honest.py
```

The GitHub Actions workflow `.github/workflows/benchmark.yml` runs the stress suite, the combinatorial quick sweep, and the comparison benchmark on every push to `main` and on pull requests.

## Results

`benchmarks/results/` is tracked for transparency. When a suite is re-run, commit the updated JSON if the numbers changed, and update the documentation that cites them in the same pull request (Rule R131).
