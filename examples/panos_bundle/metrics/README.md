# Per-step metrics — Panos / TrainProof agreement matrix

Added 2026-12-04 in answer to the 2026-11-30 request: one file per case,
one row per training step, with `step`, `loss`, `eval_loss`, `lr`, `grad_norm`.

JSONL is the canonical format; the CSV beside each file has exactly the same
rows and columns.

## Files

| Case | Rows | Eval rows | JSONL | CSV |
|---|---:|---:|---|---|
| `panos_case1` | 1250 | 25 (every 50 steps) | `panos_case1_metrics.jsonl` | `panos_case1_metrics.csv` |
| `panos_case2a` | 4 | 0 | `panos_case2a_metrics.jsonl` | `panos_case2a_metrics.csv` |
| `panos_case2b` | 26 | 0 | `panos_case2b_metrics.jsonl` | `panos_case2b_metrics.csv` |
| `panos_case3` | 80 | 0 | `panos_case3_metrics.jsonl` | `panos_case3_metrics.csv` |

## Columns

| Column | Meaning |
|---|---|
| `step` | Training step, 0-based, same numbering as the event JSON. |
| `loss` | Training loss logged at that step. |
| `eval_loss` | Held-out loss on the steps where the repro evaluates; `null`/empty elsewhere. Only case 1 evaluates (clean held-out probe every 50 steps, as in the original script). |
| `lr` | Optimizer learning rate used for that step. |
| `grad_norm` | Global L2 norm over every parameter gradient, after `loss.backward()` and before `optimizer.step()`. Not a per-layer norm. `null`/empty when `backward()` was not run because the loss was non-finite (the repro breaks before backward in that case). |

A non-finite loss is preserved as `NaN` in JSONL and `nan` in CSV. It is not
dropped or replaced by `null`, so a linter can see the step.

## What is deliberately not here

- **No per-layer gradient norms.** `grad_norm` is the single global norm that
  TrainProof reads. Per-layer transitions are in the event JSON
  (`gradient_health_transition` events with `prev_norm` / `current_norm`).
- **No activation time series.** Only the event-level regime shifts are in the
  event JSON.
- **No eval for cases 2a, 2b, 3.** Those repros never evaluated; adding an
  eval set would have changed the experiment. Their `eval_loss` is empty by
  design, and TrainProof reports the overfit check as skipped.

## Case 3 caveat: the global norm does not collapse

At step 20, `model[2].weight` is zeroed (bias intact). The per-layer event JSON
shows vanishing in `ReLU_1` and `Linear_0` (`0.49 -> 0.0`, `0.36 -> 0.0`), but
the global `grad_norm` stays around 5:

```text
step 19  grad_norm 2.513
step 20  grad_norm 5.127   # fault applied before this forward/backward
step 21  grad_norm 5.625
```

The zeroed layer's own weight and bias still receive gradient, and layer 4
still receives gradient, so the global norm is dominated by live parameters.
A linter that only reads a global gradient norm cannot see this particular
vanishing. That is a property of the measurement, not a missing row.

## Reproduce

From the repo root, the four existing repro commands now also write the metrics:

```powershell
C:\Users\Utilisateur\Documents\NeuralDBG\.venv\Scripts\python.exe examples/repro_panos_case2b.py
C:\Users\Utilisateur\Documents\NeuralDBG\.venv\Scripts\python.exe examples/repro_panos_case2a.py
C:\Users\Utilisateur\Documents\NeuralDBG\.venv\Scripts\python.exe examples/repro_panos_case3.py
C:\Users\Utilisateur\Documents\NeuralDBG\.venv\Scripts\python.exe examples/repro_panos_case1.py
```

```bash
# Linux equivalent
python examples/repro_panos_case2b.py
python examples/repro_panos_case2a.py
python examples/repro_panos_case3.py
python examples/repro_panos_case1.py
```

The shared recorder is `examples/_panos_metrics.py`; it only reads gradients
and the optimizer LR, so it does not consume RNG and does not change the
training trajectory. The `loss` column was checked row-for-row against
`loss_history` in the corresponding `panos_caseN_events.json` for all four
cases: 1250/4/26/80 rows, zero mismatches.

## TrainProof

```bash
pip install trainproof==0.22.0
trainproof epoch examples/panos_bundle/metrics/panos_case1_metrics.jsonl --json
trainproof epoch examples/panos_bundle/metrics/panos_case2a_metrics.jsonl --json
trainproof epoch examples/panos_bundle/metrics/panos_case2b_metrics.jsonl --json
trainproof epoch examples/panos_bundle/metrics/panos_case3_metrics.jsonl --json
```

The CSV files produce the same reports; both formats were parsed with
`trainproof 0.22.0` on 2026-12-04.

### Observed on 2026-12-04 (our run — rerun to confirm)

| Case | Verdict | Findings |
|---|---|---|
| `panos_case1` | FAIL | `TP-DIVERGE` (end 0.068 vs min 0.003), `TP-GRAD-SPIKE` WARN (max 138.21 vs median 1.08) |
| `panos_case2a` | FAIL | `TP-NAN` at step 3, `TP-DIVERGE` (end 7.65e18 vs min 8.302) |
| `panos_case2b` | FAIL | `TP-NAN` at step 25, `TP-DIVERGE` (end 5.164 vs min 1.461) |
| `panos_case3` | FAIL | `TP-DIVERGE` (end 0.842 vs min 0.105) |

Two reading notes for the agreement matrix:

- **Case 1 `TP-DIVERGE` is contextual.** The run is healthy: held-out loss
  improves 7.404 -> 0.016, and the "min" 0.003 is single-batch MSE noise at
  step 1015. The global gradient norm does spike at 1204 (0.997 -> 138.2), so
  `TP-GRAD-SPIKE` is the finding that actually lines up with the injected
  fault. NeuralDBG reports `optimizer_instability loss_spike @1204` and no
  `data_anomaly`, i.e. it attributes the spike to the optimizer, not the
  batch.
- **Case 3 has no global-gradient signature.** `TP-DIVERGE` (end 0.842 vs min
  0.105) is also min-chasing noise on a run that falls 10.717 -> 0.842. The
  injected fault (zeroed `model[2].weight`) is invisible in the global norm,
  so TrainProof cannot flag it from this file. NeuralDBG sees it only in the
  per-layer `gradient_vanishing` event at step 20.

`NaN` in the JSONL is accepted by TrainProof's Python parser. It is not strict
RFC 8259 JSON; use the CSV if a stricter consumer is in the loop.
