"""Per-step training metrics for the Panos/TrainProof bundle.

One row per training step, in both JSONL (canonical) and CSV (same rows):

    step, loss, eval_loss, lr, grad_norm

Definitions used by the repro scripts:

- ``grad_norm`` is the global L2 norm over every parameter gradient after
  ``loss.backward()`` and before ``optimizer.step()``. It is ``null`` on a step
  where ``backward()`` was not run because the loss was non-finite (the repro
  breaks before backward in that case). It is not a per-layer norm.
- ``eval_loss`` is ``null`` on steps without an evaluation. Only case 1 has
  held-out probes (every 50 steps, as in the original repro).
- ``loss`` is the training loss logged for that step. A non-finite loss is
  written as ``NaN`` in JSONL and ``nan`` in CSV, so a linter can see it; it is
  not silently dropped.
"""

import csv
import json
import math
from pathlib import Path

FIELDS = ("step", "loss", "eval_loss", "lr", "grad_norm")


def global_grad_norm(model):
    """Global L2 norm of all parameter gradients currently on the model."""
    total = 0.0
    for param in model.parameters():
        if param.grad is None:
            continue
        grad = param.grad.detach()
        total += float((grad.double() * grad.double()).sum().item())
    return math.sqrt(total)


class MetricsRecorder:
    """Collect one row per training step and write JSONL + CSV."""

    def __init__(self, case):
        self.case = case
        self.rows = []

    def add(self, step, loss, lr, grad_norm=None, eval_loss=None):
        self.rows.append(
            {
                "step": int(step),
                "loss": float(loss),
                "eval_loss": None if eval_loss is None else float(eval_loss),
                "lr": float(lr),
                "grad_norm": None if grad_norm is None else float(grad_norm),
            }
        )

    def write(self, bundle_dir="examples/panos_bundle"):
        out_dir = Path(bundle_dir) / "metrics"
        out_dir.mkdir(parents=True, exist_ok=True)
        jsonl_path = out_dir / f"{self.case}_metrics.jsonl"
        csv_path = out_dir / f"{self.case}_metrics.csv"

        with jsonl_path.open("w", encoding="utf-8", newline="\n") as handle:
            for row in self.rows:
                handle.write(json.dumps(row, allow_nan=True) + "\n")

        with csv_path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=FIELDS)
            writer.writeheader()
            for row in self.rows:
                writer.writerow(
                    {field: ("" if row[field] is None else row[field]) for field in FIELDS}
                )

        return jsonl_path, csv_path
