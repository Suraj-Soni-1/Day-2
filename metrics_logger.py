"""
Step 4 of the task brief: a simple experiment log so every run's
metrics are recorded, not just printed and forgotten.

This uses a plain CSV log (works everywhere, zero setup). If you'd
rather use MLflow, swap log_run() to call mlflow.log_metric() instead -
the calling code in smoke_test.py doesn't need to change.
"""

import csv
import os
from datetime import datetime

from config import METRICS_LOG_PATH


def log_run(run_name: str, metrics: dict) -> None:
    file_exists = os.path.isfile(METRICS_LOG_PATH)
    fieldnames = ["timestamp", "run_name"] + list(metrics.keys())

    with open(METRICS_LOG_PATH, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        if not file_exists:
            writer.writeheader()
        row = {"timestamp": datetime.now().isoformat(timespec="seconds"), "run_name": run_name}
        row.update(metrics)
        writer.writerow(row)

    print(f"Logged run '{run_name}' -> {METRICS_LOG_PATH}")