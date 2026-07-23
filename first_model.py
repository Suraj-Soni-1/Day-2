"""
Task 5, Steps 2-5: Train a real first model, evaluate honestly on
the VALIDATION set (never training data), compare explicitly against
the Task 1 dummy baseline, and inspect errors for patterns.
"""

import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, classification_report

from config import SEED
from metrics_logger import log_run

# Task 1's dummy baseline, for reference (do not recompute silently -
# keep this as an explicit, named number to compare against)
BASELINE_ACCURACY = 0.3478
BASELINE_F1_MACRO = 0.172


def run_first_model():
    train_df = pd.read_csv("data/train.csv")
    val_df = pd.read_csv("data/val.csv")

    X_train, y_train = train_df.drop(columns=["label"]), train_df["label"]
    X_val, y_val = val_df.drop(columns=["label"]), val_df["label"]

    model = LogisticRegression(max_iter=1000, random_state=SEED)
    model.fit(X_train, y_train)

    # Evaluate on VALIDATION only - never report training accuracy
    val_preds = model.predict(X_val)

    metrics = {
        "accuracy": round(accuracy_score(y_val, val_preds), 4),
        "f1_macro": round(f1_score(y_val, val_preds, average="macro"), 4),
        "n_train": len(X_train),
        "n_val": len(X_val),
    }

    print("=== First model - validation metrics ===")
    for k, v in metrics.items():
        print(f"  {k}: {v}")

    print("\n=== Baseline comparison ===")
    print(f"  Baseline accuracy: {BASELINE_ACCURACY}  ->  Model accuracy: {metrics['accuracy']}")
    print(f"  Baseline f1_macro: {BASELINE_F1_MACRO}  ->  Model f1_macro: {metrics['f1_macro']}")
    beats_baseline = metrics["f1_macro"] > BASELINE_F1_MACRO
    print(f"  Beats baseline on f1_macro? {beats_baseline}")

    print("\n=== Classification report (validation) ===")
    print(classification_report(y_val, val_preds))

    # Step 5: inspect worst errors for patterns
    errors = X_val.copy()
    errors["true_label"] = y_val.values
    errors["predicted_label"] = val_preds
    errors = errors[errors["true_label"] != errors["predicted_label"]]

    print(f"\n=== Misclassified rows: {len(errors)} ===")
    if len(errors) == 0:
        print("No errors on validation set - expected given how cleanly")
        print("petal measurements separate classes (see Task 2 profiling).")
        print("On real, noisier project data, zero errors would be a red")
        print("flag worth investigating (e.g. leakage), not a pure win.")
    else:
        print(errors)

    log_run(run_name="logreg_first_model", metrics=metrics)
    return model, X_val, y_val, val_preds


if __name__ == "__main__":
    run_first_model()