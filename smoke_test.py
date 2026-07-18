"""
Step 5 of the task brief: a trivial 'fit a dummy model' smoke test,
run end-to-end, to prove the whole pipeline (env -> data -> split ->
train -> evaluate -> log) actually works before any real modeling.

A DummyClassifier is used on purpose - the point of Day 1 is proving
the PIPELINE works, not building an accurate model.
"""

import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.metrics import accuracy_score, f1_score

from config import SEED
from metrics_logger import log_run


def run_smoke_test():
    train_df = pd.read_csv("data/train.csv")
    val_df = pd.read_csv("data/val.csv")

    X_train, y_train = train_df.drop(columns=["label"]), train_df["label"]
    X_val, y_val = val_df.drop(columns=["label"]), val_df["label"]

    # Dummy baseline model - always predicts the most frequent class
    model = DummyClassifier(strategy="most_frequent", random_state=SEED)
    model.fit(X_train, y_train)

    preds = model.predict(X_val)

    metrics = {
        "accuracy": round(accuracy_score(y_val, preds), 4),
        "f1_macro": round(f1_score(y_val, preds, average="macro"), 4),
        "n_train": len(X_train),
        "n_val": len(X_val),
    }

    print("Smoke test metrics (validation set):")
    for k, v in metrics.items():
        print(f"  {k}: {v}")

    log_run(run_name="dummy_baseline_smoke_test", metrics=metrics)
    return metrics


if __name__ == "__main__":
    run_smoke_test()