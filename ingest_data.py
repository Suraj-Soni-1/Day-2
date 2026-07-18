"""
Step 2 of the task brief: Load the dataset and verify shape, types,
and class balance BEFORE doing anything else with it.

Swap `load_dataset()` below to read your real project data
(e.g. pd.read_csv("data/your_file.csv")) once you have it —
everything downstream (split, smoke test, logging) stays the same.
"""

import numpy as np
import pandas as pd
from sklearn.datasets import load_iris

from config import SEED

np.random.seed(SEED)


def load_dataset() -> pd.DataFrame:
    """Placeholder dataset (Iris) — replace with your real data source."""
    iris = load_iris(as_frame=True)
    df = iris.frame.rename(columns={"target": "label"})
    return df


def verify_dataset(df: pd.DataFrame) -> None:
    print("=== Shape ===")
    print(df.shape)

    print("\n=== Dtypes ===")
    print(df.dtypes)

    print("\n=== Missing values ===")
    print(df.isnull().sum())

    print("\n=== Class balance (label) ===")
    print(df["label"].value_counts(normalize=True).round(3))


if __name__ == "__main__":
    df = load_dataset()
    verify_dataset(df)
    df.to_csv("data/raw_dataset.csv", index=False)
    print("\nSaved raw dataset -> data/raw_dataset.csv")