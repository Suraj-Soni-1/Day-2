"""
Step 3 of the task brief: clean, stratified train/validation/test split.

CRITICAL: test set is carved out first and touched ONLY at final
evaluation. This is the #1 pitfall called out in the brief — leaking
test data into training.
"""

import pandas as pd
from sklearn.model_selection import train_test_split

from config import SEED, TRAIN_SIZE, VAL_SIZE, TEST_SIZE


def split_dataset(df: pd.DataFrame, label_col: str = "label"):
    assert abs((TRAIN_SIZE + VAL_SIZE + TEST_SIZE) - 1.0) < 1e-9, "Splits must sum to 1"

    # First carve out test set (stratified) - never touched until final eval
    train_val_df, test_df = train_test_split(
        df,
        test_size=TEST_SIZE,
        stratify=df[label_col],
        random_state=SEED,
    )

    # Then split remaining into train/val
    val_relative_size = VAL_SIZE / (TRAIN_SIZE + VAL_SIZE)
    train_df, val_df = train_test_split(
        train_val_df,
        test_size=val_relative_size,
        stratify=train_val_df[label_col],
        random_state=SEED,
    )

    return train_df, val_df, test_df


if __name__ == "__main__":
    df = pd.read_csv("data/raw_dataset.csv")
    train_df, val_df, test_df = split_dataset(df)

    train_df.to_csv("data/train.csv", index=False)
    val_df.to_csv("data/val.csv", index=False)
    test_df.to_csv("data/test.csv", index=False)

    print(f"Train: {train_df.shape[0]} rows")
    print(f"Val:   {val_df.shape[0]} rows")
    print(f"Test:  {test_df.shape[0]} rows")
    print("\nClass balance check (train):")
    print(train_df["label"].value_counts(normalize=True).round(3))