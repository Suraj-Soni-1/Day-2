"""
Step 3 of Task 2: Inventory candidate features and profile each
for quality — missing values, range, and distribution — before
deciding which ones are trustworthy to use.
"""

import pandas as pd

df = pd.read_csv("data/raw_dataset.csv")

feature_cols = [c for c in df.columns if c not in ("label", "species_name")]

print("=== Feature inventory ===")
print(feature_cols)

print("\n=== Missing values per feature ===")
print(df[feature_cols].isnull().sum())

print("\n=== Summary statistics ===")
print(df[feature_cols].describe())

print("\n=== Per-class mean (to see separation) ===")
print(df.groupby("label")[feature_cols].mean().round(2))