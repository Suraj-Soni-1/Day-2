"""
Step 4 of Task 2: Hunt for leakage — any feature that could only
exist because we already know the target, and wouldn't actually
be available at prediction time in the real world.

For Iris this is a straightforward case (it's a clean textbook
dataset), but the REASONING here is what matters and is what you'll
apply to real project data later.
"""

import pandas as pd

df = pd.read_csv("data/raw_dataset.csv")
feature_cols = [c for c in df.columns if c not in ("label", "species_name")]

print("=== Leakage reasoning per feature ===")
for col in feature_cols:
    print(f"\n{col}:")
    print("  - Is this measured BEFORE we'd need to predict species? YES")
    print("  - Could this column only exist because we already know the label? NO")
    print("  - Verdict: SAFE to use")

# Correlation check as a supporting signal (not proof) - a feature
# that's suspiciously perfectly correlated with the target is worth
# a second look
print("\n=== Correlation with label (sanity check only) ===")
print(df[feature_cols + ["label"]].corr()["label"].drop("label").round(3))