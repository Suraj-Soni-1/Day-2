"""
Step 5 of Task 2: Check class balance and base rates explicitly,
as a standalone deliverable for this task's scope report.
"""

import pandas as pd

df = pd.read_csv("data/raw_dataset.csv")

print("=== Class balance / base rates ===")
counts = df["label"].value_counts()
proportions = df["label"].value_counts(normalize=True).round(3)

report = pd.DataFrame({"count": counts, "proportion": proportions})
print(report)

if proportions.max() > 0.6:
    print("\nWARNING: imbalanced target - plain accuracy would be misleading.")
else:
    print("\nBalanced target - accuracy is a reasonably safe metric here,")
    print("though macro F1 (chosen in Step 1) is still more informative.")