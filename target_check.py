"""
Step 2 of Task 2: Define the target precisely and manually check
a few examples make sense — a sanity check before trusting the label
column blindly.
"""

import pandas as pd

df = pd.read_csv("data/raw_dataset.csv")

# Target definition: 'label' column, 0/1/2 mapped to species names
label_map = {0: "setosa", 1: "versicolor", 2: "virginica"}
df["species_name"] = df["label"].map(label_map)

# Manually inspect a handful of rows per class
print("=== Sample rows per class (manual sanity check) ===")
for label_val, name in label_map.items():
    print(f"\n--- {name} (label={label_val}) ---")
    print(df[df["label"] == label_val].head(3))