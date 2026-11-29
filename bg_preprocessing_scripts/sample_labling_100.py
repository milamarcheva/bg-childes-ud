from pathlib import Path

import pandas as pd

SCRIPT_DIR = Path(__file__).resolve().parent
DFS_DIR = SCRIPT_DIR.parent / "dfs"

csv_path = DFS_DIR / "LabLing_longitudinal_with_manual.csv"

df = pd.read_csv(csv_path)

# Split
df_child = df[df["Name"] == df["Participant"]]
df_cds = df[df["Name"] != df["Participant"]]


# Sample
sample_child = df_child.sample(n=50, random_state=42)
sample_cds = df_cds.sample(n=50, random_state=42)

# Combine
sample = pd.concat([sample_cds, sample_child])


cols_to_drop = [
    "TokenisedUtt",
    "TokenisedUttLower",
    "TokenisedUttNoPunct",
    "TokenisedUttCyr"
]

# Only drop columns that actually exist (avoids crashes)
existing = [c for c in cols_to_drop if c in sample.columns]

print("Dropping:", existing)

sample.drop(columns=existing, inplace=True)


# Write
out_path = DFS_DIR / "LabLing_sample.csv"
sample.to_csv(out_path, index=False)

print("Wrote:", out_path)
