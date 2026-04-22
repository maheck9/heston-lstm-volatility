import pandas as pd

# Load stage1 master
df = pd.read_csv("data/processed/master_dataset_stage1.csv")

# Load VIX
vix = pd.read_csv("data/raw/india_vix.csv")

# Parse dates
df["Date"] = pd.to_datetime(df["Date"])
vix["Date"] = pd.to_datetime(vix["Date"])

# Keep close only
vix = vix[["Date", "Close"]].rename(columns={"Close": "India_VIX"})

# Merge
merged = df.merge(vix, on="Date", how="left")

# Drop missing rows
merged = merged.dropna().reset_index(drop=True)

# Save
merged.to_csv("data/processed/master_dataset_stage2.csv", index=False)

print(merged.head())
print(merged.shape)
print("Saved stage2 dataset")