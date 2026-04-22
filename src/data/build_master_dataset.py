import pandas as pd
import numpy as np

# Load Nifty data
df = pd.read_csv("data/raw/nifty.csv")

# Date cleanup
df["Date"] = pd.to_datetime(df["Date"])
df = df.sort_values("Date").reset_index(drop=True)

# Numeric columns
for col in ["Open", "High", "Low", "Close", "Volume"]:
    df[col] = pd.to_numeric(df[col], errors="coerce")

# Returns
df["return"] = np.log(df["Close"] / df["Close"].shift(1))

# Rolling vol proxy
df["rv_20"] = df["return"].rolling(20).std()

# Target = tomorrow vol
df["target_vol"] = df["rv_20"].shift(-1)

# Regime flag
df["Regime_Flag"] = (df["Date"] >= "2020-01-01").astype(int)

# SIP cyclical features
day = df["Date"].dt.day
df["SIP_Sin"] = np.sin(2 * np.pi * day / 31)
df["SIP_Cos"] = np.cos(2 * np.pi * day / 31)

print(df.head())
print(df.columns)


df = df.dropna().reset_index(drop=True)

cols = [
    "Date","Open","High","Low","Close","Volume",
    "return","rv_20","target_vol",
    "Regime_Flag","SIP_Sin","SIP_Cos"
]

master = df[cols]
master.to_csv("data/processed/master_dataset_stage1.csv", index=False)

print(master.head())
print(master.shape)
print("Saved stage1 dataset")