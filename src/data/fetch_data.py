import yfinance as yf
import pandas as pd

print("Downloading Nifty 50 data...")

df = yf.download("^NSEI", start="2011-01-01", end="2025-01-01")

if isinstance(df.columns, pd.MultiIndex):
    df.columns = df.columns.get_level_values(0)

df = df.reset_index()

df.to_csv("data/raw/nifty.csv", index=False)

print(df.head())
print(df.columns)
print("Saved clean file to data/raw/nifty.csv")