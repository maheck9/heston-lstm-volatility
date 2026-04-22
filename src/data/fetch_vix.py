import yfinance as yf
import pandas as pd

# India VIX ticker often available as ^INDIAVIX
df = yf.download("^INDIAVIX", start="2011-01-01", end="2025-01-01")

if isinstance(df.columns, pd.MultiIndex):
    df.columns = df.columns.get_level_values(0)

df = df.reset_index()
df.to_csv("data/raw/india_vix.csv", index=False)

print(df.head())
print("saved india_vix.csv")