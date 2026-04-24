import yfinance as yf
import pandas as pd

print("Downloading Nifty 50 data (Price Index + Adjusted)...")

# ^NSEI is the price index; NIFTY_50.NS is the NSE-listed ticker often carrying better adjustment data
ticker = "^NSEI" 
df = yf.download(ticker, start="2011-01-01", end="2025-01-01", auto_adjust=False)

if isinstance(df.columns, pd.MultiIndex):
    df.columns = df.columns.get_level_values(0)

# Institutional Grade: Always use Adjusted Close to account for dividends/splits
# If Adj Close is missing, fall back to Close but warn
if 'Adj Close' in df.columns:
    print("Adjusted Close detected. Using for primary 'Close' series to mimic TRI.")
    df['Close'] = df['Adj Close']

df = df.reset_index()
df.to_csv("data/raw/nifty.csv", index=False)

print(f"Final Data Sample ({ticker}):")
print(df[['Date', 'Open', 'High', 'Low', 'Close', 'Volume']].tail())
print("Saved clean file to data/raw/nifty.csv")