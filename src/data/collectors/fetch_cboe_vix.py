import yfinance as yf
import pandas as pd
import numpy as np

def fetch_cboe_vix(start_date: str, end_date: str) -> pd.DataFrame:
    """
    Downloads CBOE VIX data to capture global volatility contagion.
    VIX is a lead indicator for India VIX and Nifty Volatility.
    """
    print("Downloading CBOE VIX data...")
    vix = yf.download("^VIX", start=start_date, end=end_date)
    
    if isinstance(vix.columns, pd.MultiIndex):
        vix.columns = vix.columns.get_level_values(0)
        
    vix = vix.reset_index()
    vix = vix[['Date', 'Close']].rename(columns={'Close': 'cboe_vix'})
    vix['Date'] = pd.to_datetime(vix['Date'])
    
    return vix
