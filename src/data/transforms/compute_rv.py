import pandas as pd
import numpy as np

def compute_daily_rv_from_intraday(intraday_df: pd.DataFrame) -> pd.DataFrame:
    """
    Computes Daily Realized Volatility from Intraday returns.
    
    intraday_df columns: [datetime, open, high, low, close]
    Usually 5-minute frequency.
    """
    df = intraday_df.copy()
    df['datetime'] = pd.to_datetime(df['datetime'])
    df['date'] = df['datetime'].dt.date
    
    # 1. Intraday log returns
    df['log_ret'] = np.log(df['close'] / df['close'].shift(1))
    
    # 2. Group by date and sum squared returns
    # We exclude the first return of the day (the gap) as we calculate it separately
    df['is_first'] = df.groupby('date').cumcount() == 0
    df_filtered = df[~df['is_first']]
    
    daily_rv = df_filtered.groupby('date')['log_ret'].apply(lambda x: np.sqrt(np.sum(x**2)))
    
    # 3. Compute Overnight Jump Component
    # Close(t-1) to Open(t)
    daily_open = df.groupby('date')['open'].first()
    daily_close_prev = df.groupby('date')['close'].last().shift(1)
    jump_ret = np.log(daily_open / daily_close_prev)
    
    # 4. Total Realized Volatility (Square root of sum of variances)
    total_rv = np.sqrt(daily_rv**2 + jump_ret**2)
    
    res = pd.DataFrame({
        'rv_intraday': daily_rv,
        'rv_jump': jump_ret.abs(),
        'rv_total': total_rv
    })
    
    return res.dropna()
