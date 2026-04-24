import numpy as np
import pandas as pd

def compute_yang_zhang(df: pd.DataFrame, window: int = 20) -> pd.Series:
    """
    Yang-Zhang Volatility Estimator.
    Combines overnight volatility, open-to-close volatility, and the 
    Rogers-Satchell range estimator.
    
    Formula: sigma^2 = sigma_overnight^2 + k * sigma_open_to_close^2 + (1-k) * sigma_rs^2
    """
    log_ho = np.log(df['High'] / df['Open'])
    log_lo = np.log(df['Low'] / df['Open'])
    log_co = np.log(df['Close'] / df['Open'])
    
    log_oc = np.log(df['Open'] / df['Close'].shift(1))
    log_cc = np.log(df['Close'] / df['Close'].shift(1))
    
    # 1. Overnight Volatility
    sigma_overnight_sq = log_oc.rolling(window=window).var()
    
    # 2. Open-to-Close Volatility
    sigma_open_to_close_sq = log_co.rolling(window=window).var()
    
    # 3. Rogers-Satchell Volatility
    rs_sq = (log_ho * (log_ho - log_co) + log_lo * (log_lo - log_co)).rolling(window=window).mean()
    
    # Constant k
    k = 0.34 / (1.34 + (window + 1) / (window - 1))
    
    yz_sq = sigma_overnight_sq + k * sigma_open_to_close_sq + (1 - k) * rs_sq
    return np.sqrt(yz_sq)

def compute_parkinson(df: pd.DataFrame, window: int = 20) -> pd.Series:
    """Parkinson range-based volatility."""
    log_hl = np.log(df['High'] / df['Low'])
    return np.sqrt((1 / (4 * window * np.log(2))) * (log_hl**2).rolling(window=window).sum())

def compute_garman_klass(df: pd.DataFrame, window: int = 20) -> pd.Series:
    """Garman-Klass volatility."""
    log_hl = np.log(df['High'] / df['Low'])
    log_co = np.log(df['Close'] / df['Open'])
    gk = 0.5 * log_hl**2 - (2 * np.log(2) - 1) * log_co**2
    return np.sqrt(gk.rolling(window=window).mean())
