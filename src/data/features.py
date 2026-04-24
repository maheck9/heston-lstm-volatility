"""
Technical Features — Step 4
============================
OHLCV-derived technical indicators that supplement the three
exogenous channels (FII flows, election proximity, SIP seasonality).

NOTE: For ablation study, these form a 4th group ("technical features
only") to isolate the contribution of exogenous vs technical signals.
"""

import numpy as np
import pandas as pd


def _garman_klass(df: pd.DataFrame, window: int = 20) -> pd.Series:
    """
    Garman-Klass volatility estimator.
    Uses OHLC data — more efficient than close-to-close estimators.

    GK = sqrt( (1/n) * Σ [0.5*(ln(H/L))^2 - (2ln2-1)*(ln(C/O))^2] )
    """
    log_hl = np.log(df["High"] / df["Low"])
    log_co = np.log(df["Close"] / df["Open"])

    gk_daily = 0.5 * log_hl**2 - (2 * np.log(2) - 1) * log_co**2
    return np.sqrt(gk_daily.rolling(window).mean())


def _parkinson(df: pd.DataFrame, window: int = 20) -> pd.Series:
    """
    Parkinson range-based volatility estimator.
    Uses only High/Low — more efficient than close-to-close.

    P = sqrt( (1 / 4n*ln2) * Σ (ln(H/L))^2 )
    """
    log_hl_sq = np.log(df["High"] / df["Low"]) ** 2
    return np.sqrt(log_hl_sq.rolling(window).mean() / (4 * np.log(2)))


def _rsi(series: pd.Series, period: int = 14) -> pd.Series:
    """
    Relative Strength Index.
    RSI correlates with vol regimes: extreme RSI → higher vol.
    """
    delta = series.diff()
    gain = delta.where(delta > 0, 0.0)
    loss = -delta.where(delta < 0, 0.0)

    avg_gain = gain.ewm(alpha=1 / period, min_periods=period).mean()
    avg_loss = loss.ewm(alpha=1 / period, min_periods=period).mean()

    rs = avg_gain / (avg_loss + 1e-10)
    return 100 - (100 / (1 + rs))


def _atr(df: pd.DataFrame, period: int = 14) -> pd.Series:
    """
    Average True Range — measures market volatility via price range.
    """
    high_low = df["High"] - df["Low"]
    high_close_prev = (df["High"] - df["Close"].shift(1)).abs()
    low_close_prev = (df["Low"] - df["Close"].shift(1)).abs()

    true_range = pd.concat([high_low, high_close_prev, low_close_prev], axis=1).max(axis=1)
    return true_range.ewm(span=period, min_periods=period).mean()


def build_technical_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add technical indicator features to a DataFrame with OHLCV columns.

    Columns produced:
        - garman_klass_vol: 20-day GK volatility estimator
        - parkinson_vol: 20-day Parkinson volatility estimator
        - rsi_14: 14-day RSI
        - atr_14: 14-day Average True Range
        - volume_ratio: Volume / 20-day MA volume (spike detection)
        - return_5d: 5-day cumulative log return
        - return_20d: 20-day cumulative log return
        - vol_of_vol: 20-day std of rv_20 (volatility clustering signal)

    Parameters
    ----------
    df : pd.DataFrame
        Must contain: Open, High, Low, Close, Volume, return, rv_20

    Returns
    -------
    pd.DataFrame
        Input DataFrame with 8 new columns appended.
    """
    df = df.copy()

    # ── Range-based volatility estimators ─────────────────────────────
    df["garman_klass_vol"] = _garman_klass(df, window=20)
    df["parkinson_vol"] = _parkinson(df, window=20)

    # ── Momentum ──────────────────────────────────────────────────────
    df["rsi_14"] = _rsi(df["Close"], period=14)

    # ── True Range ────────────────────────────────────────────────────
    df["atr_14"] = _atr(df, period=14)

    # ── Volume spike detection ────────────────────────────────────────
    vol_ma_20 = df["Volume"].rolling(20).mean()
    df["volume_ratio"] = df["Volume"] / (vol_ma_20 + 1e-10)

    # ── Multi-horizon returns ─────────────────────────────────────────
    df["return_5d"] = df["return"].rolling(5).sum()
    df["return_20d"] = df["return"].rolling(20).sum()

    # ── Volatility of volatility ──────────────────────────────────────
    df["vol_of_vol"] = df["rv_20"].rolling(20).std()

    return df


if __name__ == "__main__":
    stage2 = pd.read_csv("data/processed/master_dataset_stage2.csv")
    stage2["Date"] = pd.to_datetime(stage2["Date"])

    result = build_technical_features(stage2)

    print("Technical feature sample:")
    print(result[["Date", "garman_klass_vol", "parkinson_vol", "rsi_14",
                   "atr_14", "volume_ratio", "return_5d", "return_20d",
                   "vol_of_vol"]].tail(10))
    print(f"\nNaN counts per feature:")
    for col in ["garman_klass_vol", "parkinson_vol", "rsi_14", "atr_14",
                "volume_ratio", "return_5d", "return_20d", "vol_of_vol"]:
        print(f"  {col}: {result[col].isna().sum()}")
    print(f"Shape: {result.shape}")
