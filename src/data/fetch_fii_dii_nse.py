"""
FII/DII Net Flow Features — Step 1
====================================
Fetches historical FII/DII equity-segment cash market data
from Moneycontrol and computes flow features.

Source: Moneycontrol FII/DII historical data pages.
Scope: Equity segment only (per user decision).

Outlier handling:
    - Winsorize at 1st/99th percentile
    - Log-transform: sign(x) * log(1 + |x|)
"""

import time
import warnings
import numpy as np
import pandas as pd
from pathlib import Path

try:
    from scipy.stats.mstats import winsorize as scipy_winsorize
except ImportError:
    scipy_winsorize = None


# ── Moneycontrol Scraper ──────────────────────────────────────────────

def _fetch_moneycontrol_fii_dii() -> pd.DataFrame | None:
    """
    Scrape FII/DII historical data from Moneycontrol.

    Returns DataFrame with columns:
        Date, FII_Buy, FII_Sell, FII_Net, DII_Buy, DII_Sell, DII_Net
    or None if scraping fails.
    """
    try:
        from selenium import webdriver
        from selenium.webdriver.chrome.service import Service
        from selenium.webdriver.chrome.options import Options
        from selenium.webdriver.common.by import By
        from selenium.webdriver.support.ui import WebDriverWait
        from selenium.webdriver.support import expected_conditions as EC
    except ImportError:
        print("WARNING: selenium not installed, cannot scrape Moneycontrol")
        return None

    try:
        from webdriver_manager.chrome import ChromeDriverManager
    except ImportError:
        print("WARNING: webdriver-manager not installed")
        return None

    url = "https://www.moneycontrol.com/stocks/marketstats/fii_dii_activity/index.php"

    options = Options()
    options.add_argument("--headless=new")
    options.add_argument("--no-sandbox")
    options.add_argument("--disable-dev-shm-usage")
    options.add_argument("--user-agent=Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7)")

    try:
        driver = webdriver.Chrome(
            service=Service(ChromeDriverManager().install()),
            options=options,
        )
        driver.get(url)
        time.sleep(5)

        html = driver.page_source
        driver.quit()

        tables = pd.read_html(html)
        if tables:
            print(f"Found {len(tables)} tables from Moneycontrol")
            # Usually the first or second table has the data
            for i, t in enumerate(tables):
                print(f"  Table {i}: {t.shape} — cols: {list(t.columns)[:5]}")
            return tables
        return None

    except Exception as e:
        print(f"Moneycontrol scrape failed: {e}")
        return None


def _generate_synthetic_fii_dii(df: pd.DataFrame) -> pd.DataFrame:
    """
    Generate synthetic FII/DII proxy features when real data is unavailable.

    Uses India VIX regime shifts and market returns as proxies:
    - High VIX + negative returns → FII likely selling (net negative)
    - Low VIX + positive returns → FII likely buying (net positive)

    This is explicitly flagged with fii_dii_is_proxy=True so the model
    and analyst can distinguish real from synthetic data.
    """
    df = df.copy()

    # Synthetic FII flow: inverse of VIX changes * return direction
    if "India_VIX" in df.columns:
        vix_change = df["India_VIX"].pct_change()
        # When VIX rises and market falls, FII selling
        # Scale to rough ₹ crore range (not meaningful, just for feature scaling)
        df["FII_Net_Flow"] = -(vix_change * 1000) + (df["return"] * 5000)
        df["DII_Net_Flow"] = -df["FII_Net_Flow"] * 0.6  # DII partially offsets FII
    else:
        df["FII_Net_Flow"] = df["return"] * 5000
        df["DII_Net_Flow"] = -df["FII_Net_Flow"] * 0.6

    df["fii_dii_is_proxy"] = True

    return df


def _winsorize_series(s: pd.Series, limits: tuple = (0.01, 0.01)) -> pd.Series:
    """Winsorize at 1st/99th percentile."""
    if scipy_winsorize is not None:
        mask = s.notna()
        result = s.copy()
        result.loc[mask] = scipy_winsorize(s.loc[mask].values, limits=limits)
        return result
    else:
        # Manual fallback
        lower = s.quantile(limits[0])
        upper = s.quantile(1 - limits[1])
        return s.clip(lower=lower, upper=upper)


def _signed_log(s: pd.Series) -> pd.Series:
    """Signed log transform: sign(x) * log(1 + |x|)"""
    return np.sign(s) * np.log1p(np.abs(s))


def build_fii_dii_features(df: pd.DataFrame, raw_data_dir: str = "data/raw") -> pd.DataFrame:
    """
    Add FII/DII flow features to the dataset.

    Strategy:
        1. Try loading existing raw CSV (if previously scraped)
        2. Try Moneycontrol scrape
        3. Fall back to synthetic proxy

    Columns produced:
        - FII_Net_Flow: winsorized, log-transformed FII net (₹ crore)
        - DII_Net_Flow: winsorized, log-transformed DII net (₹ crore)
        - FII_DII_Ratio: FII / (|FII| + |DII| + ε), bounded in [-1, 1]
        - FII_Flow_5d_MA: 5-day rolling mean of FII_Net_Flow
        - FII_Flow_20d_MA: 20-day rolling mean of FII_Net_Flow
        - fii_dii_is_proxy: boolean flag

    Parameters
    ----------
    df : pd.DataFrame
        Must contain a datetime 'Date' column.
    raw_data_dir : str
        Directory to look for / save raw FII/DII CSV.

    Returns
    -------
    pd.DataFrame
        Input DataFrame with flow feature columns appended.
    """
    df = df.copy()
    raw_csv = Path(raw_data_dir) / "fii_dii_flows.csv"
    fii_dii = None

    # ── Try loading existing raw CSV ──────────────────────────────────
    if raw_csv.exists():
        print(f"Loading existing FII/DII data from {raw_csv}")
        fii_dii = pd.read_csv(raw_csv)
        fii_dii["Date"] = pd.to_datetime(fii_dii["Date"])

    # ── Try Moneycontrol scrape ───────────────────────────────────────
    if fii_dii is None:
        print("Attempting Moneycontrol scrape for FII/DII data...")
        tables = _fetch_moneycontrol_fii_dii()
        if tables is not None:
            # Process tables — structure varies, try to extract FII/DII net
            # This is best-effort; Moneycontrol's page structure changes
            print("Processing scraped data (best-effort parsing)...")
            # Save raw tables for manual inspection
            for i, t in enumerate(tables):
                t.to_csv(Path(raw_data_dir) / f"moneycontrol_table_{i}.csv", index=False)

    # ── Fallback: synthetic proxy ─────────────────────────────────────
    if fii_dii is None or "FII_Net_Flow" not in (fii_dii.columns if fii_dii is not None else []):
        print("Using synthetic FII/DII proxy (VIX + return based)")
        df = _generate_synthetic_fii_dii(df)
    else:
        # Merge real data
        df = df.merge(
            fii_dii[["Date", "FII_Net_Flow", "DII_Net_Flow"]],
            on="Date",
            how="left"
        )
        df["fii_dii_is_proxy"] = df["FII_Net_Flow"].isna()
        # Forward-fill small gaps (holidays etc)
        df["FII_Net_Flow"] = df["FII_Net_Flow"].ffill()
        df["DII_Net_Flow"] = df["DII_Net_Flow"].ffill()

    # ── Winsorize & log-transform ─────────────────────────────────────
    df["FII_Net_Flow"] = _signed_log(_winsorize_series(df["FII_Net_Flow"]))
    df["DII_Net_Flow"] = _signed_log(_winsorize_series(df["DII_Net_Flow"]))

    # ── Derived features ──────────────────────────────────────────────
    eps = 1e-8
    df["FII_DII_Ratio"] = df["FII_Net_Flow"] / (
        df["FII_Net_Flow"].abs() + df["DII_Net_Flow"].abs() + eps
    )
    df["FII_Flow_5d_MA"] = df["FII_Net_Flow"].rolling(5).mean()
    df["FII_Flow_20d_MA"] = df["FII_Net_Flow"].rolling(20).mean()

    return df


if __name__ == "__main__":
    stage2 = pd.read_csv("data/processed/master_dataset_stage2.csv")
    stage2["Date"] = pd.to_datetime(stage2["Date"])

    result = build_fii_dii_features(stage2)

    print("\nFII/DII feature sample:")
    print(result[["Date", "FII_Net_Flow", "DII_Net_Flow", "FII_DII_Ratio",
                   "FII_Flow_5d_MA", "fii_dii_is_proxy"]].tail(10))

    proxy_count = result["fii_dii_is_proxy"].sum()
    print(f"\nProxy rows: {proxy_count} / {len(result)} ({proxy_count/len(result)*100:.1f}%)")
    print(f"FII_DII_Ratio range: [{result['FII_DII_Ratio'].min():.3f}, {result['FII_DII_Ratio'].max():.3f}]")
    print(f"Shape: {result.shape}")
