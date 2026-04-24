"""
Calendar & Expiry Features — Step 3
====================================
Pure date-derived features — no external data needed.

Includes cyclical day-of-week/month encoding, month boundary flags,
and Nifty F&O monthly expiry proximity.

Nifty monthly expiry = last Thursday of the month.
"""

import numpy as np
import pandas as pd
from datetime import timedelta


def _last_thursday(year: int, month: int) -> pd.Timestamp:
    """Find the last Thursday of a given month."""
    # Start from the last day of the month and walk backwards
    if month == 12:
        last_day = pd.Timestamp(year=year + 1, month=1, day=1) - timedelta(days=1)
    else:
        last_day = pd.Timestamp(year=year, month=month + 1, day=1) - timedelta(days=1)

    # Walk back to Thursday (weekday 3)
    offset = (last_day.weekday() - 3) % 7
    return last_day - timedelta(days=offset)


def _build_expiry_calendar(start_year: int, end_year: int) -> list[pd.Timestamp]:
    """Build list of all monthly Nifty expiry dates (last Thursday)."""
    expiries = []
    for year in range(start_year, end_year + 1):
        for month in range(1, 13):
            expiries.append(_last_thursday(year, month))
    return sorted(expiries)


def build_calendar_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add calendar and expiry proximity features to a DataFrame.

    Columns produced:
        - dow_sin, dow_cos: cyclical day-of-week encoding (Mon=0 ... Fri=4)
        - month_sin, month_cos: cyclical month encoding (Jan=1 ... Dec=12)
        - is_month_start: 1 if within first 3 trading days of month
        - is_month_end: 1 if within last 3 trading days of month
        - days_to_expiry: trading days until next Nifty monthly expiry
        - expiry_proximity: exp(-days_to_expiry / 7), peaks on expiry day

    Parameters
    ----------
    df : pd.DataFrame
        Must contain a datetime 'Date' column.

    Returns
    -------
    pd.DataFrame
        Input DataFrame with 8 new columns appended.
    """
    df = df.copy()
    dates = pd.to_datetime(df["Date"])

    # ── Cyclical day-of-week ──────────────────────────────────────────
    dow = dates.dt.dayofweek  # 0=Mon, 4=Fri
    df["dow_sin"] = np.sin(2 * np.pi * dow / 5)
    df["dow_cos"] = np.cos(2 * np.pi * dow / 5)

    # ── Cyclical month ────────────────────────────────────────────────
    month = dates.dt.month
    df["month_sin"] = np.sin(2 * np.pi * month / 12)
    df["month_cos"] = np.cos(2 * np.pi * month / 12)

    # ── Month start/end flags ─────────────────────────────────────────
    # Group by year-month, find first 3 and last 3 trading days
    df["_ym"] = dates.dt.to_period("M")
    df["_rank_asc"] = df.groupby("_ym").cumcount() + 1   # 1-indexed from start
    df["_rank_desc"] = df.groupby("_ym").cumcount(ascending=False) + 1  # from end

    df["is_month_start"] = (df["_rank_asc"] <= 3).astype(int)
    df["is_month_end"] = (df["_rank_desc"] <= 3).astype(int)

    df.drop(columns=["_ym", "_rank_asc", "_rank_desc"], inplace=True)

    # ── Days to expiry ────────────────────────────────────────────────
    start_year = dates.min().year
    end_year = dates.max().year + 1  # buffer
    expiry_dates = _build_expiry_calendar(start_year, end_year)
    expiry_arr = np.array([e.to_datetime64() for e in expiry_dates])

    days_to_exp = np.empty(len(dates), dtype=float)
    for i, d in enumerate(dates):
        # Find next expiry >= current date
        future_mask = expiry_arr >= d.to_datetime64()
        if future_mask.any():
            next_exp = expiry_arr[future_mask][0]
            delta = (next_exp - d.to_datetime64()) / np.timedelta64(1, "D")
            days_to_exp[i] = max(delta, 0)
        else:
            days_to_exp[i] = 0  # shouldn't happen with buffer

    df["days_to_expiry"] = days_to_exp.astype(int)
    df["expiry_proximity"] = np.exp(-days_to_exp / 7.0)

    return df


if __name__ == "__main__":
    stage2 = pd.read_csv("data/processed/master_dataset_stage2.csv")
    stage2["Date"] = pd.to_datetime(stage2["Date"])

    result = build_calendar_features(stage2)

    print("Calendar feature sample:")
    print(result[["Date", "dow_sin", "dow_cos", "month_sin", "month_cos",
                   "is_month_start", "is_month_end",
                   "days_to_expiry", "expiry_proximity"]].head(30))
    print(f"\nMonth-start days: {result['is_month_start'].sum()}")
    print(f"Month-end days: {result['is_month_end'].sum()}")
    print(f"Shape: {result.shape}")
