"""
Election Proximity Features — Step 2
=====================================
Computes election-proximity features using ECI result dates.

Uses RESULT dates (not voting dates) because market uncertainty
resolves on the announcement, not the vote itself.

Includes: Lok Sabha general elections + 5 major state elections
(MH, UP, GJ, KA, WB) that historically moved Nifty.
"""

import numpy as np
import pandas as pd


# ── ECI Result Dates ──────────────────────────────────────────────────
# Format: (date_str, label) for traceability

ELECTION_RESULT_DATES = [
    # Lok Sabha General Elections
    ("2009-05-16", "LS_2009"),
    ("2014-05-16", "LS_2014"),
    ("2019-05-23", "LS_2019"),
    ("2024-06-04", "LS_2024"),

    # Uttar Pradesh Assembly
    ("2012-03-06", "UP_2012"),
    ("2017-03-11", "UP_2017"),
    ("2022-03-10", "UP_2022"),

    # Gujarat Assembly
    ("2012-12-20", "GJ_2012"),
    ("2017-12-18", "GJ_2017"),
    ("2022-12-08", "GJ_2022"),

    # Maharashtra Assembly
    ("2014-10-19", "MH_2014"),
    ("2019-10-24", "MH_2019"),
    ("2024-11-23", "MH_2024"),

    # Karnataka Assembly
    ("2013-05-08", "KA_2013"),
    ("2018-05-15", "KA_2018"),
    ("2023-05-13", "KA_2023"),

    # West Bengal Assembly
    ("2011-05-13", "WB_2011"),
    ("2016-05-19", "WB_2016"),
    ("2021-05-02", "WB_2021"),
]


def build_election_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add election proximity features to a DataFrame with a 'Date' column.

    Columns produced:
        - days_to_election: signed int, negative = days until next result,
                            positive = days since last result
        - election_proximity: exp(-|days| / 30), peaks at 1.0 on result day
        - election_window_30d: binary, 1 if within ±30 days of any result

    Parameters
    ----------
    df : pd.DataFrame
        Must contain a datetime 'Date' column.

    Returns
    -------
    pd.DataFrame
        Input DataFrame with 3 new columns appended.
    """
    df = df.copy()
    dates = pd.to_datetime(df["Date"])

    election_dates = pd.to_datetime([d for d, _ in ELECTION_RESULT_DATES])
    election_dates_sorted = np.sort(election_dates.values)

    days_to_nearest = np.empty(len(dates), dtype=float)

    for i, d in enumerate(dates):
        # Signed distance to every election result date
        deltas = (election_dates_sorted - d.to_datetime64()).astype("timedelta64[D]").astype(float)

        # Find nearest past (most recent result) and nearest future (next result)
        past_mask = deltas <= 0
        future_mask = deltas > 0

        if future_mask.any():
            # Days until next result (negative convention: approaching)
            days_until_next = deltas[future_mask].min()
        else:
            days_until_next = np.inf

        if past_mask.any():
            # Days since last result (positive)
            days_since_last = -deltas[past_mask].max()  # max of negative = closest to 0
        else:
            days_since_last = np.inf

        # Use whichever is closer
        if days_until_next <= days_since_last:
            days_to_nearest[i] = -days_until_next  # negative = approaching
        else:
            days_to_nearest[i] = days_since_last  # positive = receding

    df["days_to_election"] = days_to_nearest.astype(int)
    df["election_proximity"] = np.exp(-np.abs(days_to_nearest) / 30.0)
    df["election_window_30d"] = (np.abs(days_to_nearest) <= 30).astype(int)

    return df


if __name__ == "__main__":
    stage2 = pd.read_csv("data/processed/master_dataset_stage2.csv")
    stage2["Date"] = pd.to_datetime(stage2["Date"])

    result = build_election_features(stage2)

    print("Election feature sample (around 2014 LS election):")
    mask = (result["Date"] >= "2014-05-01") & (result["Date"] <= "2014-05-31")
    print(result.loc[mask, ["Date", "days_to_election", "election_proximity", "election_window_30d"]])

    print(f"\nRows within 30d window: {result['election_window_30d'].sum()}")
    print(f"Max proximity: {result['election_proximity'].max():.4f}")
    print(f"Shape: {result.shape}")
