"""
Normalize & Split — Step 7a/7b
================================
Expanding-window Z-score normalization (no lookahead) and
chronological train/val/test split at regime boundaries.

Normalization:
    z_t = (x_t - μ_{1:t}) / σ_{1:t}
    Expanding window ensures no future information leaks.
    Binary flags and cyclical sin/cos features are excluded.

Split boundaries:
    Train: 2013-02 → 2019-12  (post GARCH warm-up, 2 elections)
    Val:   2020-01 → 2021-12  (COVID crash + recovery)
    Test:  2022-01 → 2024-12  (post-COVID, rate hikes, 2024 election)
"""

import json
import numpy as np
import pandas as pd
from pathlib import Path


# Columns to EXCLUDE from normalization
# (binary flags, cyclical encodings already bounded, dates)
EXCLUDE_FROM_NORM = {
    "Date",
    "Regime_Flag",
    "SIP_Sin", "SIP_Cos",
    "dow_sin", "dow_cos",
    "month_sin", "month_cos",
    "is_month_start", "is_month_end",
    "election_window_30d",
    "fii_dii_is_proxy",
    "target_vol",  # target is normalized separately or not at all
}


def expanding_zscore(df: pd.DataFrame, min_periods: int = 252) -> tuple[pd.DataFrame, dict]:
    """
    Apply expanding-window Z-score normalization.

    For each feature column:
        z_t = (x_t - μ_{1:t}) / σ_{1:t}

    Parameters
    ----------
    df : pd.DataFrame
        Dataset with features.
    min_periods : int
        Minimum observations before Z-score kicks in.

    Returns
    -------
    df_normalized : pd.DataFrame
        Z-score normalized dataset.
    norm_params : dict
        Final μ and σ per feature (for inference-time normalization).
    """
    df_norm = df.copy()
    norm_params = {}

    # Identify numeric columns to normalize
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    cols_to_norm = [c for c in numeric_cols if c not in EXCLUDE_FROM_NORM]

    print(f"Normalizing {len(cols_to_norm)} features (expanding Z-score, min_periods={min_periods})")

    for col in cols_to_norm:
        series = df[col].astype(float)
        expanding_mean = series.expanding(min_periods=min_periods).mean()
        expanding_std = series.expanding(min_periods=min_periods).std()

        # Avoid division by zero
        expanding_std = expanding_std.replace(0, 1e-8)

        df_norm[col] = (series - expanding_mean) / expanding_std

        # Save final params for inference
        norm_params[col] = {
            "mean": float(series.mean()),
            "std": float(series.std()),
            "expanding_final_mean": float(expanding_mean.iloc[-1]) if len(expanding_mean) > 0 else 0.0,
            "expanding_final_std": float(expanding_std.iloc[-1]) if len(expanding_std) > 0 else 1.0,
        }

    return df_norm, norm_params


def chronological_split(
    df: pd.DataFrame,
    train_end: str = "2019-12-31",
    val_end: str = "2021-12-31",
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Split dataset chronologically at regime boundaries.

    Train: start → train_end  (effective start ~Feb 2013 after GARCH warm-up NaN drop)
    Val:   train_end+1 → val_end  (COVID regime)
    Test:  val_end+1 → end  (post-COVID)
    """
    dates = pd.to_datetime(df["Date"])

    train = df[dates <= train_end].copy()
    val = df[(dates > train_end) & (dates <= val_end)].copy()
    test = df[dates > val_end].copy()

    print(f"Split — Train: {len(train)} rows ({dates[dates <= train_end].min().date()} → {train_end})")
    print(f"         Val:   {len(val)} rows ({train_end} → {val_end})")
    print(f"         Test:  {len(test)} rows ({val_end} → {dates.max().date()})")

    return train, val, test


def normalize_and_split(
    df: pd.DataFrame,
    output_dir: str = "data/processed",
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Full pipeline: normalize then split.

    Outputs:
        - train.csv, val.csv, test.csv
        - normalization_params.json
        - master_dataset_final.csv (unnormalized, all features)
    """
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)

    # Save unnormalized final dataset
    df.to_csv(output / "master_dataset_final.csv", index=False)
    print(f"Saved master_dataset_final.csv ({df.shape})")

    # Normalize
    df_norm, norm_params = expanding_zscore(df, min_periods=252)

    # Drop rows where normalization couldn't be applied (warm-up period)
    # These will have NaN in normalized columns
    numeric_cols = [c for c in df_norm.select_dtypes(include=[np.number]).columns
                    if c not in EXCLUDE_FROM_NORM]
    before = len(df_norm)
    df_norm = df_norm.dropna(subset=numeric_cols).reset_index(drop=True)
    print(f"Dropped {before - len(df_norm)} rows from warm-up period")

    # Split
    train, val, test = chronological_split(df_norm)

    # Save
    train.to_csv(output / "train.csv", index=False)
    val.to_csv(output / "val.csv", index=False)
    test.to_csv(output / "test.csv", index=False)

    with open(output / "normalization_params.json", "w") as f:
        json.dump(norm_params, f, indent=2)

    print(f"\nSaved: train.csv ({train.shape}), val.csv ({val.shape}), test.csv ({test.shape})")
    print(f"Saved: normalization_params.json ({len(norm_params)} features)")

    return train, val, test


if __name__ == "__main__":
    df = pd.read_csv("data/processed/master_dataset_final.csv")
    df["Date"] = pd.to_datetime(df["Date"])
    train, val, test = normalize_and_split(df)
