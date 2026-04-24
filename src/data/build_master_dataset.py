"""
Master Dataset Builder — Orchestrator
=======================================
Runs the full feature engineering pipeline:

    Stage 2 (existing) → Election → Calendar → Technical →
    FII/DII → GARCH → Final Assembly → Normalize → Split → Report

Usage:
    python src/data/build_master_dataset.py          # full pipeline
    python src/data/build_master_dataset.py --skip-garch  # skip slow GARCH step
"""

import sys
import time
import argparse
from pathlib import Path

import pandas as pd
import numpy as np

# Add project root to path for imports
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.data.election_features import build_election_features
from src.data.calendar_features import build_calendar_features
from src.data.features import build_technical_features
from src.data.garch_features import build_garch_features
from src.data.fetch_fii_dii_nse import build_fii_dii_features
from src.data.normalize_and_split import normalize_and_split
from src.data.data_quality_report import generate_quality_report


def build_pipeline(skip_garch: bool = False):
    """
    Run the full feature engineering pipeline.

    Starts from master_dataset_stage2.csv and produces:
        - master_dataset_final.csv (all features, unnormalized)
        - train.csv, val.csv, test.csv (normalized, split)
        - normalization_params.json
        - data_quality_report.txt
    """
    t0 = time.time()

    # ── Load Stage 2 ─────────────────────────────────────────────────
    print("=" * 60)
    print("LOADING STAGE 2 DATASET")
    print("=" * 60)
    df = pd.read_csv("data/processed/master_dataset_stage2.csv")
    df["Date"] = pd.to_datetime(df["Date"])
    print(f"Loaded: {df.shape[0]} rows × {df.shape[1]} columns")
    print(f"Date range: {df['Date'].min().date()} → {df['Date'].max().date()}")
    print(f"Columns: {list(df.columns)}")

    # ── Step 2: Election Features ─────────────────────────────────────
    print("\n" + "=" * 60)
    print("STEP 2: ELECTION PROXIMITY FEATURES")
    print("=" * 60)
    df = build_election_features(df)
    print(f"Added: days_to_election, election_proximity, election_window_30d")
    print(f"Shape: {df.shape}")

    # ── Step 3: Calendar Features ─────────────────────────────────────
    print("\n" + "=" * 60)
    print("STEP 3: CALENDAR & EXPIRY FEATURES")
    print("=" * 60)
    df = build_calendar_features(df)
    print(f"Added: dow_sin/cos, month_sin/cos, month_start/end, expiry features")
    print(f"Shape: {df.shape}")

    # ── Step 4: Technical Features ────────────────────────────────────
    print("\n" + "=" * 60)
    print("STEP 4: TECHNICAL FEATURES")
    print("=" * 60)
    df = build_technical_features(df)
    print(f"Added: GK, Parkinson, RSI, ATR, volume_ratio, returns, vol_of_vol")
    print(f"Shape: {df.shape}")

    # ── Step 1: FII/DII Features ──────────────────────────────────────
    print("\n" + "=" * 60)
    print("STEP 1: FII/DII NET FLOW FEATURES")
    print("=" * 60)
    df = build_fii_dii_features(df)
    print(f"Added: FII/DII flows, ratio, MAs")
    print(f"Shape: {df.shape}")

    # ── Step 5: GARCH Features ────────────────────────────────────────
    if skip_garch:
        print("\n" + "=" * 60)
        print("STEP 5: GARCH — SKIPPED (--skip-garch flag)")
        print("=" * 60)
    else:
        print("\n" + "=" * 60)
        print("STEP 5: GARCH(1,1) ROLLING FORECAST")
        print("=" * 60)
        df = build_garch_features(df)
        print(f"Added: garch_vol_1d, garch_residual")
    print(f"Shape: {df.shape}")

    # ── Drop NaN rows from feature warm-up periods ────────────────────
    print("\n" + "=" * 60)
    print("CLEANING: DROP WARM-UP NaN ROWS")
    print("=" * 60)
    before = len(df)
    # Only drop rows where core features are NaN (warm-up periods)
    # Don't blanket-drop — some columns (GARCH) may be intentionally absent
    core_check_cols = [c for c in df.columns if c not in {
        "Date", "fii_dii_is_proxy",
        "garch_vol_1d", "garch_residual",  # absent when --skip-garch
    }]
    df = df.dropna(subset=core_check_cols).reset_index(drop=True)
    print(f"Dropped {before - len(df)} rows (warm-up periods)")
    print(f"Effective date range: {df['Date'].min().date()} → {df['Date'].max().date()}")
    print(f"Final shape: {df.shape}")

    # ── Step 7a: Save unnormalized final dataset ──────────────────────
    print("\n" + "=" * 60)
    print("STEP 7: FINAL ASSEMBLY, NORMALIZATION, SPLIT")
    print("=" * 60)

    # ── Step 7b/7c: Normalize and split ───────────────────────────────
    train, val, test = normalize_and_split(df)

    # ── Step 7d: Quality report ───────────────────────────────────────
    print("\n" + "=" * 60)
    print("DATA QUALITY REPORT")
    print("=" * 60)
    # Use unnormalized data for the report
    df_final = pd.read_csv("data/processed/master_dataset_final.csv")
    df_final["Date"] = pd.to_datetime(df_final["Date"])
    generate_quality_report(df_final)

    # ── Summary ───────────────────────────────────────────────────────
    elapsed = time.time() - t0
    print("\n" + "=" * 60)
    print("PIPELINE COMPLETE")
    print("=" * 60)
    print(f"Total time: {elapsed:.1f}s ({elapsed/60:.1f} min)")
    print(f"\nOutput files:")
    print(f"  data/processed/master_dataset_final.csv  ({df.shape})")
    print(f"  data/processed/train.csv                 ({train.shape})")
    print(f"  data/processed/val.csv                   ({val.shape})")
    print(f"  data/processed/test.csv                  ({test.shape})")
    print(f"  data/processed/normalization_params.json")
    print(f"  data/processed/data_quality_report.txt")

    print(f"\nFeature count: {df.shape[1]} columns")
    print(f"Columns: {list(df.columns)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Build master feature dataset")
    parser.add_argument(
        "--skip-garch",
        action="store_true",
        help="Skip GARCH computation (saves ~3 minutes)",
    )
    args = parser.parse_args()
    build_pipeline(skip_garch=args.skip_garch)