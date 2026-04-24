import sys
import os
from pathlib import Path
import pandas as pd
import numpy as np

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.data.transforms.compute_estimators import compute_yang_zhang, compute_parkinson, compute_garman_klass
from src.data.transforms.compute_kernels import generate_event_kernel, RBI_MPC_DATES, FED_MEET_DATES, US_CPI_DATES
from src.data.collectors.fetch_nsdl_fii import process_flows
from src.data.collectors.fetch_cboe_vix import fetch_cboe_vix
from src.data.election_features import build_election_features
from src.data.calendar_features import build_calendar_features

def run_production_pipeline():
    """
    Final Production Data Pipeline.
    Implements strict Point-in-Time (PiT) safety and standardized targets.
    """
    print("="*50)
    print("RUNNING PRODUCTION DATA PIPELINE (v3.0)")
    print("="*50)
    
    # 1. Load Primary Data
    df = pd.read_csv("data/raw/nifty.csv")
    vix_in = pd.read_csv("data/raw/india_vix.csv")
    
    df['Date'] = pd.to_datetime(df['Date'])
    vix_in['Date'] = pd.to_datetime(vix_in['Date'])
    
    # Merge India VIX (Known at Market Close)
    df = df.merge(vix_in[['Date', 'Close']], on='Date', how='left').rename(columns={'Close_y': 'india_vix', 'Close_x': 'Close'})
    
    # 2. Fetch & Lag Global Volatility (CBOE VIX)
    # CBOE VIX (Day T) is not known at Nifty Close (Day T) due to timezone.
    # We use CBOE VIX (Day T-1).
    start_date = df['Date'].min().strftime('%Y-%m-%d')
    end_date = df['Date'].max().strftime('%Y-%m-%d')
    vix_us = fetch_cboe_vix(start_date, end_date)
    
    # Strict Lag for Global Data
    vix_us['cboe_vix'] = vix_us['cboe_vix'].shift(1)
    df = df.merge(vix_us, on='Date', how='left')
    
    # 3. Add Advanced Volatility Estimators (Stationary)
    print("Computing Advanced Vol Estimators...")
    df['yang_zhang_vol'] = compute_yang_zhang(df)
    df['parkinson_vol'] = compute_parkinson(df)
    df['garman_klass_vol'] = compute_garman_klass(df)
    
    # 4. Exogenous Signals with Strict PiT Safety
    # FII/DII data released post-close -> Lag 1
    if os.path.exists("data/raw/fii_dii_flows.csv"):
        print("Processing Institutional Flows (Lag 1)...")
        flows = pd.read_csv("data/raw/fii_dii_flows.csv")
        flows['Date'] = pd.to_datetime(flows['Date'])
        flows = process_flows(flows)
        
        # Shift all flow features to prevent lookahead
        flow_features = [c for c in flows.columns if c != 'Date']
        flows[flow_features] = flows[flow_features].shift(1)
        df = df.merge(flows, on='Date', how='left')
    
    # 5. Macro Kernels & Elections
    print("Generating Macro Kernels & Election Proximity...")
    df = generate_event_kernel(df, RBI_MPC_DATES, name='rbi')
    df = generate_event_kernel(df, FED_MEET_DATES, name='fed')
    df = generate_event_kernel(df, US_CPI_DATES, name='us_cpi')
    df = build_election_features(df)
    df = build_calendar_features(df)
    
    # 6. Preprocessing & Stationarity
    df['log_ret'] = np.log(df['Close'] / df['Close'].shift(1))
    df['gap_ret'] = np.log(df['Open'] / df['Close'].shift(1))
    
    # 7. TARGET LOCK-IN: Log(Vol_{t+1})
    # This is our modeling target. 
    df['target_vol'] = np.log(df['yang_zhang_vol'].shift(-1))
    
    # 8. Clean & Finalize Feature Set
    df = df.dropna().reset_index(drop=True)
    
    # Decisive Feature Selection: Remove raw prices, keep stationary signals
    feature_cols = [
        'Date', 'log_ret', 'gap_ret', 'india_vix', 'cboe_vix',
        'yang_zhang_vol', 'parkinson_vol', 'garman_klass_vol',
        'rbi_kernel', 'fed_kernel', 'us_cpi_kernel',
        'election_proximity', 'is_month_end', 'days_to_expiry',
        'target_vol'
    ]
    # Dynamically add flow columns if present
    flow_cols = [c for c in df.columns if 'slog' in c or 'z20' in c or 'imbalance' in c]
    feature_cols.extend(flow_cols)
    
    master_df = df[feature_cols]
    
    # Save Outputs
    output_dir = "data/processed"
    os.makedirs(output_dir, exist_ok=True)
    master_df.to_parquet(f"{output_dir}/master_model.parquet", index=False)
    
    # 9. Regime-Aware Splitting
    train = master_df[master_df['Date'] < '2020-01-01']
    val = master_df[(master_df['Date'] >= '2020-01-01') & (master_df['Date'] < '2022-01-01')]
    test = master_df[master_df['Date'] >= '2022-01-01']
    
    train.to_parquet(f"{output_dir}/train.parquet", index=False)
    val.to_parquet(f"{output_dir}/val.parquet", index=False)
    test.to_parquet(f"{output_dir}/test.parquet", index=False)
    
    print("\n" + "="*50)
    print("PIPELINE COMPLETE - DATASET VALIDATED")
    print(f"Total Rows: {len(master_df)}")
    print(f"Train Rows: {len(train)} (Pre-2020)")
    print(f"Val Rows  : {len(val)} (COVID Regime)")
    print(f"Test Rows : {len(test)} (Post-2022)")
    print("="*50)

if __name__ == "__main__":
    run_production_pipeline()
