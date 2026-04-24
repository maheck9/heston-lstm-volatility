import pandas as pd
import numpy as np
from statsmodels.tsa.stattools import adfuller
import os

def validate_modeling_dataset(file_path: str):
    """
    Institutional Audit for Modeling Readiness.
    Checks for: Stationarity, Target Leakage, and Data Continuity.
    """
    print("="*50)
    print(f"AUDITING DATASET: {os.path.basename(file_path)}")
    print("="*50)
    
    df = pd.read_parquet(file_path)
    
    # 1. Target Leakage Check
    # Correlation between Feature(t) and Target(t) should not be ~1.0
    # since Target(t) is defined as next-day volatility.
    leakage_found = False
    for col in df.columns:
        if col in ['Date', 'target_vol']: continue
        corr = df[col].corr(df['target_vol'])
        if abs(corr) > 0.99:
            print(f"⚠️  POSSIBLE LEAKAGE: '{col}' has {corr:.4f} correlation with target.")
            leakage_found = True
            
    if not leakage_found:
        print("✅ No obvious target leakage detected.")
        
    # 2. Stationarity Audit (ADF Test)
    print("\nRunning Stationarity Audit (ADF Test)...")
    non_stationary = []
    for col in df.columns:
        if col in ['Date', 'target_vol'] or df[col].dtype == 'bool': continue
        res = adfuller(df[col].dropna())
        p_val = res[1]
        if p_val > 0.05:
            non_stationary.append((col, p_val))
            
    if not non_stationary:
        print("✅ All features are stationary (p < 0.05).")
    else:
        for col, p in non_stationary:
            print(f"❌ NON-STATIONARY: '{col}' (p={p:.4f})")
            
    # 3. Data Continuity & Nulls
    null_counts = df.isnull().sum()
    if null_counts.sum() == 0:
        print("✅ Zero null values detected.")
    else:
        print(f"⚠️  NULLS DETECTED:\n{null_counts[null_counts > 0]}")
        
    # 4. Target Distribution
    print(f"\nTarget Stats (Log-Vol):")
    print(df['target_vol'].describe())
    
    print("="*50)
    print("AUDIT COMPLETE")
    print("="*50)

if __name__ == "__main__":
    path = "data/processed/master_model.parquet"
    if os.path.exists(path):
        validate_modeling_dataset(path)
    else:
        print(f"Error: {path} not found.")
