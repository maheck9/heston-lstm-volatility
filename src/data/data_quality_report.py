"""
Data Quality Report — Step 7c
===============================
Generates comprehensive diagnostics for the final feature dataset.

Report includes:
    - Missing value analysis
    - Feature-target correlations
    - Variance Inflation Factor (VIF) for multicollinearity
    - Distribution statistics (skew, kurtosis)
    - Proxy flag statistics
    - Train/Val/Test distribution comparison
"""

import numpy as np
import pandas as pd
from pathlib import Path

try:
    from statsmodels.stats.outliers_influence import variance_inflation_factor
    HAS_VIF = True
except ImportError:
    HAS_VIF = False


def generate_quality_report(
    df: pd.DataFrame,
    output_path: str = "data/processed/data_quality_report.txt",
    target_col: str = "target_vol",
) -> str:
    """
    Generate a comprehensive data quality report.

    Parameters
    ----------
    df : pd.DataFrame
        The final (unnormalized) dataset with all features.
    output_path : str
        Where to write the report.
    target_col : str
        Name of the target column.

    Returns
    -------
    str
        The report text.
    """
    lines = []
    lines.append("=" * 72)
    lines.append("HESTON-LSTM VOLATILITY — DATA QUALITY REPORT")
    lines.append("=" * 72)
    lines.append(f"\nDataset shape: {df.shape[0]} rows × {df.shape[1]} columns")
    lines.append(f"Date range: {df['Date'].min()} → {df['Date'].max()}")
    lines.append(f"Target column: {target_col}")

    # ── 1. Missing Values ─────────────────────────────────────────────
    lines.append("\n" + "─" * 72)
    lines.append("1. MISSING VALUES")
    lines.append("─" * 72)

    missing = df.isnull().sum()
    missing_pct = (missing / len(df) * 100).round(2)
    missing_df = pd.DataFrame({"Count": missing, "Pct": missing_pct})
    missing_df = missing_df[missing_df["Count"] > 0].sort_values("Count", ascending=False)

    if len(missing_df) == 0:
        lines.append("No missing values ✓")
    else:
        lines.append(missing_df.to_string())

    # ── 2. Feature-Target Correlations ────────────────────────────────
    lines.append("\n" + "─" * 72)
    lines.append(f"2. FEATURE CORRELATIONS WITH '{target_col}'")
    lines.append("─" * 72)

    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    if target_col in numeric_cols:
        corrs = df[numeric_cols].corr()[target_col].drop(target_col).sort_values(
            key=abs, ascending=False
        )
        lines.append(f"{'Feature':<30} {'Correlation':>12}")
        lines.append("-" * 44)
        for feat, corr in corrs.items():
            marker = " ***" if abs(corr) > 0.5 else (" **" if abs(corr) > 0.3 else "")
            lines.append(f"{feat:<30} {corr:>12.4f}{marker}")
        lines.append("\n*** = |corr| > 0.5, ** = |corr| > 0.3")

    # ── 3. VIF (Multicollinearity) ────────────────────────────────────
    lines.append("\n" + "─" * 72)
    lines.append("3. VARIANCE INFLATION FACTOR (VIF)")
    lines.append("─" * 72)

    exclude_vif = {"Date", target_col, "fii_dii_is_proxy"}
    vif_cols = [c for c in numeric_cols if c not in exclude_vif]

    if HAS_VIF and len(vif_cols) > 1:
        # Use subset to avoid singular matrix
        vif_df = df[vif_cols].dropna()
        if len(vif_df) > 100:
            try:
                vif_data = pd.DataFrame()
                vif_data["Feature"] = vif_cols
                vif_data["VIF"] = [
                    variance_inflation_factor(vif_df.values, i)
                    for i in range(len(vif_cols))
                ]
                vif_data = vif_data.sort_values("VIF", ascending=False)

                lines.append(f"{'Feature':<30} {'VIF':>8}")
                lines.append("-" * 40)
                for _, row in vif_data.iterrows():
                    marker = " ⚠ HIGH" if row["VIF"] > 10 else ""
                    lines.append(f"{row['Feature']:<30} {row['VIF']:>8.2f}{marker}")
                lines.append("\n⚠ VIF > 10 suggests multicollinearity — consider dropping or combining")
            except Exception as e:
                lines.append(f"VIF computation failed: {e}")
    else:
        lines.append("VIF computation skipped (statsmodels not available or insufficient columns)")

    # ── 4. Distribution Statistics ────────────────────────────────────
    lines.append("\n" + "─" * 72)
    lines.append("4. DISTRIBUTION STATISTICS")
    lines.append("─" * 72)

    stats_cols = [c for c in numeric_cols if c not in {"Date", "fii_dii_is_proxy"}]
    if stats_cols:
        stats = df[stats_cols].describe().T
        stats["skew"] = df[stats_cols].skew()
        stats["kurtosis"] = df[stats_cols].kurtosis()
        lines.append(stats[["mean", "std", "min", "max", "skew", "kurtosis"]].round(4).to_string())

    # ── 5. Proxy Flag Statistics ──────────────────────────────────────
    lines.append("\n" + "─" * 72)
    lines.append("5. PROXY FLAG STATISTICS")
    lines.append("─" * 72)

    proxy_cols = [c for c in df.columns if "proxy" in c.lower() or "is_proxy" in c.lower()]
    if proxy_cols:
        for col in proxy_cols:
            true_count = df[col].sum()
            pct = (true_count / len(df) * 100) if len(df) > 0 else 0.0
            lines.append(f"{col}: {true_count} / {len(df)} ({pct:.1f}%) proxy rows")
    else:
        lines.append("No proxy flag columns found")

    # ── 6. Feature Count by Category ──────────────────────────────────
    lines.append("\n" + "─" * 72)
    lines.append("6. FEATURE CATEGORIES (for ablation study)")
    lines.append("─" * 72)

    categories = {
        "OHLCV / Base": ["Open", "High", "Low", "Close", "Volume", "return", "rv_20"],
        "Exogenous (paper's novel claim)": [
            "FII_Net_Flow", "DII_Net_Flow", "FII_DII_Ratio",
            "FII_Flow_5d_MA", "FII_Flow_20d_MA",
            "election_proximity", "days_to_election", "election_window_30d",
            "SIP_Sin", "SIP_Cos",
        ],
        "Technical (ablation group 4)": [
            "garman_klass_vol", "parkinson_vol", "rsi_14", "atr_14",
            "volume_ratio", "return_5d", "return_20d", "vol_of_vol",
        ],
        "Calendar": [
            "dow_sin", "dow_cos", "month_sin", "month_cos",
            "is_month_start", "is_month_end",
            "days_to_expiry", "expiry_proximity",
        ],
        "GARCH": ["garch_vol_1d", "garch_residual"],
        "Market regime": ["India_VIX", "Regime_Flag"],
    }

    for cat, feats in categories.items():
        present = [f for f in feats if f in df.columns]
        missing_feats = [f for f in feats if f not in df.columns]
        lines.append(f"\n{cat}: {len(present)} / {len(feats)} features present")
        if present:
            lines.append(f"  Present: {', '.join(present)}")
        if missing_feats:
            lines.append(f"  Missing: {', '.join(missing_feats)}")

    lines.append("\n" + "=" * 72)
    lines.append("END OF REPORT")
    lines.append("=" * 72)

    report = "\n".join(lines)

    # Write to file
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        f.write(report)

    print(f"Quality report saved to {output_path}")
    return report


if __name__ == "__main__":
    df = pd.read_csv("data/processed/master_dataset_final.csv")
    df["Date"] = pd.to_datetime(df["Date"])
    report = generate_quality_report(df)
    print(report)
