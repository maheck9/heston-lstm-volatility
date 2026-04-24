"""
GARCH(1,1) Rolling Forecast — Step 5
======================================
Expanding-window GARCH(1,1) with strict no-lookahead constraint.

Architecture:
    - 252-day minimum warm-up for stable parameter estimation
    - Re-fit every 21 trading days (monthly) for efficiency
    - 1-day-ahead conditional volatility forecast

The `garch_residual` column = rv_20 - garch_vol_1d, representing
the component that GARCH cannot explain. The LSTM learns to
predict this residual — architecturally cleaner than predicting
raw volatility directly.
"""

import warnings
import numpy as np
import pandas as pd
from arch import arch_model


def build_garch_features(
    df: pd.DataFrame,
    warmup: int = 252,
    refit_every: int = 21,
) -> pd.DataFrame:
    """
    Add GARCH(1,1) forecast features using an expanding window.

    Columns produced:
        - garch_vol_1d: 1-day-ahead conditional volatility forecast
        - garch_residual: rv_20 - garch_vol_1d (unexplained component)

    Parameters
    ----------
    df : pd.DataFrame
        Must contain 'return' and 'rv_20' columns.
    warmup : int
        Minimum number of observations before first GARCH fit.
    refit_every : int
        Re-fit the model every N trading days.

    Returns
    -------
    pd.DataFrame
        Input DataFrame with 2 new columns appended.
        Rows before `warmup` will have NaN for GARCH columns.
    """
    df = df.copy()
    n = len(df)
    returns = df["return"].values

    garch_vol = np.full(n, np.nan)
    fitted_model = None
    last_fit_idx = -refit_every  # force fit on first eligible step

    # Scale returns to percentage for GARCH numerical stability
    returns_pct = returns * 100

    print(f"Computing GARCH(1,1) forecasts for {n} observations...")
    print(f"  Warm-up: {warmup} days | Re-fit every: {refit_every} days")

    for t in range(warmup, n):
        # Re-fit if needed
        if (t - last_fit_idx) >= refit_every or fitted_model is None:
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    model = arch_model(
                        returns_pct[:t],
                        vol="Garch",
                        p=1,
                        q=1,
                        mean="Zero",
                        rescale=False,
                    )
                    fitted_model = model.fit(disp="off", show_warning=False)
                    last_fit_idx = t
            except Exception:
                # If fit fails, keep previous model
                pass

        # Forecast 1-day-ahead
        if fitted_model is not None:
            try:
                forecast = fitted_model.forecast(horizon=1)
                # Convert variance back from pct^2 to decimal
                garch_vol[t] = np.sqrt(forecast.variance.values[-1, 0]) / 100
            except Exception:
                garch_vol[t] = np.nan

        # Progress logging
        if t % 500 == 0:
            pct = (t - warmup) / (n - warmup) * 100
            print(f"  Progress: {pct:.0f}% ({t}/{n})")

    df["garch_vol_1d"] = garch_vol
    df["garch_residual"] = df["rv_20"] - df["garch_vol_1d"]

    valid = np.sum(~np.isnan(garch_vol))
    print(f"  Done. {valid} valid GARCH forecasts ({n - valid} NaN from warm-up)")

    return df


if __name__ == "__main__":
    stage2 = pd.read_csv("data/processed/master_dataset_stage2.csv")
    stage2["Date"] = pd.to_datetime(stage2["Date"])

    result = build_garch_features(stage2)

    print("\nGARCH feature sample (around COVID crash):")
    mask = (result["Date"] >= "2020-03-01") & (result["Date"] <= "2020-04-15")
    print(result.loc[mask, ["Date", "rv_20", "garch_vol_1d", "garch_residual"]])

    print(f"\nCorrelation (rv_20 vs garch_vol_1d): "
          f"{result['rv_20'].corr(result['garch_vol_1d']):.4f}")
    print(f"Mean absolute residual: {result['garch_residual'].abs().mean():.6f}")
    print(f"Shape: {result.shape}")
