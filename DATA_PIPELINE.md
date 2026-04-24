# Nifty Volatility Data Pipeline: From Raw Data to Alpha Ready

This document explains the "How and Why" of the Heston-LSTM data infrastructure. It tracks the transformation of raw market noise into a research-grade feature matrix.

---

## 1. The Raw Ingredients: Where & How?

We collect data from four authoritative channels to capture the "Total Market State":

| Data Type | Source | Method | Rationale |
| :--- | :--- | :--- | :--- |
| **Nifty 50 OHLCV** | Yahoo Finance (`^NSEI`) | `yfinance` API | We use **Adjusted Close** to account for dividends/splits, ensuring our returns reflect the "Total Return Index" (TRI). |
| **India VIX** | Yahoo Finance (`^INDIAVIX`) | `yfinance` API | The "Fear Gauge" of the Indian market. It represents the market's expectation of 30-day volatility. |
| **CBOE VIX** | Yahoo Finance (`^VIX`) | `yfinance` API | Global volatility contagion. Because US markets drive global sentiment, we fetch CBOE VIX as a lead indicator. |
| **FII/DII Flows** | NSDL / NSE | Scraped/CSV | Real cash flows of Foreign (FII) and Domestic (DII) institutions. This is the "Fuel" that drives or dampens volatility. |
| **Macro Events** | RBI / Fed / ECI | Hardcoded Calendars | Major policy dates for the RBI, US Federal Reserve, and Indian Elections. |

---

## 2. Feature Engineering: The "Why" Behind the Math

We don't just use raw prices. We build features that capture specific market behaviors:

### A. Advanced Volatility Estimators (The technical edge)
*   **Yang-Zhang Estimator**: Most standard standard deviations only look at Close-to-Close. Yang-Zhang is superior because it looks at **Overnight Gaps** (Close to Open) and **Intraday Ranges** (High to Low). In the Indian market, where gaps are frequent, this is essential.
*   **Garman-Klass & Parkinson**: These help the model see if volatility is coming from wide intraday swings or just a single jump.

### B. The Exogenous Layer (The "Alpha" signals)
*   **Institutional Flows**: We apply a **Signed Log Transform**. Why? Because institutional flows are extremely skewed (huge buys or huge sells). Log-transforming them makes the data "behaved" for the LSTM.
*   **Macro Kernels**: We use **Exponential Decay Kernels**. Instead of a simple "Is it an RBI day?", we use a value that grows as the date approaches and decays after. This models the **Anxiety Buildup** before a meeting and the **Uncertainty Resolution** after.

### C. Cyclical Features
*   **Time Encodings**: We convert months and days into Sin/Cos waves. This helps the LSTM understand that December is "close" to January, and Friday is "close" to Monday (cyclicality).

---

## 3. The "Point-in-Time" (PiT) Safeguard

This is the most critical part of the pipeline. To ensure the model is "Research Defensible," we implemented a **Strict Knowledge Cutoff**:

1.  **The Issue**: FII data for Tuesday is only released *after* Tuesday's market closes. 
2.  **The Fix**: In our Tuesday row, we only use **Monday's FII data**. 
3.  **The Result**: When the model predicts Wednesday's volatility at the Tuesday close, it only uses information that was actually available on a trader's screen at that moment. **No Lookahead Bias.**

---

## 4. The Prediction Target: What are we actually forecasting?

We predict: **$\ln(Yang\_Zhang_{T+1})$**

*   **Why Yang-Zhang?** It is the most accurate observable proxy for the "True" volatility of the next session.
*   **Why Log?** Raw volatility cannot be negative and has "fat tails." Taking the natural log ($\ln$) makes the distribution more Bell-Shaped (Gaussian), which helps the LSTM learn much faster and more accurately.

---

## 5. Dataset Architecture & Preprocessing

### Stationarity First
Raw prices (e.g., Nifty at 22,000) are useless because they always change. We convert everything to **Stationary Forms**:
*   Prices -> **Log Returns** (Percentage changes).
*   Volatility -> **Log-Volatility**.
*   Flows -> **Z-Scores**.

### Scaling: The Expanding Z-Score
We use an **Expanding Window**. To scale a row in 2015, we only use the average and standard deviation of data *from 2011 to 2015*. We never "peek" into 2016 to scale 2015 data.

### Regime-Aware Splitting
We split the data not just by percentage, but by **Market History**:
*   **Train (2011-2019)**: The "Normal" years.
*   **Validation (2020-2021)**: The "Crisis" years (COVID). If the model survives this, it's robust.
*   **Test (2022-2024)**: The "Modern" regime (Post-pandemic).

---

## 6. How to Run & Verify

1.  **Generate Data**: `python src/data/build_master_v2.py`
    *   This runs the collectors, applies the lags, calculates the estimators, and saves the `.parquet` files.
2.  **Audit Data**: `python src/data/validate_dataset.py`
    *   This runs a "Stress Test" on the data to prove there is no leakage, no nulls, and that all features are stationary.

**The result: A dataset that is ready for the Heston-LSTM model to extract real predictive alpha.**
