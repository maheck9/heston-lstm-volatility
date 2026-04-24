# Heston-LSTM Volatility Prediction Pipeline

Institutional-grade volatility forecasting framework for Nifty 50. Optimized for research-defensible, point-in-time (PiT) safe prediction.

---

## 🏗️ The Data Infrastructure (v3.0)

Before modeling, we built a robust, "leakage-proof" data pipeline that transforms raw market noise into a high-fidelity feature matrix.

### 📖 Deep Dive into the Dataset
For a full explanation of how we built the features, where the data comes from, and how we prevented lookahead bias, see:
👉 **[DATA_PIPELINE.md](DATA_PIPELINE.md)**

### ✅ Modeling Status: READY
The dataset layer is now fully locked for the modeling phase. Every feature is stationarity-verified and PiT-lagged.

| Specification | Choice | Rationale |
| :--- | :--- | :--- |
| **Prediction Target** | $\ln(YZ_{T+1})$ | Standardized log-vol for Gaussian residual distribution. |
| **Knowledge Cutoff** | 1-Day Lag | FII/DII and CBOE VIX lagged to match real-world release times. |
| **Data Source** | Nifty TRI | Adjusted Close used to account for dividends and splits. |
| **Scaling** | Expanding Z-Score | Strictly causal normalization ($min\_periods=252$). |

---

## 📂 Dataset Structure

```text
data/processed/
├── train.parquet          # 2011 - 2019 (Training baseline)
├── val.parquet            # 2020 - 2021 (COVID Stress Test)
├── test.parquet           # 2022 - 2024 (Out-of-sample Testing)
└── audit_log.txt          # Pre-modeling diagnostic report
```

---

## 🛠 Usage

To rebuild the modeling-ready datasets:
```bash
python src/data/build_master_v2.py
```

To run the pre-modeling audit (ADF tests, leakage checks):
```bash
python src/data/validate_dataset.py
```

---

## 📈 Roadmap
- [ ] **Phase 2: Modeling**: PyTorch LSTM implementation for residual volatility prediction.
- [ ] **Phase 3: Backtesting**: Walk-forward validation and Heston-model benchmark.