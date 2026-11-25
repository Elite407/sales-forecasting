# 🛒 Corporación Favorita — Retail Sales Forecasting & GenAI Analyst

[![Python](https://img.shields.io/badge/Python-3.11+-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.28+-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)](https://streamlit.io/)
[![LightGBM](https://img.shields.io/badge/LightGBM-4.6.0-02569B?style=for-the-badge&logo=lightgbm&logoColor=white)](https://lightgbm.readthedocs.io/)
[![Statsmodels](https://img.shields.io/badge/Statsmodels-ARIMA%20%7C%20SARIMA-4A154B?style=for-the-badge)](https://www.statsmodels.org/)
[![Meta Prophet](https://img.shields.io/badge/Meta%20Prophet-v1.1+-0081FB?style=for-the-badge&logo=meta&logoColor=white)](https://facebook.github.io/prophet/)
[![SHAP](https://img.shields.io/badge/SHAP-Explainable%20AI-blueviolet?style=for-the-badge)](https://shap.readthedocs.io/)
[![Google Gemini](https://img.shields.io/badge/Google%20Gemini-2.5%20Flash-4285F4?style=for-the-badge&logo=google&logoColor=white)](https://ai.google.dev/)
[![Kaggle Dataset](https://img.shields.io/badge/Kaggle-Corporaci%C3%B3n%20Favorita-20BEFF?style=for-the-badge&logo=kaggle&logoColor=white)](https://www.kaggle.com/competitions/store-sales-time-series-forecasting)
[![License](https://img.shields.io/badge/License-MIT-green?style=for-the-badge)](LICENSE)

An end-to-end time-series forecasting and model explainability pipeline trained on **3.4 million daily transaction records** from Corporación Favorita (Ecuador's largest supermarket chain). The system benchmarks classical statistical models (ARIMA, SARIMA, Prophet) against a granular gradient-boosted decision tree (LightGBM), explains predictions via TreeExplainer SHAP, and exposes an interactive **Gemini 2.5 Flash** analyst equipped with 10 database-querying and what-if simulation tools.

---

## 📌 Engineering Highlights & Key Results

```
┌─────────────────────────┬─────────────────────────┬─────────────────────────┬─────────────────────────┐
│   TRAINING DATASET      │      COVERAGE           │    EVALUATION WINDOW    │   CHAMPION MODEL MAE    │
│  3.4M Daily Rows (2013) │  54 Stores, 33 Families │   42,768 Sample Rows    │      43,947 Units       │
│  1,782 Unique Series    │  17 Cities, 16 Provinces│   Feb 2017 – Aug 2017   │   -49.3% vs SARIMA      │
└─────────────────────────┴─────────────────────────┴─────────────────────────┴─────────────────────────┘
```

1. **Resolving the Granularity Mismatch Fallacy:** Classical time-series models fit aggregated national totals ($1$ series), while business operations require store $\times$ family forecasting ($1,782$ series). Comparing row-level LightGBM error directly against national SARIMA error is a mathematical invalidity. By summing granular LightGBM predictions bottom-up ($\hat{Y}_{t}^{\text{nat}} = \sum_{s} \sum_{f} \hat{y}_{s,f,t}$), LightGBM achieved **43,947 MAE (5.42% MAPE)**, cutting national SARIMA baseline error (**86,618 MAE**) in half.
2. **Leakage-Safe Feature Store:** Built 23 engineered features including strictly 1-day shifted autoregressive lags (`sales_lag_1`, `sales_lag_7`, `sales_lag_14`, `sales_lag_28`), 7-day and 28-day rolling window statistics, cyclical sine/cosine calendar harmonics, and promotional activity signals.
3. **Macro Shock Attribution:** Quantified demand response to external shocks: the April 16, 2016 7.8M Pedernales earthquake (+300% emergency spike in bottled water & non-perishables), crude oil price swings (WTI resampled with linear interpolation), and biweekly public sector paydays (+14.8% sales lift on the 15th and end-of-month quincena).
4. **Tool-Calling GenAI Agent:** Integrated `gemini-2.5-flash` with 10 native Python tools for live multi-dimensional slicing, TF-IDF domain knowledge retrieval, store directory lookups, anomaly scans, and live counterfactual LightGBM simulations (`simulate_what_if`). Chart payloads (`_chart`) render interactive Plotly charts in Streamlit while being stripped from LLM token context.

---

## 🖥️ Streamlit Application Interface

The dashboard (`app/app.py`) provides an interactive interface over the 42,768-row evaluation sample:

### Tab 1: Overview & Macroeconomic Context
Key system metrics, mathematical derivation of bottom-up aggregation, and a timeline of external economic shocks affecting Ecuadorian retail.

![Tab 0 — Overview](assets/dashboard_overview.png)

---

### Tab 2: Granular Forecast Explorer
Interactive slice inspector for any of the 1,782 store $\times$ product family pairs. Includes date-range filtering, slice-level MAE/RMSE calculation, and Plotly curve comparisons.

![Tab 1 — Forecast Explorer](assets/dashboard_forecast_explorer.png)

---

### Tab 3: Category Dynamics
Multi-family aggregation showing volume distributions, market basket share shifts, and substitution patterns over time across merchandise families.

![Tab 2 — Category Trends](assets/dashboard_category_trends.png)

---

### Tab 4: Classical Statistical Baselines
Diagnostic panels for **ARIMA(4,1,0)**, **SARIMA(2,1,2)(1,1,1)₇**, and **Meta Prophet (281 holiday windows)** with Ljung-Box test results, AIC/BIC metrics, and residual distribution plots.

![Tab 3 — Classical Models](assets/dashboard_classical_models.png)

---

### Tab 5: Explainable AI (SHAP)
Global TreeExplainer feature importance rankings and local waterfall plots diagnosing individual demand spikes and promotional drivers.

![Tab 4 — SHAP Explainer](assets/dashboard_shap_explainer.png)

---

### Tab 6: Master Model Benchmark
Apples-to-apples performance comparison table under bottom-up national aggregation, plotting error distributions and residual spreads.

![Tab 5 — Model Comparison](assets/dashboard_model_comparison.png)

---

### Tab 7: GenAI Analyst (Gemini 2.5 Flash)
Conversational assistant connected to the feature store via 10 function-calling tools. Supports executive and technical response modes, returning structured markdown tables and inline Plotly charts.

![Tab 6 — GenAI Analyst](assets/dashboard_genai_analyst.png)

---

## 🏗️ System Architecture

```mermaid
flowchart TD
    subgraph Ingestion["1. Data Ingestion & Preprocessing"]
        RAW["Raw Transactions (3.4M Rows)<br/>Oil, Holidays, Stores, Families"] --> CLEAN["Imputation & Calendar Merge<br/>(Linear Oil Resampling, Holiday Hierarchy)"]
        CLEAN --> FEAT["Feature Store Engine (23 Features)<br/>(Lags [1,7,14,28], Rolling Stats, Sin/Cos)"]
    end

    subgraph Modeling["2. Model Training Pipelines"]
        FEAT -->|"Aggregate Sum"| NAT["National Daily Series (1 Series)"]
        FEAT -->|"Granular Slices"| GRAN["Store × Family Slices (1,782 Series)"]
        
        NAT --> ARIMA["ARIMA(4,1,0)"]
        NAT --> SARIMA["SARIMA(2,1,2)(1,1,1)7"]
        NAT --> PROPHET["Meta Prophet (281 Holidays)"]
        GRAN --> LGBM["LightGBM Regressor (Histogram Boosting)"]
    end

    subgraph Alignment["3. Granularity Alignment Engine"]
        LGBM -->|"Bottom-Up Sum: ∑(Stores × Families)"| LGBM_NAT["LightGBM National Aggregate"]
        ARIMA --> COMP["Benchmark Evaluation Table"]
        SARIMA --> COMP
        PROPHET --> COMP
        LGBM_NAT --> COMP
    end

    subgraph Interface["4. Serving & GenAI Copilot"]
        LGBM --> SHAP["TreeExplainer SHAP Engine"]
        COMP --> UI["Streamlit Dashboard (7 Tabs)"]
        SHAP --> UI
        FEAT --> TOOLS["10 GenAI Python Tools<br/>(What-If Simulator, Anomaly Scanner, Slicer)"]
        TOOLS --> GEMINI["Gemini 2.5 Flash Function-Calling Agent"]
        GEMINI --> UI
    end
```

---

## 📊 Exploratory & Model Diagnostics Proof of Work

| Diagnostic Plot | Category | Engineering Finding |
|---|---|---|
| ![National Sales Trend](assets/eda_national_sales_trend.png) | Exploratory | Predictable December holiday surge with steady multi-year secular compounding. |
| ![Oil vs Sales Macro](assets/eda_oil_vs_sales_macro.png) | Macroeconomic | Essential staple demand expanded counter-cyclically during the 2014–2016 WTI crude price drop ($105 to <$30). |
| ![Earthquake Impact](assets/eda_earthquake_impact.png) | Demand Shock | April 16, 2016 earthquake caused immediate +300% relief donation spikes in water and canned staples. |
| ![Payday Effect](assets/eda_payday_effect.png) | Calendar Seasonality | Bi-monthly Ecuadorian public sector paydays (15th and month-end quincena) drive an average **+14.8% sales lift**. |
| ![SARIMA Walk-Forward](assets/sarima_forecast_walkforward.png) | Validation | 5-fold expanding window cross-validation confirming convergence on weekly retail patterns. |
| ![SHAP Beeswarm Summary](assets/shap_beeswarm_summary.png) | Explainability | SHAP TreeExplainer confirms 7-day lag (`sales_lag_7`), promotions (`onpromotion`), and 14-day rolling mean carry highest predictive gain. |
| ![SHAP Anomaly Breakdown](assets/shap_anomaly_breakdown.png) | Local Attribution | Waterfall attribution isolating promotion intensity as the primary contributor to positive sales outliers. |

---

## 🏆 Model Benchmark & Evaluation

All models were evaluated on the final 16-day holdout window across all 54 stores and 33 product families:

| Model Architecture | Evaluation Level | MAE (Units) | RMSE (Units) | MAPE (%) | Notes |
|---|---|---|---|---|---|
| **LightGBM (Champion)** | **Bottom-Up National Sum** | **43,947.25** | **52,489.81** | **5.42%** | Trained across 1,782 series simultaneously; summed bottom-up. |
| **SARIMA(2,1,2)(1,1,1)₇** | National Daily Aggregate | 86,617.79 | 136,302.65 | 33.36% | Models 7-day weekly retail periodicity with seasonal moving average terms. |
| **Prophet (Basic)** | National Daily Aggregate | 88,684.28 | 131,053.92 | 36.42% | Piecewise linear trend changepoint detection. |
| **Prophet + Holidays** | National Daily Aggregate | 92,550.50 | 132,817.01 | 32.77% | Multiplicative seasonality with 281 explicit holiday event windows. |
| **ARIMA(4,1,0)** | National Daily Aggregate | 151,425.15 | 186,176.22 | 38.59% | First-differenced autoregressive baseline without seasonal terms. |

---

## 📓 Modular Jupyter Notebooks

Data exploration, feature engineering, and model training are partitioned into 8 standalone notebooks in `notebooks/`:

- `01_data_cleaning.ipynb`: Missing value imputation, oil resampling, holiday hierarchy resolution.
- `02_exploratory_data_analysis.ipynb`: Seasonal decomposition, macro shock correlations, calendar effects.
- `03_feature_engineering.ipynb`: ADF stationarity testing, lag derivation, cyclical encodings.
- `04_arima_forecasting.ipynb`: ARIMA(4,1,0) baseline, residual diagnostics (Ljung-Box, Jarque-Bera).
- `05_sarima_forecasting.ipynb`: SARIMA grid search and 5-fold walk-forward cross-validation.
- `06_prophet_forecasting.ipynb`: Prophet holiday window modeling ([-2, +1] window parameters).
- `07_lightgbm_forecasting.ipynb`: LightGBM training, gain metrics, SHAP TreeExplainer beeswarm.
- `08_model_comparison_and_evaluation.ipynb`: Granularity alignment, master evaluation matrix, SHA-256 manifests.

---

## 🚀 Setup & Execution

### 1. Clone & Environment Setup
```bash
git clone https://github.com/Elite407/sales-forecasting.git
cd sales-forecasting
python -m venv venv

# Windows
.\venv\Scripts\Activate.ps1
# Linux/macOS
source venv/bin/activate

pip install -r requirements.txt
```

### 2. Configure Secrets (Optional for GenAI Tab)
Copy `.streamlit/secrets.toml.example` to `.streamlit/secrets.toml` and provide your Gemini API key:
```toml
GEMINI_API_KEY = "your-api-key-here"
```
*(If omitted, all classical, machine learning, and explainability tabs remain fully functional in offline mode, and API keys can be entered directly into the app sidebar).*

### 3. Launch Dashboard
```bash
streamlit run app/app.py
```
App opens at `http://localhost:8501`.

---

## 📚 Technical Decision & Architecture References
- [TECHNICAL_DECISIONS.md](TECHNICAL_DECISIONS.md): Architectural trade-offs (LightGBM vs XGBoost, TF-IDF vs Vector DBs, Streamlit architecture).
- [API_DOCUMENTATION.md](API_DOCUMENTATION.md): Tool declaration schemas, parameter types, and JSON responses for all 10 GenAI tools.
- [FORECASTING_DILEMMAS_AND_ROADMAP.md](notes/FORECASTING_DILEMMAS_AND_ROADMAP.md): Technical deep-dive on recursive multi-step error compounding, direct horizon modeling, and time-series foundation models.
