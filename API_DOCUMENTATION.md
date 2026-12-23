# Internal API Documentation: GenAI Analyst Tools & Safety Guardrails

This document outlines the internal tool functions, least-privilege parameter schemas, and safety guardrails provided to the Generative AI Analyst (defaulting to `gemini-3.5-flash-lite` with optional `gemini-3.5-flash`) within the Sales Forecasting Streamlit application. These functions serve as a hardened internal API, allowing the agent to query the feature store dataset, run counterfactual LightGBM simulations, retrieve explainability metrics, and access domain knowledge facts safely.

All tools are defined in `app/genai/tools.py`, validated by `app/genai/guardrails.py`, and orchestrated in `app/genai/agent.py`.

---

## Tool Overview

| Tool Name | Category | Primary Function | Chart Included |
| :--- | :--- | :--- | :--- |
| `get_model_comparison` | Benchmark | Head-to-head metrics across ARIMA, SARIMA, Prophet, and LightGBM | Yes (MAE/RMSE Bar) |
| `get_shap_drivers` | Explainability | Point-in-time SHAP feature contributions for a specific store/family/date | Yes (Driver Impact Bar) |
| `get_anomalies` | Anomaly Detection | Historical sales anomaly dates for a specific store and family slice | No |
| `get_forecast_metrics` | Evaluation | MAE, RMSE, and error percentage for LightGBM on a specific slice | No |
| `search_context` | Domain Knowledge | TF-IDF search over 16 curated Ecuadorian retail macro facts | No |
| `query_sales_summary` | Analytics | Multi-dimensional sales aggregator grouped by family, store, or city | Yes (Horizontal Bar) |
| `get_store_directory` | Metadata | Store directory lookup filtered by city, state, or store cluster | No |
| `get_slice_shap_importance`| Explainability | Top global/slice feature importances aggregated across rows | Yes (Importance Bar) |
| `simulate_what_if` | Simulation | Live LightGBM counterfactual simulation varying promotion or oil price | Yes (Comparison Bar) |
| `scan_top_anomalies` | Anomaly Detection | Network-wide scan for the top-N largest anomalies | Yes (Top Anomalies Bar) |

> **Note on Product Family Resolution:** Any tool accepting `family` supports either an integer family code (`0`–`32`) or a case-insensitive string name (e.g., `"GROCERY I"`, `"beverages"`, `"produce"`). The system automatically resolves string names to valid encoded codes.

> **Note on Chart Payloads:** Tools marked with **Chart Included** return a structured `_chart` payload (specifying chart type, axes, and series). The Streamlit UI intercepts this payload to render rich interactive Plotly figures in chat, while stripping `_chart` before passing the JSON back to the LLM to minimize token usage.

---

## 1. `get_model_comparison`

Returns the official model comparison table, providing head-to-head performance metrics across all evaluated forecasting architectures.

* **Parameters:** None
* **Returns:** A dictionary containing:
  * `comparison_table`: List of dictionaries, one per row of `reports/model_comparison_table.csv`.
  * `champion_model`, `champion_mae`: Row with the lowest MAE.
  * `seasonal_naive_mae`, `champion_change_vs_seasonal_naive`: One-step seasonal-naive baseline and the change against it.
  * `comparison_note`: Reminder that one-step and multi-step rows are not comparable.
  * `prophet_details`: Prophet configuration and metrics.

**Example Response (shortened):**
```json
{
  "champion_model": "LightGBM [National] - one-step",
  "champion_mae": 48207.94,
  "seasonal_naive_mae": 108365.06,
  "champion_change_vs_seasonal_naive": "-55.5%",
  "comparison_note": "The LightGBM one-step row sees true sales up to the previous day, so it is not comparable with the classical multi-step rows. The LightGBM recursive row is the like-for-like one.",
  "comparison_table": [
    {
      "Model": "SARIMA (2,1,2)(1,1,1)[7]",
      "MAE": 94592.0051,
      "RMSE": 137635.2343,
      "MAPE": 15.0761,
      "SMAPE": 11.881,
      "WMAPE": 11.1895,
      "MASE": 1.1445,
      "N_test_days": 338
    }
  ]
}
```

---

## 2. `get_shap_drivers`

Retrieves the actual sales value and top SHAP (SHapley Additive exPlanations) feature contributions driving the LightGBM prediction for a specific store, product family, and date.

* **Parameters:**
  * `store` (int): Store number (1–54).
  * `family` (string or int): Product family name or encoded code.
  * `date` (str): Date in `YYYY-MM-DD` format (e.g., `"2017-08-01"`).
* **Returns:** Actual sales volume, baseline expected value, top positive and negative drivers, and a contribution chart spec.

**Example Response:**
```json
{
  "store": 3,
  "family": "GROCERY I",
  "date": "2017-08-01",
  "actual_sales": 3450.5,
  "top_drivers": [
    {"feature": "Promotion Intensity (onpromotion)", "shap_contribution": 1250.2},
    {"feature": "Rolling 7-Day Mean (sales_roll_mean_7)", "shap_contribution": 800.5},
    {"feature": "Day of Week (dayofweek)", "shap_contribution": 450.1}
  ],
  "_chart": {
    "type": "bar",
    "title": "SHAP Feature Impact for Store 3 - GROCERY I (2017-08-01)",
    "x_key": "feature",
    "y_keys": ["shap_contribution"],
    "data": [...]
  }
}
```

---

## 3. `get_anomalies`

Lists all dates flagged as statistical sales anomalies (`is_anomaly == 1` via 3-sigma rolling residual analysis) within the evaluation window for a specific store and family slice.

* **Parameters:**
  * `store` (int): Store number.
  * `family` (string or int): Product family name or encoded code.
* **Returns:** Total anomalies detected and a chronological list of anomaly dates and sales volumes.

**Example Response:**
```json
{
  "store": 3,
  "family": "GROCERY I",
  "total_anomalies_detected": 2,
  "anomaly_dates": [
    {"date": "2017-04-18", "sales": 15400.0},
    {"date": "2017-04-19", "sales": 12800.5}
  ]
}
```

---

## 4. `get_forecast_metrics`

Computes empirical accuracy metrics over the evaluation window for a specific store and product family slice.

* **Parameters:**
  * `store` (int): Store number.
  * `family` (string or int): Product family name or encoded code.
* **Returns:** MAE, RMSE, average daily sales, sample size (days), and percentage error.

**Example Response:**
```json
{
  "store": 3,
  "family": "GROCERY I",
  "mae": 105.4,
  "rmse": 150.2,
  "avg_daily_sales": 2500.5,
  "n_days": 168,
  "error_pct_of_mean": 4.21
}
```

---

## 5. `search_context`

Queries a specialized TF-IDF knowledge base containing 16 verified Ecuadorian retail, economic, and operational domain facts (e.g., April 2016 earthquake relief, quincena payday spikes, crude oil dynamics, national holidays).

* **Parameters:**
  * `query` (str): Search keywords or analyst question (e.g., `"earthquake relief"`, `"payday quincena"`).
* **Returns:** List of top 3 context passages ranked by cosine similarity.

**Example Response:**
```json
{
  "query": "earthquake relief",
  "context_snippets": [
    "On April 16, 2016, a magnitude 7.8 earthquake struck Manabí and Esmeraldas provinces. Supermarkets experienced massive demand spikes for emergency non-perishables (GROCERY I, BEVERAGES, CLEANING, CANNED GOODS) due to relief donations.",
    "Post-earthquake relief operations continued through May 2016. In impacted regions, sales for building and hardware supplies also surged temporarily."
  ]
}
```

---

## 6. `query_sales_summary`

Performs flexible multi-dimensional aggregation across the sales dataset. Supports grouping by product family, store, or city, optional filtering, and customizable sorting.

* **Parameters:**
  * `group_by` (str): Dimension to group by. One of `"family"`, `"store_nbr"`, or `"city"`.
  * `filter_store` (optional int): Restrict aggregation to a specific store.
  * `filter_family` (optional string or int): Restrict aggregation to a specific family.
  * `top_n` (optional int): Number of top ranked groups to return (default: `10`).
  * `sort_desc` (optional bool): Sort descending by volume (default: `true`).
* **Returns:** Aggregated metrics table with a horizontal bar chart specification.

**Example Response:**
```json
{
  "group_by": "family",
  "top_n": 5,
  "results": [
    {"family": "GROCERY I", "total_sales": 4820150.0, "avg_daily_sales": 28691.3, "total_promotions": 34120},
    {"family": "BEVERAGES", "total_sales": 3912000.5, "avg_daily_sales": 23285.7, "total_promotions": 28910}
  ],
  "_chart": {
    "type": "horizontal_bar",
    "title": "Top 5 Sales by family",
    "x_key": "total_sales",
    "y_key": "family",
    "data": [...]
  }
}
```

---

## 7. `get_store_directory`

Queries metadata for Corporación Favorita's 54 supermarket branches, including city, state, store type (A–E), and socio-economic cluster (1–17).

* **Parameters:**
  * `store` (optional int): Fetch details for a single store.
  * `city` (optional str): Filter stores by city name (e.g., `"Quito"`, `"Guayaquil"`).
  * `state` (optional str): Filter stores by province/state (e.g., `"Pichincha"`, `"Guayas"`).
  * `cluster` (optional int): Filter stores by assigned cluster ID (1–17).
* **Returns:** Matching store records and total count.

**Example Response:**
```json
{
  "total_stores_found": 3,
  "stores": [
    {"store_nbr": 1, "city": "Quito", "state": "Pichincha", "type": "D", "cluster": 13},
    {"store_nbr": 2, "city": "Quito", "state": "Pichincha", "type": "D", "cluster": 13},
    {"store_nbr": 3, "city": "Quito", "state": "Pichincha", "type": "D", "cluster": 8}
  ]
}
```

---

## 8. `get_slice_shap_importance`

Computes the aggregated global or slice-level SHAP feature importance across multiple observations. Identifies the primary structural drivers governing predictions.

* **Parameters:**
  * `store` (optional int): Scope to a specific store.
  * `family` (optional string or int): Scope to a specific product family.
  * `top_k` (optional int): Number of top features to return (default: `10`).
* **Returns:** Ranked list of features, mean absolute SHAP impacts, percentage contribution, and a bar chart specification.

**Example Response:**
```json
{
  "scope": "Store 3, Family GROCERY I",
  "sample_rows_analyzed": 168,
  "top_features": [
    {"feature": "sales_lag_7", "mean_abs_shap": 142.3, "importance_share_pct": 28.4},
    {"feature": "onpromotion", "mean_abs_shap": 89.1, "importance_share_pct": 17.8},
    {"feature": "sales_roll_mean_14", "mean_abs_shap": 65.4, "importance_share_pct": 13.0}
  ],
  "_chart": {
    "type": "bar",
    "title": "Aggregated SHAP Feature Importance (Store 3, Family GROCERY I)",
    "x_key": "feature",
    "y_keys": ["mean_abs_shap"],
    "data": [...]
  }
}
```

---

## 9. `simulate_what_if`

Executes a live counterfactual simulation using the trained LightGBM model pipeline (`lgbm_model.pkl`). Evaluates the predicted sales delta under adjusted business conditions (e.g., promotional scaling or crude oil price shocks).

* **Parameters:**
  * `store` (int): Target store number (1–54).
  * `family` (string or int): Target product family name or code.
  * `date` (optional str): Target date in `YYYY-MM-DD` format (defaults to latest available row in slice).
  * `promo_lag_1` (optional float): Override the previous day's promotional items count.
  * `promo_rolling_mean_7` (optional float): Override the 7-day rolling promotion intensity.
  * `dcoilwtico` (optional float): Override WTI crude oil price in $/barrel.
  * `is_holiday` (optional int): 1 if holiday, 0 if regular business day.
* **Returns:** Baseline forecast, simulated counterfactual forecast, absolute delta, percentage lift, and a comparison bar chart.

**Example Response:**
```json
{
  "store": 3,
  "family": "GROCERY I",
  "date": "2017-08-15",
  "baseline_prediction": 3412.5,
  "simulated_prediction": 4125.0,
  "delta": 712.5,
  "pct_change": "+20.88%",
  "overrides_applied": {
    "promo_lag_1": 50.0
  },
  "interpretation": "Increasing previous day promotions pushes predicted sales from 3,412.5 to 4,125.0 (+20.88%).",
  "_chart": {
    "type": "comparison_bar",
    "title": "What-If Simulation: Store 3 - GROCERY I",
    "categories": ["Baseline Forecast", "Simulated Forecast"],
    "values": [3412.5, 4125.0]
  }
}
```

---

## 10. `scan_top_anomalies`

Scans the full dataset across all 54 stores and 33 product families to locate the highest-magnitude sales spikes or disruptions.

* **Parameters:**
  * `top_n` (optional int): Number of top anomalies to return (default: `10`, max: `50`).
  * `city` (optional str): Limit scan to stores in a specific city.
* **Returns:** Ranked list of anomalous events including date, store, city, family name, actual sales, baseline rolling sales, and spike magnitude.

**Example Response:**
```json
{
  "total_scanned_anomalies": 10,
  "anomalies": [
    {
      "date": "2016-04-18",
      "store_nbr": 48,
      "city": "Quito",
      "family": "GROCERY I",
      "sales": 38450.0,
      "baseline_rolling_sales": 7200.0,
      "spike_ratio": 5.34
    }
  ],
  "_chart": {
    "type": "bar",
    "title": "Top Network Sales Anomalies",
    "x_key": "label",
    "y_keys": ["sales"],
    "data": [...]
  }
}
```

---

## Agent Integration & Defense-in-Depth Architecture

```
User Query in Chat
        │
        ▼
Input Guardrail (`app/genai/guardrails.py`: Unicode normalization, length cap, injection/secret screening)
        │
        ▼
Streamlit Agent Controller (`app/genai/agent.py`)
        │
        ├─► Context-Aware Dynamic Prompt Builder (dataset stats, store counts, active filters)
        │
        ├─► Model Invocation (`gemini-3.5-flash-lite` / `gemini-3.5-flash`) with 10 Tool Declarations
        │
        ▼
Least-Privilege Tool Gate (`validate_tool_call` via Pydantic v2 + Duplicate Cycle Breaker)
        │
        ▼
Tool Execution Engine (`app/genai/tools.py`)
        │
        ├─► In-Memory Feature Store (`df`)
        ├─► Scikit-Learn TF-IDF Knowledge Base
        ├─► LightGBM Model Simulator (`lgbm_model.pkl`)
        └─► TreeExplainer SHAP Cache (`sample_size <= 500`)
        │
        ▼
Output Auditor (`audit_numerical_grounding` + Secret/Path Redaction)
        ├─► Strips `_chart` payload before returning `FunctionResponse` to Gemini
        ├─► Redacts accidental keys/paths/system prompt headers
        └─► Computes grounding score & dispatches `_chart` to Streamlit Plotly Renderer
```
