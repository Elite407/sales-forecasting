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
| `get_forecast_metrics` | Evaluation | One-day-ahead MAE and RMSE for LightGBM on a specific slice | Yes (Actual vs Forecast Line) |
| `search_context` | Domain Knowledge | TF-IDF search over 16 curated Ecuadorian retail macro facts | No |
| `query_sales_summary` | Analytics | Sales totals grouped by family, store, city, weekday, or date | Yes (Bar) |
| `get_store_directory` | Metadata | Store directory lookup filtered by city, state, type, cluster, or store number | No |
| `get_slice_shap_importance`| Explainability | Top global/slice feature importances aggregated across rows | Yes (Importance Bar) |
| `simulate_what_if` | Simulation | Live LightGBM what-if forecast with changed promotions, oil price, or holiday flag | Yes (Comparison Bar) |
| `scan_top_anomalies` | Anomaly Detection | Network-wide scan for the top-N largest anomalies | Yes (Top Anomalies Bar) |

> **Note on Product Family Resolution:** Any tool accepting `family` supports either an integer family code (`0`–`32`) or a case-insensitive string name (e.g., `"GROCERY I"`, `"beverages"`, `"produce"`). The system automatically resolves string names to valid encoded codes.

> **Note on Chart Payloads:** Tools marked with **Chart Included** return a structured `_chart` payload (specifying chart type, axes, and series). The Streamlit UI intercepts this payload to render rich interactive Plotly figures in chat, while stripping `_chart` before passing the JSON back to the LLM to minimize token usage.

---

## 1. `get_model_comparison`

Returns the official model comparison table, providing head-to-head performance metrics across all evaluated forecasting architectures.

* **Parameters:** None
* **Returns:** A dictionary containing:
  * `comparison_table`: List of dictionaries, one per row of `reports/model_comparison_table.csv`.
  * `best_one_step`: Best model when true sales up to the previous day are known, with its seasonal-naive baseline.
  * `best_multi_step`: Best model when the whole window is forecast blind, with its own baseline.
  * `comparison_note`: Reminder not to rank one-step rows against multi-step rows, and that SARIMA and Prophet are tied.
  * `prophet_details`: Prophet configuration and metrics.

**Example:** `get_model_comparison()`

```json
{
  "comparison_table": [
    {
      "Model": "LightGBM [National] - one-step",
      "MAE": 48207.9427,
      "RMSE": 82653.0696,
      "MAPE": 6.2391,
      "SMAPE": 6.3219,
      "WMAPE": 5.7026,
      "MASE": 0.5833,
      "N_test_days": 338,
      "Notes": "Bottom-up sum of 1,782 store x family forecasts. Sees true sales up to t-1: NOT comparable with the classical rows."
    },
    {
      "Model": "SARIMA (2,1,2)(1,1,1)[7]",
      "MAE": 94592.0051,
      "RMSE": 137635.2343,
      "MAPE": 15.0761,
      "SMAPE": 11.881,
      "WMAPE": 11.1895,
      "MASE": 1.1445,
      "N_test_days": 338,
      "Notes": "National daily series. Single 338-step forecast, no feedback."
    },
    "..."
  ],
  "best_one_step": {
    "model": "LightGBM [National] - one-step",
    "mae": 48207.94,
    "seasonal_naive_mae": 108365.06,
    "change_vs_seasonal_naive": "-55.5%"
  },
  "best_multi_step": {
    "model": "SARIMA (2,1,2)(1,1,1)[7]",
    "mae": 94592.01,
    "seasonal_naive_mae": 107961.22,
    "change_vs_seasonal_naive": "-12.4%"
  },
  "comparison_note": "One-step rows see true sales up to the previous day; multi-step rows forecast the whole window blind. Never rank a one-step row against a ...",
  "prophet_details": {
    "growth": "linear",
    "seasonalities": [ "yearly", "weekly" ],
    "n_holidays": 183,
    "n_changepoints": 25,
    "mae": 97145.0562880118,
    "rmse": 144746.08594079496,
    "mape": 32.70114931111945
  }
}
```

---

## 2. `get_shap_drivers`

Retrieves the actual sales value and top SHAP (SHapley Additive exPlanations) feature contributions driving the LightGBM prediction for a specific store, product family, and date.

* **Parameters:**
  * `store` (int): Store number (1–54).
  * `family` (string or int): Product family name or encoded code.
  * `date` (str): Date in `YYYY-MM-DD` format (e.g., `"2017-08-01"`).
* **Returns:** Actual and predicted sales, the six largest drivers, and a chart spec. SHAP values are on the log scale; `sales_multiplier` is the factor each feature multiplies the forecast by. If the date is outside the data window, the nearest date is used and `note` says so.

**Example:** `get_shap_drivers(store=3, family='GROCERY I', date='2017-08-01')`

```json
{
  "store": 3,
  "family": "GROCERY I",
  "date": "2017-08-01",
  "actual_sales": 8229.0,
  "predicted_sales": 8131.5,
  "scale_note": "SHAP values are on the log scale, not in sales units. exp(SHAP) is the factor a feature multiplies the forecast by. Never report a SHAP ...",
  "top_drivers": [
    {
      "feature": "7-day rolling average sales",
      "shap_log_impact": 4.02,
      "sales_multiplier": 55.55,
      "direction": "Pushed sales UP"
    },
    {
      "feature": "sales 1 day earlier",
      "shap_log_impact": 0.6,
      "sales_multiplier": 1.82,
      "direction": "Pushed sales UP"
    },
    "..."
  ],
  "_chart": {
    "type": "horizontal_bar",
    "title": "SHAP Drivers: Store 3 - GROCERY I (2017-08-01), log scale",
    "labels": [ "7-day rolling average sales", "sales 1 day earlier", "..." ],
    "values": [ 4.02, 0.6, "..." ]
  }
}
```

---

## 3. `get_anomalies`

Lists dates flagged by the Isolation Forest (`is_anomaly == 1`) in the 30-day app window. The detector favours large families with many promotions, so a flag does not prove unusual demand: in the example below, 29 of 30 days are flagged.

* **Parameters:**
  * `store` (int): Store number.
  * `family` (string or int): Product family name or encoded code.
* **Returns:** The number of flagged days and a sample of them.

**Example:** `get_anomalies(store=3, family='GROCERY I')`

```json
{
  "anomaly_count": 29,
  "sample_anomalies": [
    {
      "date": "2017-07-17",
      "store": 3,
      "family": "GROCERY I",
      "sales": 8492.0
    },
    {
      "date": "2017-07-18",
      "store": 3,
      "family": "GROCERY I",
      "sales": 6796.0
    },
    "..."
  ]
}
```

---

## 4. `get_forecast_metrics`

Computes empirical accuracy metrics over the evaluation window for a specific store and product family slice.

* **Parameters:**
  * `store` (int): Store number.
  * `family` (string or int): Product family name or encoded code.
* **Returns:** One-day-ahead MAE and RMSE, average daily sales, the date range, and a chart of actual against forecast sales.

**Example:** `get_forecast_metrics(store=3, family='GROCERY I')`

```json
{
  "store": 3,
  "family": "GROCERY I",
  "mae": 707.43,
  "rmse": 914.86,
  "avg_daily_sales": 7867.2,
  "n_days": 30,
  "start_date": "2017-07-17",
  "end_date": "2017-08-15",
  "_chart": {
    "type": "line",
    "title": "Actual vs LightGBM Forecast: Store 3 - GROCERY I",
    "dates": [ "2017-07-17", "2017-07-18", "..." ],
    "actual": [ 8492.0, 6796.0, "..." ],
    "predicted": [ 7912.7, 7428.1, "..." ]
  }
}
```

---

## 5. `search_context`

Queries a specialized TF-IDF knowledge base containing 16 verified Ecuadorian retail, economic, and operational domain facts (e.g., April 2016 earthquake relief, quincena payday spikes, crude oil dynamics, national holidays).

* **Parameters:**
  * `query` (str): Search keywords or analyst question (e.g., `"earthquake relief"`, `"payday quincena"`).
* **Returns:** Up to 3 passages ranked by cosine similarity. Matching is on exact words, so "payday" does not find text that says "paydays".

**Example:** `search_context(query='earthquake relief')`

```json
{
  "context_snippets": [ "On April 16, 2016, a 7.8-magnitude earthquake struck Ecuador near Pedernales. Relief efforts in the following weeks led people to donate ..." ]
}
```

---

## 6. `query_sales_summary`

Performs flexible multi-dimensional aggregation across the sales dataset. Results are sorted by total sales, highest first.

* **Parameters:**
  * `group_by` (str): One of `"family"`, `"store_nbr"`, `"city"`, `"day_of_week"`, or `"date"` (default: `"family"`).
  * `store`, `family`, `city`, `state` (optional): Filters.
  * `start_date`, `end_date` (optional str): Date range in `YYYY-MM-DD` format.
  * `top_n` (optional int): Number of groups to return (default: `5`, max: `20`).
  * `only_holidays`, `only_weekends` (optional bool): Restrict to those days (default: `false`).
* **Returns:** Total and average daily sales per group, with a bar chart specification.

**Example:** `query_sales_summary(group_by='family', top_n=2)`

```json
{
  "group_by": "family",
  "total_matched_sales": 24985326.8,
  "matched_rows": 53460,
  "aggregates": [
    {
      "name": "GROCERY I",
      "total_sales": 7359186.3,
      "avg_daily": 4542.7
    },
    {
      "name": "BEVERAGES",
      "total_sales": 5715238.0,
      "avg_daily": 3527.9
    }
  ],
  "_chart": {
    "type": "bar",
    "title": "Top 2 Product Families by Sales",
    "labels": [ "GROCERY I", "BEVERAGES" ],
    "values": [ 7359186.3, 5715238.0 ]
  }
}
```

---

## 7. `get_store_directory`

Queries metadata for Corporación Favorita's 54 supermarket branches, including city, state, store type (A–E), and socio-economic cluster (1–17).

* **Parameters:**
  * `store_nbr` (optional int): Fetch details for a single store.
  * `city` (optional str): Filter stores by city name (e.g., `"Quito"`, `"Guayaquil"`).
  * `state` (optional str): Filter stores by province/state (e.g., `"Pichincha"`, `"Guayas"`).
  * `store_type` (optional str): Filter stores by type (`"A"`–`"E"`).
  * `cluster` (optional int): Filter stores by assigned cluster ID (1–17).
* **Returns:** Matching store records and total count.

**Example:** `get_store_directory(city='Quito', store_type='D')`

```json
{
  "total_stores_found": 7,
  "stores": [
    {
      "store_nbr": 1,
      "city": "Quito",
      "state": "Pichincha",
      "store_type": "D",
      "cluster": 13
    },
    {
      "store_nbr": 2,
      "city": "Quito",
      "state": "Pichincha",
      "store_type": "D",
      "cluster": 13
    },
    "..."
  ]
}
```

---

## 8. `get_slice_shap_importance`

Computes SHAP feature importance over many rows, for the whole window or one slice. Values are averages on the log scale, not units sold.

* **Parameters:**
  * `store` (optional int): Scope to a specific store.
  * `family` (optional string or int): Scope to a specific product family.
  * `city` (optional str): Scope to stores in one city.
  * `start_date`, `end_date` (optional str): Date range in `YYYY-MM-DD` format.
  * `sample_size` (optional int): Rows to analyse (default: `200`, range: `10`–`500`).
* **Returns:** The eight strongest features with their mean absolute SHAP value, and a bar chart specification.

**Example:** `get_slice_shap_importance(store=3, family='GROCERY I')`

```json
{
  "sample_size": 30,
  "filter_scope": {
    "store": 3,
    "family": "GROCERY I",
    "city": "All"
  },
  "scale_note": "SHAP values are on the log scale, not in sales units. exp(SHAP) is the factor a feature multiplies the forecast by. Never report a SHAP ...",
  "top_drivers": [
    {
      "feature": "7-day rolling average sales",
      "mean_abs_shap_log": 3.77,
      "directional_bias": "Positive (boosts sales)"
    },
    {
      "feature": "items on promotion that day (known in advance)",
      "mean_abs_shap_log": 0.71,
      "directional_bias": "Positive (boosts sales)"
    },
    "..."
  ],
  "_chart": {
    "type": "horizontal_bar",
    "title": "Mean |SHAP| on the log scale (Sample N=30)",
    "labels": [ "7-day rolling average sales", "items on promotion that day (known in advance)", "..." ],
    "values": [ 3.77, 0.71, "..." ]
  }
}
```

---

## 9. `simulate_what_if`

Runs the trained LightGBM model (`lgbm_model.pkl`) twice, with and without changed inputs, and compares the forecasts. This shows how the model reacts, not what would really happen in the store.

* **Parameters:**
  * `store` (int): Target store number (1–54).
  * `family` (string or int): Target product family name or code.
  * `date` (optional str): Target date in `YYYY-MM-DD` format (defaults to the latest date; a date outside the data window also falls back to the latest one).
  * `promo_lag_1` (optional float): Override the previous day's promotional items count.
  * `promo_rolling_mean_7` (optional float): Override the 7-day rolling promotion intensity.
  * `dcoilwtico` (optional float): Override WTI crude oil price in $/barrel.
  * `is_holiday` (optional int): 1 if holiday, 0 if regular business day.
* **Returns:** Baseline forecast, simulated counterfactual forecast, absolute delta, percentage lift, and a comparison bar chart.

**Example:** `simulate_what_if(store=3, family='GROCERY I', promo_lag_1=50)`

```json
{
  "store": 3,
  "family": "GROCERY I",
  "date": "2017-08-15",
  "baseline_predicted_sales": 6657.6,
  "simulated_predicted_sales": 6628.5,
  "absolute_delta": -29.1,
  "percentage_change": "-0.4%",
  "overrides": {
    "promo_lag_1": 50.0
  },
  "_chart": {
    "type": "comparison_bar",
    "title": "Simulation Impact: Store 3 - GROCERY I",
    "categories": [ "Baseline Prediction", "Simulated Prediction" ],
    "values": [ 6657.6, 6628.5 ]
  }
}
```

---

## 10. `scan_top_anomalies`

Scans the full dataset across all 54 stores and 33 product families for the flagged rows with the highest sales.

* **Parameters:**
  * `top_n` (optional int): Number of top anomalies to return (default: `5`, max: `20`).
  * `city`, `family` (optional): Limit the scan to one city or product family.
  * `start_date`, `end_date` (optional str): Date range in `YYYY-MM-DD` format.
* **Returns:** Date, store, city, family, actual sales, 7-day average, and anomaly score for each flagged row.

**Example:** `scan_top_anomalies(top_n=2)`

```json
{
  "total_anomalies_in_slice": 3276,
  "top_anomalies": [
    {
      "date": "2017-07-30",
      "store_nbr": 44,
      "city": "Quito",
      "family": "BEVERAGES",
      "actual_sales": 18340.0,
      "7day_rolling_baseline": 10291.6,
      "anomaly_score": -0.042
    },
    {
      "date": "2017-07-30",
      "store_nbr": 45,
      "city": "Quito",
      "family": "GROCERY I",
      "actual_sales": 16847.0,
      "7day_rolling_baseline": 11160.9,
      "anomaly_score": -0.09
    }
  ],
  "_chart": {
    "type": "bar",
    "title": "Top 2 Sales Anomalies",
    "labels": [
      "Store 44 (Quito): BEVERAGES [2017-07-30]",
      "Store 45 (Quito): GROCERY I [2017-07-30]"
    ],
    "values": [ 18340.0, 16847.0 ]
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
