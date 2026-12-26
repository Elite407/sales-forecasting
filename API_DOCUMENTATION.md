# Internal API Documentation: GenAI Analyst Tools & Safety Guardrails

This document outlines the internal tool functions, least-privilege parameter schemas, and safety guardrails provided to the Generative AI Analyst (defaulting to `gemini-3.5-flash-lite` with optional `gemini-3.5-flash`) within the Sales Forecasting Streamlit application. These functions serve as a hardened internal API, allowing the agent to query the feature store dataset, run counterfactual LightGBM simulations, retrieve explainability metrics, and access domain knowledge facts safely.

All tools are defined in `app/genai/tools.py`, validated by `app/genai/guardrails.py`, and orchestrated in `app/genai/agent.py`.

---

> **Units and dates:** every sales figure is in **units sold**, and tools with sales figures return a `unit` field that says so. The app holds 17 July to 15 August 2017.
> `query_sales_summary`, `scan_top_anomalies` and `get_slice_shap_importance` return `dates_used`, and a `note` when the requested range is not fully loaded.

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
| `scan_top_anomalies` | Anomaly Detection | Network-wide scan for the top-N most unusual flagged days | Yes (Top Anomalies Bar) |

> **Note on Product Family Resolution:** Any tool accepting `family` supports either an integer family code (`0`–`32`) or a case-insensitive string name (e.g., `"GROCERY I"`, `"beverages"`, `"produce"`). A partial name is accepted only when its whole words fit exactly one family ("bread" becomes BREAD/BAKERY), and the result then carries a `note`. Anything else is rejected.

> **Note on Chart Payloads:** Tools marked with **Chart Included** return a structured `_chart` payload (specifying chart type, axes, and series). The Streamlit UI intercepts this payload to render rich interactive Plotly figures in chat, while stripping `_chart` before passing the JSON back to the LLM to minimize token usage.

---

## 1. `get_model_comparison`

Returns the official model comparison table, providing head-to-head performance metrics across all evaluated forecasting architectures.

* **Parameters:** None
* **Returns:** A dictionary containing:
  * `rolling_16_day_table`: The headline table, 21 rolling 16-day forecasts for every model.
  * `best_16_day`: Best model at that horizon, with both simple baselines.
  * `comparison_table`: List of dictionaries, one per row of `reports/model_comparison_table.csv`.
  * `best_one_step`: Best model when true sales up to the previous day are known, with its seasonal-naive baseline.
  * `best_multi_step`: Best model when the whole window is forecast blind, with its own baseline.
  * `comparison_note`: Reminder to lead with the 16-day table and not to rank one-step rows against the others.
  * `prophet_details`: Prophet configuration and metrics.

**Example:** `get_model_comparison()`

```json
{
  "unit": "MAE, RMSE and Bias are in units sold (not dollars; the dataset has no prices or revenue)",
  "rolling_16_day_table": [
    {
      "Model": "LightGBM (bottom-up, recursive)",
      "MAE": 55025.23,
      "WMAPE": 6.5052,
      "Bias": -2643.41,
      "Beats_seasonal_naive": "18 of 21",
      "p_vs_seasonal_naive": 0.0001,
      "Beats_4_week_average": "20 of 21",
      "p_vs_4_week_average": 0.0074,
      "Interval_95_coverage": null,
      "forecasts": 21,
      "days_scored": 336
    },
    {
      "Model": "SARIMA (1,0,1)(0,1,1)[7]",
      "MAE": 80323.18,
      "WMAPE": 9.496,
      "Bias": -40219.68,
      "Beats_seasonal_naive": "18 of 21",
      "p_vs_seasonal_naive": 0.0038,
      "Beats_4_week_average": "9 of 21",
      "p_vs_4_week_average": 0.4224,
      "Interval_95_coverage": 95.5,
      "forecasts": 21,
      "days_scored": 336
    },
    "..."
  ],
  "best_16_day": {
    "model": "LightGBM (bottom-up, recursive)",
    "mae": 55025.23,
    "seasonal_naive_mae": 104126.04,
    "change_vs_seasonal_naive": "-47.2%",
    "four_week_average_mae": 86238.3,
    "change_vs_four_week_average": "-36.2%"
  },
  "comparison_table": [
    {
      "Model": "LightGBM [National] - one-step",
      "MAE": 45838.9283,
      "RMSE": 67321.0065,
      "MAPE": 5.1899,
      "SMAPE": 5.1984,
      "WMAPE": 5.4224,
      "MASE": 0.5546,
      "N_test_days": 338,
      "Notes": "Bottom-up sum of 1,782 store x family forecasts. Sees true sales up to t-1: NOT comparable with the classical rows."
    },
    {
      "Model": "Prophet",
      "MAE": 81464.2176,
      "RMSE": 107017.5269,
      "MAPE": 17.8214,
      "SMAPE": 10.0214,
      "WMAPE": 9.6366,
      "MASE": 0.9856,
      "N_test_days": 338,
      "Notes": "National daily series. Single 338-step forecast, no feedback."
    },
    "..."
  ],
  "best_one_step": {
    "model": "LightGBM [National] - one-step",
    "mae": 45838.93,
    "seasonal_naive_mae": 105002.05,
    "change_vs_seasonal_naive": "-56.3%"
  },
  "best_multi_step": {
    "model": "Prophet",
    "mae": 81464.22,
    "seasonal_naive_mae": 104951.25,
    "change_vs_seasonal_naive": "-22.4%"
  },
  "comparison_note": "Lead with rolling_16_day_table: it is the business horizon and every model knows the same past sales there. LightGBM (bottom-up, recursive) ...",
  "prophet_details": {
    "growth": "linear",
    "seasonalities": [ "yearly", "weekly" ],
    "seasonality_mode": "multiplicative",
    "n_named_holidays": 15,
    "n_holiday_dates": 105,
    "n_changepoints": 25,
    "interval": "95%",
    "mae_338_days": 81464.22,
    "mae_rolling_16_days": 83107.01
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
  "unit": "units sold (not dollars; the dataset has no prices or revenue)",
  "actual_sales": 8229.0,
  "predicted_sales": 8394.3,
  "scale_note": "SHAP values are on the log scale, not in sales units. exp(SHAP) is the factor a feature multiplies the forecast by. Never report a SHAP valu ...",
  "top_drivers": [
    {
      "feature": "7-day rolling average sales",
      "shap_log_impact": 3.35,
      "sales_multiplier": 28.43,
      "direction": "Pushed sales UP"
    },
    {
      "feature": "sales 1 day earlier",
      "shap_log_impact": 1.3,
      "sales_multiplier": 3.66,
      "direction": "Pushed sales UP"
    },
    "..."
  ],
  "_chart": {
    "type": "horizontal_bar",
    "title": "SHAP Drivers: Store 3 - GROCERY I (2017-08-01), log scale",
    "labels": [ "7-day rolling average sales", "sales 1 day earlier", "..." ],
    "values": [ 3.35, 1.3, "..." ]
  }
}
```

---

## 3. `get_anomalies`

Lists dates flagged by the Isolation Forest (`is_anomaly == 1`) in the 30-day app window. A flag means the day was unusual for that store and family compared with its own last 28 days. It does not prove an error or a special event.

* **Parameters:**
  * `store` (int): Store number.
  * `family` (string or int): Product family name or encoded code.
* **Returns:** The number of flagged days and a sample of them.

**Example:** `get_anomalies(store=3, family='GROCERY I')`

```json
{
  "unit": "units sold (not dollars; the dataset has no prices or revenue)",
  "dates_searched": "2017-07-17 to 2017-08-15",
  "anomaly_count": 1,
  "sample_anomalies": [
    {
      "date": "2017-07-24",
      "store": 3,
      "family": "GROCERY I",
      "sales": 7794.0
    }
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
  "unit": "units sold (not dollars; the dataset has no prices or revenue)",
  "mae": 716.05,
  "rmse": 942.17,
  "avg_daily_sales": 7867.2,
  "n_days": 30,
  "start_date": "2017-07-17",
  "end_date": "2017-08-15",
  "_chart": {
    "type": "line",
    "title": "Actual vs LightGBM Forecast: Store 3 - GROCERY I",
    "dates": [ "2017-07-17", "2017-07-18", "..." ],
    "actual": [ 8492.0, 6796.0, "..." ],
    "predicted": [ 8027.1, 7622.0, "..." ]
  }
}
```

---

## 5. `search_context`

Queries a specialized TF-IDF knowledge base of short Ecuadorian retail, economic and project facts (e.g., April 2016 earthquake relief, quincena payday spikes, crude oil dynamics, national holidays).

* **Parameters:**
  * `query` (str): Search keywords or analyst question (e.g., `"earthquake relief"`, `"payday quincena"`).
* **Returns:** Up to 3 passages ranked by cosine similarity. Word endings are trimmed, so "payday" and "paydays" find the same text.

**Example:** `search_context(query='earthquake relief')`

```json
{
  "context_snippets": [
    "On April 16, 2016, a 7.8-magnitude earthquake struck Ecuador near Pedernales. Relief efforts in the following weeks led people to donate wat ..."
  ]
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
* **Returns:** Total sales and average sales per day for each group (total divided by the number of days), with a bar chart specification.

**Example:** `query_sales_summary(group_by='family', top_n=2)`

```json
{
  "unit": "units sold (not dollars; the dataset has no prices or revenue)",
  "dates_used": "2017-07-17 to 2017-08-15",
  "days_counted": 30,
  "group_by": "family",
  "total_matched_sales": 24985326.8,
  "matched_rows": 53460,
  "aggregates": [
    {
      "name": "GROCERY I",
      "total_sales": 7359186.3,
      "avg_daily": 245306.2
    },
    {
      "name": "BEVERAGES",
      "total_sales": 5715238.0,
      "avg_daily": 190507.9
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
  "dates_used": "2017-07-17 to 2017-08-15",
  "sample_size": 30,
  "filter_scope": {
    "store": 3,
    "family": "GROCERY I",
    "city": "All"
  },
  "scale_note": "SHAP values are on the log scale, not in sales units. exp(SHAP) is the factor a feature multiplies the forecast by. Never report a SHAP valu ...",
  "top_drivers": [
    {
      "feature": "7-day rolling average sales",
      "mean_abs_shap_log": 3.15,
      "directional_bias": "Positive (boosts sales)"
    },
    {
      "feature": "sales 1 day earlier",
      "mean_abs_shap_log": 1.2,
      "directional_bias": "Positive (boosts sales)"
    },
    "..."
  ],
  "_chart": {
    "type": "horizontal_bar",
    "title": "Mean |SHAP| on the log scale (Sample N=30)",
    "labels": [ "7-day rolling average sales", "sales 1 day earlier", "..." ],
    "values": [ 3.15, 1.2, "..." ]
  }
}
```

---

## 9. `simulate_what_if`

Runs the trained LightGBM model (`lgbm_model.pkl`) twice, with and without changed inputs, and compares the forecasts. This shows how the model reacts, not what would really happen in the store.

* **Parameters:**
  * `store` (int): Target store number (1–54).
  * `family` (string or int): Target product family name or code.
  * `date` (optional str): Target date in `YYYY-MM-DD` format (defaults to the latest date; a date outside the data window also falls back to the latest one, and `note` says so).
  * `onpromotion` (optional float): Override the number of items on promotion that day.
  * `promo_lag_1` (optional float): Override the previous day's promotional items count.
  * `promo_rolling_mean_7` (optional float): Override the 7-day rolling promotion intensity.
  * `dcoilwtico` (optional float): Override WTI crude oil price in $/barrel.
  * `is_holiday` (optional int): 1 if holiday, 0 if regular business day.
* **Returns:** Baseline forecast, simulated counterfactual forecast, the real values that were replaced (`values_before`), absolute delta, percentage lift, and a comparison bar chart.

**Example:** `simulate_what_if(store=3, family='GROCERY I', promo_lag_1=50)`

```json
{
  "store": 3,
  "family": "GROCERY I",
  "date": "2017-08-15",
  "unit": "units sold (not dollars; the dataset has no prices or revenue)",
  "baseline_predicted_sales": 6703.8,
  "simulated_predicted_sales": 6677.3,
  "absolute_delta": -26.5,
  "percentage_change": "-0.4%",
  "values_before": {
    "promo_lag_1": 34.0
  },
  "overrides": {
    "promo_lag_1": 50.0
  },
  "_chart": {
    "type": "comparison_bar",
    "title": "Simulation Impact: Store 3 - GROCERY I",
    "categories": [ "Baseline Prediction", "Simulated Prediction" ],
    "values": [ 6703.8, 6677.3 ]
  }
}
```

---

## 10. `scan_top_anomalies`

Scans the full dataset across all 54 stores and 33 product families for the flagged rows with the lowest anomaly score (most unusual first).

* **Parameters:**
  * `top_n` (optional int): Number of most unusual days to return (default: `5`, max: `20`).
  * `city`, `family` (optional): Limit the scan to one city or product family.
  * `start_date`, `end_date` (optional str): Date range in `YYYY-MM-DD` format.
* **Returns:** Date, store, city, family, actual sales, 7-day average, and anomaly score for each flagged row.

**Example:** `scan_top_anomalies(top_n=2)`

```json
{
  "unit": "units sold (not dollars; the dataset has no prices or revenue)",
  "dates_used": "2017-07-17 to 2017-08-15",
  "total_anomalies_in_slice": 1248,
  "sorted_by": "anomaly_score, lowest (most unusual) first. It compares sales and promotions with the same store and product's last 28 days, so these are not the days with the highest sales.",
  "top_anomalies": [
    {
      "date": "2017-07-26",
      "store_nbr": 53,
      "city": "Manta",
      "family": "DELI",
      "actual_sales": 203.5,
      "7day_rolling_baseline": 242.0,
      "anomaly_score": -0.143
    },
    {
      "date": "2017-07-17",
      "store_nbr": 25,
      "city": "Salinas",
      "family": "PET SUPPLIES",
      "actual_sales": 3.0,
      "7day_rolling_baseline": 7.7,
      "anomaly_score": -0.138
    }
  ],
  "_chart": {
    "type": "bar",
    "title": "Units Sold on the 2 Most Unusual Days",
    "labels": [
      "Store 53 (Manta): DELI [2017-07-26]",
      "Store 25 (Salinas): PET SUPPLIES [2017-07-17]"
    ],
    "values": [
      203.5,
      3.0
    ]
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
        ├─► Removes dollar signs from sales figures (oil prices keep theirs)
        └─► Computes grounding score & dispatches `_chart` to Streamlit Plotly Renderer
```
