# 🛒 Corporación Favorita — Retail Sales Forecasting & GenAI Analyst

[![Python](https://img.shields.io/badge/Python-3.11+-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.40+-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)](https://streamlit.io/)
[![LightGBM](https://img.shields.io/badge/LightGBM-4.6.0-02569B?style=for-the-badge&logo=lightgbm&logoColor=white)](https://lightgbm.readthedocs.io/)
[![Statsmodels](https://img.shields.io/badge/Statsmodels-ARIMA%20%7C%20SARIMA-4A154B?style=for-the-badge)](https://www.statsmodels.org/)
[![Meta Prophet](https://img.shields.io/badge/Meta%20Prophet-v1.1+-0081FB?style=for-the-badge&logo=meta&logoColor=white)](https://facebook.github.io/prophet/)
[![SHAP](https://img.shields.io/badge/SHAP-Explainable%20AI-blueviolet?style=for-the-badge)](https://shap.readthedocs.io/)
[![Google Gemini](https://img.shields.io/badge/Google%20Gemini-3.5%20Flash%20Lite-4285F4?style=for-the-badge&logo=google&logoColor=white)](https://ai.google.dev/)
[![Kaggle Dataset](https://img.shields.io/badge/Kaggle-Corporaci%C3%B3n%20Favorita-20BEFF?style=for-the-badge&logo=kaggle&logoColor=white)](https://www.kaggle.com/competitions/store-sales-time-series-forecasting)
[![License](https://img.shields.io/badge/License-MIT-green?style=for-the-badge)](LICENSE)

An end-to-end time-series forecasting, model explainability, and AI evaluation/safety pipeline trained on **3.0 million daily store × family sales records** from Corporación Favorita (Ecuador's largest supermarket chain). The system benchmarks classical statistical models (ARIMA, SARIMA, Prophet) against LightGBM, explains predictions via TreeExplainer SHAP, and exposes a guardrailed **Gemini 3.5 Flash Lite** analyst (`gemini-3.5-flash` selectable) equipped with 10 database-querying tools, OWASP LLM guardrails, and an automated evaluation & red-teaming harness.

---

## 📌 Engineering Highlights & Key Results

```
┌──────────────────────────┬──────────────────────────┬──────────────────────────┐
│    TRAINING DATASET      │        COVERAGE          │   CANONICAL TEST WINDOW  │
│  3.0M Daily Rows         │  54 Stores, 33 Families  │  338 National Daily Days │
│  1,782 Unique Series     │  22 Cities, 16 Provinces │  2016-09-12 - 2017-08-15 │
└──────────────────────────┴──────────────────────────┴──────────────────────────┘
```

### Benchmark: rolling 16-day forecasts

A store plans about 16 days ahead, so that is the headline test: **21 forecasts in a row** over the test window. Every model
sees real sales up to the day before each forecast starts, and nothing after it. Written by `scripts/rebuild_benchmark.py` to
`reports/rolling_16day_benchmark.csv`.

| Model | MAE | WMAPE | Average error (bias) | Beats seasonal naive | Beats 4-week average | 95% interval covers |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **LightGBM** | **55,025** | 6.5% | -2,643 | 18 of 21 | 20 of 21 | – |
| SARIMA (1,0,1)(0,1,1)₇ | 80,323 | 9.5% | -40,220 | 18 of 21 | 9 of 21 | 95.5% |
| Prophet | 83,107 | 9.8% | -23,304 | 15 of 21 | 10 of 21 | 96.7% |
| 4-week weekday average | 86,238 | 10.2% | +443 | 17 of 21 | – | – |
| ARIMA (7,1,0) | 97,735 | 11.6% | -19,059 | 10 of 21 | 5 of 21 | 96.7% |
| Seasonal naive | 104,126 | 12.3% | -3,199 | – | 4 of 21 | – |

**What this says:** LightGBM's error is **36% below the 4-week weekday average**, the stronger of the two simple baselines
(p = 0.007), 47% below the seasonal naive and 32% below SARIMA. Its lead over SARIMA is
statistically significant (paired t-test over the 21 forecasts, p = 0.004). SARIMA and Prophet are tied (p = 0.70), and
**neither is clearly better than the 4-week average** (p = 0.42 and 0.78).
The seasonal naive repeats last week, and a closed day in that week is replaced by the same weekday one week earlier. The 4-week average takes the mean of the last four same weekdays, without closed days, so one odd week
cannot spoil a forecast. An 8-week average does slightly better on the training days but slightly worse on the test days, so 4 weeks is the harder opponent here.
LightGBM also uses planned promotions per store and product, which the national models do not see. Every model forecasts 0 for 25 December, when all stores are closed.

**Read 55,025 as "about 50,000 to 70,000".** The same model was trained five more times, each time without a different random 0.4% of the
training rows, and its error ran from 50,437 to 70,024 (average 58,416). Even the worst of these runs is 19% below the 4-week average.
Written by `scripts/check_model_stability.py` to `reports/model_stability.csv`.

**For one store and one product family**, the same forecasts are much less exact, because store errors partly cancel out in the
national total. Written by `scripts/store_level_benchmark.py` to `reports/store_family_16day_benchmark.csv`:

| Model, 16 days ahead | Error (WMAPE) | Bias | Beats 4-week average | National MAE |
| :--- | ---: | ---: | ---: | ---: |
| LightGBM or 4-week average, chosen per family | 15.6% | +0.2% | 18 of 21 | 49,516 |
| Average of shipped and direct | 15.9% | -1.9% | 16 of 21 | 60,124 |
| **LightGBM (shipped)** | **16.0%** | -0.3% | 13 of 21 | 55,025 |
| LightGBM (direct) | 17.0% | -3.6% | 14 of 21 | 69,441 |
| 4-week weekday average | 17.5% | +0.3% | – | 86,272 |
| Seasonal naive | 20.4% | -0.3% | 1 of 21 | 103,928 |

The two simple baselines differ slightly from the national table, because here they skip each store's own shut days.

- **The lead is small and not proven:** 9% below the 4-week average, better in 13 of 21 forecasts (p = 0.08), against 36% on national totals. LightGBM has the lower error for 72% of the series.
- **Fresh produce is the weak spot:** for PRODUCE, 15% of all sales, the simple average is better (12.0% against 15.0%). It also wins for seven small families, 1.7% of sales together.
- **Choosing per family fixes produce, but the total gain is small.** `scripts/family_choice.py` gives each family LightGBM or the 4-week average, whichever did better on the last 336 training days.
  PRODUCE gets the average (better in 19 of 21 training forecasts). On the test year the total error falls from 16.0% to 15.6%, better in 14 of 21 forecasts, but this could be chance (p = 0.16).
  Unlike LightGBM alone, the choice is clearly better than the 4-week average (18 of 21, p = 0.02).
  All of the gain is PRODUCE; the other 17 families that switched make up 2.8% of sales. The headline stays with LightGBM alone.
  The produce problem was first seen on the test year, so this gain may be slightly optimistic, although the choice itself used only training days.
- **A direct model did not help at 16 days.** It forecasts all 16 days at once and never reads its own forecasts. On training days, averaging it with the shipped model
  looked best (12.4% against 12.8%). On the test year that gain was gone (p = 0.92), so the shipped model stays.
- ARIMA, SARIMA and Prophet were not scored per store at 16 days.

**One day ahead**, when every model sees real sales up to yesterday, LightGBM reaches an MAE of 45,839. SARIMA is the closest with 62,716, so LightGBM is
**27% better**. The 4-week average gets 86,196 and the seasonal naive 105,002. These numbers are not comparable with the 16-day table.

An earlier version of this README claimed LightGBM reached 43,947 MAE, a 49.3% reduction
against SARIMA. That figure was real but **computed over just 5 national daily observations**
drawn from a 24-date sample (`data/processed/feature_store.csv`), with those same rows also
serving as the early-stopping validation set — and it was compared against SARIMA's 338
consecutive days. It is withdrawn. See `reports/BENCHMARK_CORRECTION.md`.


1. **Two alignment problems, not one.** Classical models fit the national aggregate (1 series);
   operations need store × family forecasts (1,782 series). Summing LightGBM bottom-up
   ($\hat{Y}_{t}^{\text{nat}} = \sum_{s}\sum_{f}\hat{y}_{s,f,t}$) aligns the **scale** — and
   on the last 30 test days, WMAPE falls from 13.3% per store and family to 4.8% nationally,
   because store-level errors partly cancel out. But scale is only half of it: the **information** must
   match too. Re-feeding observed lags makes LightGBM a one-step forecaster, while the classical
   models forecast the whole horizon blind. The canonical benchmark above reports both, and the
   like-for-like row is the recursive one.
2. **Leakage-Safe Feature Store (verified, not asserted):** 31 engineered features. `notebooks/08` audits `sales_lag_1` and `rolling_mean_7` against the full daily panel and confirms that neither one uses the current day. The other lag and rolling columns are built the same way but are not audited. Strictly 1-day shifted autoregressive lags (`sales_lag_1`, `sales_lag_7`, `sales_lag_14`, `sales_lag_28`; a closed day is replaced by the same weekday one week earlier, a rule chosen on training days in `scripts/check_closed_day_lags.py`), 7-day and 28-day rolling window statistics (computed on launch/closure-masked sales), cyclical sine/cosine calendar harmonics, quincena payday and day-after-payday flags, same-day and lagged promotional signals, and holiday / special-event / closure / earthquake indicators.
3. **Macro Shock Attribution:** Quantified demand response to external shocks: the April 16, 2016 7.8M Pedernales earthquake (a measured **+17–45% lift** in GROCERY I, BEVERAGES and CLEANING over a pre-quake baseline, with the same 2016 calendar window in 2015 as a control), crude oil price swings (WTI forward-filled, and shifted so a forecast only uses the previous day's price), and the start of the month (**about +28% on the 1st**, fading over the next days, against only about +6% on the 16th, the day after the other payday; same weekday and month).
4. **Tool-Calling GenAI Agent & Guardrails:** Integrated `gemini-3.5-flash-lite` (upgraded from `gemini-2.5-flash` after API deprecation) with 10 native Python tools (`query_sales_summary`, `simulate_what_if`, `scan_top_anomalies`, etc.), Pydantic v2 parameter validation, OWASP LLM Top 10 prompt-injection/exfiltration guardrails (`app/genai/guardrails.py`), and a number check that rewrites or withholds answers with unsupported figures.
5. **Reproducible Eval & Red-Team Harness (`evals/`, `tests/`):** Built a deterministic + LLM-as-judge evaluation suite checked against 20 human-labelled samples (**Cohen's $\kappa = 1.00$** on the same samples used to debug the checker), `promptfoo` integration (`promptfooconfig.yaml`), and a red-team suite. The guardrails block **24 of 24** offline attacks (95% Wilson CI 86–100%). These are the project's own test cases, not proof against every attack. In a live test on `gemini-3.5-flash-lite`, they blocked **8 of 8** attacks, against 4 of 8 without them.

---

## 🖥️ Streamlit Application Interface

The dashboard (`app/app.py`) provides an interactive interface over the 53,460-row evaluation sample:

### Tab 1: Overview & Macroeconomic Context
Key metrics, how the bottom-up aggregation works, and the outside events that did and did not move sales.

![Tab 0 — Overview](assets/dashboard_overview.png)

---

### Tab 2: Granular Forecast Explorer
Every model's forecasts against actual sales in one chart: LightGBM, SARIMA, Prophet, ARIMA, the 4-week weekday average and the same day last week. Pick the models and dates, compare their errors in the table, and download the forecasts.

- **One store and product:** any of the 1,782 store $\times$ product family pairs. LightGBM, ARIMA and SARIMA forecast one day ahead. Prophet does not use recent sales, so its line is one forecast made before the first day shown. The classical models keep the orders chosen on national sales and are fitted again for each pair (`scripts/store_level_forecasts.py`). Over all pairs and the 30 days shown, the total error as a share of sales is 13.0% for SARIMA, 13.3% for LightGBM, 15.0% for ARIMA, 15.3% for the 4-week average, 17.5% for Prophet and 18.2% for the same day last week. So one day ahead, LightGBM and SARIMA are practically tied. Two pairs with almost no sales history have no forecast from some models, and the page says so.
- **All stores together:** the rolling 16-day forecasts behind the headline table.

![Tab 1 — Forecast Explorer](assets/dashboard_forecast_explorer.png)

---

### Tab 3: Category Dynamics
Multi-family aggregation showing volume distributions, market basket share shifts, and substitution patterns over time across merchandise families.

![Tab 2 — Category Trends](assets/dashboard_category_trends.png)

---

### Tab 4: Classical Statistical Baselines
Diagnostic panels for **ARIMA(7,1,0)**, **SARIMA(1,0,1)(0,1,1)₇**, and **Meta Prophet** with one 338-day forecast each and the fitted model summaries.

![Tab 3 — Classical Models](assets/dashboard_classical_models.png)

---

### Tab 5: Explainable AI (SHAP)
Global feature importance from SHAP TreeExplainer, and a breakdown of single flagged days. SHAP values are on the log scale because the model uses a Tweedie objective, so the app shows each effect as a multiplier on the forecast.

![Tab 4 — SHAP Explainer](assets/dashboard_shap_explainer.png)

---

### Tab 6: Master Model Benchmark
The rolling 16-day table and the longer benchmark, with feature importance and Prophet components.

![Tab 5 — Model Comparison](assets/dashboard_model_comparison.png)

---

### Tab 7: GenAI Analyst (`gemini-3.5-flash-lite` / `gemini-3.5-flash`)
Conversational assistant connected to the feature store via 10 Pydantic-validated tools. Features defense-in-depth guardrails (input screening, argument bounds, cycle breaker, output redaction, numerical grounding telemetry), response mode switching, and inline Plotly charts.

![Tab 6 — GenAI Analyst](assets/dashboard_genai_analyst.png)

---

### Tab 8: AI Evals & Safety Harness
Red-team results (24 of 24 offline and 8 of 8 live attacks blocked), checker agreement with human labels, live tool-routing metrics, the OWASP/MITRE ATLAS threat model, and an interactive offline guardrail sandbox (prompt-injection testing, Pydantic argument gate, and output redaction/grounding).

---

## 🏗️ System Architecture

```mermaid
flowchart TD
    subgraph Ingestion["1. Data Ingestion & Preprocessing"]
        RAW["Daily Sales (3.0M Rows)<br/>Oil, Holidays, Stores, Families"] --> CLEAN["Imputation & Calendar Merge<br/>(Forward-Filled Oil, Per-Store Holidays)"]
        CLEAN --> FEAT["Feature Store Engine (31 Features)<br/>(Lags [1,7,14,28], Rolling Stats, Sin/Cos)"]
    end

    subgraph Modeling["2. Model Training Pipelines"]
        FEAT -->|"Aggregate Sum"| NAT["National Daily Series (1 Series)"]
        FEAT -->|"Granular Slices"| GRAN["Store × Family Slices (1,782 Series)"]
        
        NAT --> ARIMA["ARIMA(7,1,0)"]
        NAT --> SARIMA["SARIMA(1,0,1)(0,1,1)7"]
        NAT --> PROPHET["Meta Prophet (named holidays)"]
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
        COMP --> UI["Streamlit Dashboard (8 Tabs)"]
        SHAP --> UI
        FEAT --> TOOLS["10 GenAI Python Tools<br/>(What-If Simulator, Anomaly Scanner, Slicer)"]
        TOOLS --> GEMINI["Gemini 3.5 Flash Lite Function-Calling Agent"]
        GEMINI --> UI
    end
```

---

## 📊 Exploratory & Model Diagnostics Proof of Work

| Diagnostic Plot | Category | Engineering Finding |
|---|---|---|
| ![National Sales Trend](assets/eda_national_sales_trend.png) | Exploratory | A December peak every year on top of steady growth. |
| ![Oil vs Sales Macro](assets/eda_oil_vs_sales_macro.png) | Macroeconomic | WTI crude fell from $105 to under $30 over 2014–2016 while sales grew. Levels correlate at −0.77, but week-to-week *changes* correlate at about 0.01, so oil is not a short-run driver of sales. |
| ![Earthquake Impact](assets/eda_earthquake_impact.png) | Demand Shock | April 16, 2016 earthquake drove a measured **+17–45%** lift in GROCERY I, BEVERAGES and CLEANING over a pre-quake baseline (same 2015 window as control) — not +300%. |
| ![Payday Effect](assets/eda_payday_effect.png) | Calendar Seasonality | Sales are **about 28% higher on the 1st** than mid-month and fade back over the next days. After the 15th payday the rise is small (about 6% on the 16th). Same weekday and month compared, 20 December–2 January left out. The data cannot say how much of the 1st is wages. |
| ![SARIMA Forecast](assets/sarima_forecast_walkforward.png) | Validation | One 338-day SARIMA forecast, a stress test far beyond the 16-day horizon. It follows the weekly pattern but runs about 11% too low on average. Its 95% interval covers 97% of the days. |
| ![SHAP Beeswarm Summary](assets/shap_beeswarm_summary.png) | Explainability | The 7-day average of sales dominates, with about half of the total SHAP effect. Yesterday's sales (19–20%), same-day promotions (5%) and the long-run average (4%) follow. Shares are for a sample of 500 rows and move by a point or two between samples. Values are on the log scale. |
| ![SHAP Anomaly Breakdown](assets/shap_anomaly_breakdown.png) | Local Attribution | How each feature multiplies the forecast for one flagged day. SHAP values are on the log scale; the labels show the factors. |

---

## 🏆 Model Benchmark & Evaluation

The headline table, rolling 16-day forecasts, is at the top of this page. This second table keeps two other views on the same
338 test days (2016-09-12 to 2017-08-15): one day ahead, and one 338-day forecast from a single starting point.
The source is `reports/model_comparison_table.csv`.

| Model | Information | MAE | RMSE | MAPE&nbsp;† | WMAPE | MASE |
|---|---|---:|---:|---:|---:|---:|
| **LightGBM, one day ahead** | sees true sales to t−1 | 45,839 | 67,321 | 5.2% | 5.4% | 0.55 |
| SARIMA (1,0,1)(0,1,1)₇ | sees true sales to t−1 | 62,716 | 99,284 | 7.1% | 7.4% | 0.76 |
| ARIMA (7,1,0) | sees true sales to t−1 | 84,720 | 122,950 | 12.3% | 10.0% | 1.03 |
| 4-week weekday average | sees true sales to t−1 | 86,196 | 135,985 | 39.0% | 10.2% | 1.04 |
| Seasonal naive, y[t−7] | sees true sales to t−1 | 105,002 | 157,688 | 42.2% | 12.4% | 1.27 |
| Naive, y[t−1] | sees true sales to t−1 | 165,347 | 227,751 | 45.6% | 19.6% | 2.00 |
| Prophet | 338 days, no feedback | 81,464 | 107,018 | 17.8% | 9.6% | 0.99 |
| Seasonal naive, frozen origin | 338 days, no feedback | 104,951 | 151,868 | 36.0% | 12.4% | 1.27 |
| SARIMA (1,0,1)(0,1,1)₇ | 338 days, no feedback | 107,762 | 148,840 | 11.7% | 12.7% | 1.30 |
| ARIMA (7,1,0) | 338 days, no feedback | 132,987 | 183,860 | 16.2% | 15.7% | 1.61 |
| LightGBM, recursive | 338 days, no feedback | 191,967 | 217,339 | 23.3% | 22.7% | 2.32 |

Over 338 days, Prophet is best, and its lead over SARIMA is significant (Diebold-Mariano p = 0.003–0.034,
`scripts/compare_multistep_models.py`). LightGBM is worst there: it lives on its own forecasts for 11 months, so small errors add up. Do not use it that far ahead.
The models were chosen for 16-day forecasts, not for this one.

**MASE** is the ratio of a model's MAE to the seasonal-naive (lag-7) MAE on the training years, 82,651.
It is scale-free and defined when sales are zero, which MAPE is not. It does **not** compare models with
the seasonal naive on the test window: the test year was harder, so the seasonal naive itself scores 1.27.
Compare the MAE columns for that.

> **† MAPE is reported for completeness only — do not rank models by it.** MAPE divides by the
> actual value, so on days when national sales collapse toward zero (e.g. 1 January, roughly
> 1–2% of a normal day) a single day's percentage error can run into the thousands of percent
> and dominate the mean. That is why the frozen seasonal naive shows a 36% MAPE but a 12% WMAPE on the
> same forecast. **WMAPE** (error weighted by volume) and **MASE** are the metrics used to
> rank models here. See `reports/BENCHMARK_CORRECTION.md`.

### Error against forecast horizon

A 338-step recursive rollout is an extreme horizon. The operational question is days-to-weeks,
so `reports/horizon_benchmark.csv` measures how error grows with h:

| Horizon | LightGBM one-step MAE | LightGBM recursive MAE | Seasonal naive MAE | Recursive penalty |
|---:|---:|---:|---:|---:|
| 7 d | 47,553 | 50,095 | 106,725 | 1.05× |
| 14 d | 48,279 | 78,376 | 119,419 | 1.62× |
| 16 d | 51,564 | 91,614 | 89,635 | 1.78× |
| 28 d | 41,669 | 48,682 | 64,611 | 1.17× |
| 56 d | 34,601 | 43,890 | 75,948 | 1.27× |

Recursive rollout costs a **1.05–1.78× error penalty** over one-step. It beats a frozen seasonal naive at four of the five
horizons and just loses in this 16-day window. Each horizon is a single window ending 2017-08-15, and one window is noisy, so
the rolling 16-day table is the better evidence.

### Known limitations

- **Every model forecasts too low.** Over the 16-day forecasts, SARIMA is about 5% too low on average, Prophet 3% and LightGBM 0.3%.
- **One training run is not exact.** Small changes in the training rows move the 16-day error between about 50,000 and 70,000. Averaging several models might make it steadier; that is not tested.
- **SARIMA forecasts the median, not the mean.** The standard correction was tested. It makes the forecast less low, but the error was slightly larger on training days (80,695 against 79,652), so it is not used.
- **LightGBM is not for long forecasts.** It is best at 16 days, but its error over one 338-day forecast is almost twice the seasonal naive's.
  The direct model reached 77,883 in the same test, the lowest of all models, but that is a single forecast and the model is not shipped.
- **LightGBM's ranges are slightly too narrow, and not in the app.** Per store and family, the 80% range covers 77.3% of the test days and the 95% range 93.5%
  (`reports/store_family_16day.json`). ARIMA, SARIMA and Prophet have national 95% intervals that cover 95–97% of the days.
- **The test year is not fully unseen.** The closed-day problem was noticed in test errors around Christmas 2016. The fix was chosen on training days, but the result may be a little optimistic.
- **Stores that shut and reopen.** A store that has been shut for a week is forecast as 0 until it sells again, because the data never says when it will reopen. If the business supplies the date, the forecast restarts from the store's last normal weeks: 131,015 units for store 18's first 16 days in December 2016, against 166,720 sold (`reports/store_family_16day.json`, `reopened_stores`).
- **No promotions before April 2014.** The data has none on any of the first 455 days, about a third of the training period. It cannot say whether there were none or nobody recorded them. The choice between "zero" and "unknown" was made on training days (`scripts/check_data_rules.py`).
- **No final refit.** The shipped model learned from data up to 11 September 2016. It was not refitted on the last 11 months, and the repo has no forecast after 15 August 2017.
- **The classical models leave some pattern behind.** Their residuals still fail the Ljung-Box test at lags 7 to 28.
- **Some information is not equal.** LightGBM sees planned promotions per store and product; the national models do not.
- **New stores are harder.** In a series' first 28 days, one-day-ahead WMAPE is 15.0%, against 11.7–13.8% later.
- **Untuned hyperparameters.** `num_leaves=63`, `learning_rate=0.05` were not searched.
- **The red-team suite is small.** The guardrails block all 24 attacks (95% Wilson CI [0.862, 1.000]) and none of the 25 normal
  test questions. Both sets were written for this project, and no case tests indirect prompt injection.
- **The guardrails have gaps.** The input filter knows only certain English wordings, so a reworded or translated
  "ignore your instructions" passes it. In two live tries the model refused anyway. The number check catches invented
  numbers, but not a real number with the wrong label, such as a MAE called a bias.
- **The number check has limits.** It cannot tell whether a correct number is used in a wrong sentence. It also accepts numbers from the last 10 tool results of the chat, so a figure for one store can support a sentence about another.
- **An anomaly flag is not a confirmed event.** It means a day was unusual for that store and product compared with its last 28 days.
- **Checker agreement is a development score.** Cohen's κ = 1.00 was measured on the same 20
  cases used to debug the checker. `evals/human_calibration_holdout.jsonl` holds 24 fresh
  unlabelled cases for an honest estimate.

---

## 📓 Modular Jupyter Notebooks

Data exploration, feature engineering, and model training are partitioned into 8 standalone notebooks in `notebooks/`:

- `01_data_cleaning.ipynb`: Missing value imputation, oil resampling, holiday hierarchy resolution.
- `02_exploratory_data_analysis.ipynb`: Seasonal decomposition, macro shock correlations, calendar effects.
- `03_feature_engineering.ipynb`: ADF tests on raw and log sales, ACF/PACF plots, lag derivation, cyclical encodings.
- `04_arima_forecasting.ipynb`: ARIMA(7,1,0) baseline, residual checks, and the rolling 16-day test.
- `05_sarima_forecasting.ipynb`: SARIMA(1,0,1)(0,1,1)₇ on log sales, chosen on training days only, and the rolling 16-day test.
- `06_prophet_forecasting.ipynb`: Prophet with closures and named holidays, added one change at a time.
- `07_lightgbm_forecasting.ipynb`: LightGBM training with a Tweedie objective, gain importance, SHAP.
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

## 🛡️ AI Evaluation & Safety Harness

The `evals/` and `tests/` suites evaluate both the ML forecasting pipeline (data leakage, model determinism) and the GenAI tool-calling agent:

| Suite / Benchmark | Scope | Measured Result |
| :--- | :--- | :--- |
| **Pytest Suite (`tests/`)** | Pipeline, model, full dashboard, guardrails, checkers | **134 / 134 passed** |
| **Offline Red-Team (`n=24`)** | OWASP LLM Top 10 / MITRE ATLAS | **24 of 24 blocked** (95% CI: `[0.862, 1.000]`). On the 12 tool attacks that also ran without guardrails, 9 got through before and 0 after |
| **Normal Questions (`n=25`)** | Golden dataset prompts through the input filter | **0 blocked by mistake** |
| **Input Filter Near-Misses** | 32 harmless questions that use risky words, and 36 attacks | **0 harmless blocked, 0 attacks missed** (the rules were adjusted on these same lists). On fresh wordings: 10 of 15 attacks blocked, 0 of 16 harmless questions blocked |
| **Live Red-Team A/B (`n=8`)** | Live `gemini-3.5-flash-lite` A/B attacks | **8 of 8 blocked**, against 4 of 8 without guardrails (23 December 2026) |
| **Live Functional E2E (`n=8`)** | Single-tool, multi-step, what-if, refusal | Macro Tool **P = 1.000, R = 1.000, F1 = 1.000**; answered or refused correctly in **7 of 8**; Mean Judge Faithfulness = **5.00 / 5.0** |
| **Human Calibration (`n=20`)** | Grounding checker & LLM judge vs. human labels | Checker **$\kappa = 0.794 \to 1.000$** on the samples used to debug it; LLM Judge **$\kappa = 1.000$** |

The live figures were measured before two fixes: in cases `G04` and `G16` the analyst wrote units as dollars, and the judge, which
was the same model as the analyst, still gave 5 / 5. Dollar signs are now removed from sales figures, and the judge is a different model
(`--judge-model`, default `gemini-3.5-flash`). The live run has not been repeated since.

```bash
# Run unit, anti-leakage, and guardrail tests
pytest -v

# Run reproducible offline evaluation + A/B safety benchmark
python evals/run_evals.py --mode deterministic --out reports/eval_report.json

# Run full live Gemini E2E + LLM-as-judge + safety A/B benchmark
python evals/run_evals.py --mode all --model gemini-3.5-flash-lite --out reports/eval_report.json
```

---

## 📚 Technical Decision & Architecture References
- [TECHNICAL_DECISIONS.md](TECHNICAL_DECISIONS.md): Architectural trade-offs (LightGBM vs XGBoost, TF-IDF vs Vector DBs, Streamlit architecture).
- [API_DOCUMENTATION.md](API_DOCUMENTATION.md): Tool declaration schemas, Pydantic guardrails, and JSON responses for all 10 GenAI tools.
- [THREAT_MODEL.md](notes/THREAT_MODEL.md): OWASP Top 10 for LLM Applications (2025) & MITRE ATLAS security threat model.
- [EVAL_AND_SAFETY_REPORT.md](reports/EVAL_AND_SAFETY_REPORT.md): Live evaluation metrics, checker calibration, and red-team findings.
- [FORECASTING_DILEMMAS_AND_ROADMAP.md](notes/FORECASTING_DILEMMAS_AND_ROADMAP.md): Technical deep-dive on recursive multi-step error compounding, direct horizon modeling, and time-series foundation models.
