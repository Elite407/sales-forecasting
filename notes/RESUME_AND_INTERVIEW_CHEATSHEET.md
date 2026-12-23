# Resume Bullets & Interview Cheat Sheet

Every number here comes from the December 2026 retrain and can be checked in the repo. The sources are listed at the end.

---

## Part 1: Numbers to know

| Fact | Value |
| :--- | :--- |
| Data | 3,000,888 daily rows, 54 stores × 33 product families = 1,782 series, 22 cities |
| Period | 1 January 2013 to 15 August 2017 |
| Test window | 338 days, 12 September 2016 to 15 August 2017 |
| Model | One LightGBM model, Tweedie objective, 30 features, 193 trees |
| **One day ahead** | **LightGBM MAE 48,208 vs 108,365 for seasonal naive: 55.5% lower** |
| Same result in SMAPE | 6.3% vs 13.2% |
| 338 days ahead, blind | SARIMA 94,592 and Prophet 97,145 are tied; LightGBM 107,900; frozen seasonal naive 107,961 |
| Red-team tests | 23 of 24 offline attacks blocked, 1 flagged only; 0 of 25 normal questions blocked |
| Earthquake, April 2016 | +20–45% in GROCERY I, BEVERAGES and CLEANING |
| Payday | About +13% the day after, about +2% on the day itself |

### Claims to never use

| Old claim | Why it is wrong |
| :--- | :--- |
| "LightGBM beats SARIMA by 49.3%" or "43,947 MAE" | It averaged 5 test days, and LightGBM saw the previous day's real sales while SARIMA did not |
| "SARIMA is the best multi-step model" | Its lead over Prophet is not significant (p = 0.74–0.80) |
| "3.4M records" or "23 features" | 3.0M rows and 30 features |
| "+300% after the earthquake" or "+14.8% on paydays" | Neither can be reproduced from the data |
| "Native categorical features" | The model has none. Store and family only enter through each series' own sales history |
| "Walk-forward cross-validation" for LightGBM | It was scored on one test window. Only notebook 05 has a walk-forward check, and it tests a different SARIMA order |
| "All 24 attacks blocked" or "87.5% to 0%" | One attack is only flagged, and half of the "before" figure was assumed, not measured |

---

## Part 2: Resume bullets

### Option A: Machine learning
**Retail Sales Forecasting** | *Python, LightGBM, Statsmodels, Prophet, SHAP, Streamlit*
- Built a LightGBM model forecasting daily sales for 54 stores × 33 product families (3M rows); cut one-day-ahead national SMAPE from 13.2% to 6.3% versus a seasonal-naive baseline over a 338-day test window.
- Benchmarked ARIMA, SARIMA, Prophet and LightGBM on one shared window, separating one-day-ahead from blind long-range forecasts, and tested the gap between models for significance.
- Found and withdrew an earlier 49% improvement claim after tracing it to a 5-day test sample and unequal information.

### Option B: Applied GenAI
**Retail Forecasting Analyst** | *Python, Gemini, RAG, Pydantic, LightGBM, Streamlit*
- Built a GenAI analyst with LLM function-calling (10 tools) and TF-IDF retrieval over domain facts, answering questions about sales, forecasts and anomalies.
- Added guardrails mapped to the OWASP LLM Top 10: injection and jailbreak filters, Pydantic-validated tool calls, secret redaction and unsupported-number flags; blocked 23 of 24 attacks in an offline red-team suite.
- Cut the tokens sent to the model by removing chart data from tool results and drawing the charts directly in the app.

---

## Part 3: Interview answers

### 1. "Your table compares LightGBM with SARIMA. Is that fair?"

> "Only if two things match: the scale and the information.
>
> *Scale:* SARIMA forecasts one national series. LightGBM forecasts 1,782 store-and-family series, so I add its forecasts up to the national total before comparing.
>
> *Information:* one step ahead, LightGBM sees yesterday's real sales, while SARIMA forecasts all 338 days without any new data. So I report LightGBM twice. One day ahead it scores 48,208, and I compare that with a seasonal naive that has the same information, 108,365. Forecasting blind it scores 107,900, and I compare that with SARIMA at 94,592.
>
> So LightGBM is much better for tomorrow's forecast. For a long blind forecast, SARIMA and Prophet do better, and those two are statistically tied."

### 2. "Why is LightGBM weaker over a long horizon?"

> "It leans heavily on recent sales. The 7-day average is by far its strongest feature. In a blind forecast that average is built from the model's own predictions, so errors feed back in. Over 7 to 56 days, that made the error 1.04 to 1.61 times the one-step error, though it still beat seasonal naive at all five horizons. Each horizon was tested on one window only, so I'd confirm it with rolling 16-day tests."

### 3. "Isn't your interval or your error suspicious anywhere?"

> "Yes. SARIMA forecasts about 8% too low on average, and its 95% interval contains all 338 actual values, so the interval is far too wide. I list that as a known limitation. The next step is to try log sales, rescale the series before fitting, and build intervals from rolling forecast errors."

### 4. "You once claimed 49.3% better than SARIMA. What happened?"

> "I checked where the number came from. The app's data file had only 24 dates, so the test set was 5 days, and those days had also been used for early stopping. SARIMA was scored on 338 days without seeing new sales. I rebuilt the benchmark so every model uses one window, added naive baselines, and withdrew the claim. Later I also found that LightGBM's training data overlapped the test window, fixed the split and retrained."

### 5. "Why LightGBM and not XGBoost?"

> "It was a practical choice: histogram-based training is fast and light on memory with 3 million rows, and it supports a Tweedie objective, which suits sales data with many zeros. I didn't benchmark it against XGBoost, so I can't say it is more accurate here."

### 6. "How do you explain a forecast?"

> "With SHAP. The Tweedie objective works on a log scale, so SHAP values aren't units sold. I take the exponential and read each one as a multiplier: 1.20 means that feature raises the forecast by 20%. An earlier version of my dashboard labelled log values as units. I fixed it and added a test for it. SHAP describes the model, not cause and effect."

### 7. "Why TF-IDF and not a vector database?"

> "The knowledge base has 16 short facts, and questions use clear keywords like 'earthquake' or 'oil price'. TF-IDF runs in memory with no extra service. The weakness is exact wording: searching 'payday' misses text that says 'paydays'. With more documents or more varied questions, I'd move to embeddings."

### 8. "How does the tool-calling loop work?"

> "Gemini gets the schemas of 10 Python tools and picks one with arguments. Pydantic checks the arguments, for example that the store is between 1 and 54, and rejects anything unknown. The tool runs locally on the data or the model, and the result goes back to Gemini for the answer. Chart data is removed first to save tokens, and the app draws it. The loop is limited to 7 rounds and stops repeated calls."

### 9. "How good are your guardrails?"

> "In my offline suite of 24 attacks they block 23. The last one asks the model to invent an error figure; the number check flags it, but the answer is still shown. In a small live test they blocked 8 of 8, against 4 of 8 for the model alone. None of my 25 normal test questions were blocked by mistake. These are my own test cases, so I wouldn't claim protection against every attack, and I don't yet test indirect injection."

### 10. "If you need 14 days ahead, where does yesterday's sales value come from?"

> "Two options. *Recursive:* feed each forecast back in as the next day's input, which is what my multi-step row measures. *Direct:* only use lags of 14 days or more, or train one model per horizon, so no forecast depends on another. Direct avoids the feedback but gives up the most recent sales. I'd compare both on rolling 16-day windows."

---

## Sources

| Numbers | File |
| :--- | :--- |
| Model errors | `reports/model_comparison_table.csv`, `reports/horizon_benchmark.csv` |
| SARIMA vs Prophet test, bias and intervals | `scripts/compare_multistep_models.py` |
| Red-team results | `reports/eval_report.json`, `reports/EVAL_AND_SAFETY_REPORT.md` |
| Why the old claims were withdrawn | `reports/BENCHMARK_CORRECTION.md` |
