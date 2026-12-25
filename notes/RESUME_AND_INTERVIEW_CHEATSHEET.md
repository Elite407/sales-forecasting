# Resume Bullets & Interview Cheat Sheet

Every number here comes from the December 2026 retrain and can be checked in the repo. The sources are listed at the end.

---

## Part 1: Numbers to know

| Fact | Value |
| :--- | :--- |
| Data | 3,000,888 daily rows, 54 stores × 33 product families = 1,782 series, 22 cities |
| Period | 1 January 2013 to 15 August 2017 |
| Test window | 338 days, 12 September 2016 to 15 August 2017 |
| Model | One LightGBM model, Tweedie objective, 31 features, 295 trees |
| **16 days ahead, 21 rolling forecasts** | **LightGBM MAE 49,626 vs 110,648 for seasonal naive: 55% lower**. Against the stronger 4-week weekday average (86,238): **42% lower**, better in 20 of 21 |
| **Same test, per store and family** | **LightGBM 15.5% error (WMAPE) vs 17.7% for the 4-week average: 12% lower**, p = 0.02, better in 16 of 21. The average wins for PRODUCE, 15% of sales |
| Same test, other models | SARIMA 80,323, Prophet 83,107, ARIMA 97,735. LightGBM vs SARIMA: 38% lower, p = 0.0005 |
| One day ahead | LightGBM MAE 45,016 vs 108,365 for seasonal naive: 58.5% lower (SMAPE 5.0% vs 13.2%) |
| One 338-day forecast | Prophet 81,464, seasonal naive 104,951, SARIMA 107,762, ARIMA 132,987, LightGBM 194,830 (worst) |
| Red-team tests | 24 of 24 offline attacks blocked; 0 of 25 normal questions blocked |
| Earthquake, April 2016 | +17–45% in GROCERY I, BEVERAGES and CLEANING |
| Payday | About +13% the day after, about +2% on the day itself |

### Claims to never use

| Old claim | Why it is wrong |
| :--- | :--- |
| "LightGBM beats SARIMA by 49.3%" or "43,947 MAE" | It averaged 5 test days, and LightGBM saw the previous day's real sales while SARIMA did not |
| "LightGBM is best at every horizon" | Over one 338-day forecast it is the worst model, and Prophet is best |
| "3.4M records" or "23 features" | 3.0M rows and 31 features |
| "+300% after the earthquake" or "+14.8% on paydays" | Neither can be reproduced from the data |
| "Native categorical features" | The model has none. Store and family only enter through each series' own sales history |
| "Walk-forward cross-validation" for LightGBM | The parameters were fitted once. Say "21 rolling 16-day forecasts over a held-out year" |
| "Blocks every attack" or "87.5% to 0%" | The 24 attacks are my own test cases, and half of the old "before" figure was assumed, not measured |

---

## Part 2: Resume bullets

### Option A: Machine learning
**Retail Sales Forecasting** | *Python, LightGBM, Statsmodels, Prophet, SHAP, Streamlit*
- Built a LightGBM model forecasting daily sales for 54 stores × 33 product families (3M rows); cut 16-day-ahead national error (MAE) by 42% versus a 4-week-average baseline and 38% versus SARIMA across 21 rolling forecasts.
- Benchmarked ARIMA, SARIMA, Prophet and LightGBM on the same rolling forecasts, chose every setting on training data only, and tested the gap between models for significance (p = 0.0005).
- Found and withdrew an earlier 49% improvement claim after tracing it to a 5-day test sample and unequal information.

### Option B: Applied GenAI
**Retail Forecasting Analyst** | *Python, Gemini, RAG, Pydantic, LightGBM, Streamlit*
- Built a GenAI analyst with LLM function-calling (10 tools) and TF-IDF retrieval over domain facts, answering questions about sales, forecasts and anomalies.
- Added guardrails mapped to the OWASP LLM Top 10: injection and jailbreak filters, Pydantic-validated tool calls, secret redaction and unsupported-number checks; blocked all 24 attacks in an offline red-team suite.
- Cut the tokens sent to the model by removing chart data from tool results and drawing the charts directly in the app.

---

## Part 3: Interview answers

### 1. "Your table compares LightGBM with SARIMA. Is that fair?"

> "I made it fair on two things: the scale and the sales information.
>
> *Scale:* SARIMA forecasts one national series. LightGBM forecasts 1,782 store-and-family series, so I add its forecasts up to the national total before comparing.
>
> *Information:* both know real sales only up to the day before each 16-day forecast. After that, LightGBM has to feed on its own predictions. Over 21 forecasts it scores 49,626, SARIMA 80,323, a simple 4-week average 86,238, and the seasonal naive 110,648. The gap to SARIMA is significant, p = 0.0005.
>
> One difference remains: LightGBM also sees planned promotions for each store and product, and SARIMA does not. That is part of why it wins, and it's realistic, because a retailer knows its promotions in advance."

### 2. "Is LightGBM better at every horizon?"

> "No. It wins at 16 days, which is what a store needs. But on one 338-day forecast it scores 194,830, the worst of all, while the seasonal naive gets 104,951 and Prophet is best at 81,464. LightGBM leans on the 7-day average and on yesterday's sales. In a long forecast both come from its own predictions, so errors build up. I accepted that, because I chose the model on 16-day forecasts."
>
> *If they ask what improved it:* "Closed days. On 26 December the model saw 'yesterday sold 0' and forecast half of the real sales. I replaced closed days in the lags with the same weekday a week earlier. On training days, the error on the day after a closure fell from about 602,000 to 51,000, so I kept it."

### 3. "Is your interval or your error suspicious anywhere?"

> "It was. My first SARIMA forecast 8% too low, and its 95% interval contained all 338 values, so it was far too wide. The cause was fitting sales in raw units: the optimiser said it had converged, but a parameter never moved. I switched to log sales, chose the order on training days only, and built intervals from rolling forecast errors. Now they cover 95 to 97% of the days. SARIMA is still about 5% too low on average, and I list that as a limitation."

### 4. "You once claimed 49.3% better than SARIMA. What happened?"

> "I checked where the number came from. The app's data file had only 24 dates, so the test set was 5 days, and those days had also been used for early stopping. SARIMA was scored on 338 days without seeing new sales. I rebuilt the benchmark so every model uses one window, added naive baselines, and withdrew the claim. Later I also found that LightGBM's training data overlapped the test window, fixed the split and retrained."

### 5. "Why LightGBM and not XGBoost?"

> "It was a practical choice: histogram-based training is fast and light on memory with 3 million rows, and it supports a Tweedie objective, which suits sales data with many zeros. I didn't benchmark it against XGBoost, so I can't say it is more accurate here."

### 6. "How do you explain a forecast?"

> "With SHAP. The Tweedie objective works on a log scale, so SHAP values aren't units sold. I take the exponential and read each one as a multiplier: 1.20 means that feature raises the forecast by 20%. An earlier version of my dashboard labelled log values as units. I fixed it and added a test for it. SHAP describes the model, not cause and effect."

### 7. "Why TF-IDF and not a vector database?"

> "The knowledge base has 16 short facts, and questions use clear keywords like 'earthquake' or 'oil price'. TF-IDF runs in memory with no extra service. The weakness is exact wording: I trim word endings, but it still can't match synonyms. With more documents or more varied questions, I'd move to embeddings."

### 8. "How does the tool-calling loop work?"

> "Gemini gets the schemas of 10 Python tools and picks one with arguments. Pydantic checks the arguments, for example that the store is between 1 and 54, and rejects anything unknown. The tool runs locally on the data or the model, and the result goes back to Gemini for the answer. Chart data is removed first to save tokens, and the app draws it. The loop is limited to 7 rounds, stops repeated calls, and has to answer in the last round."

### 9. "How good are your guardrails?"

> "In my offline suite of 24 attacks they block all 24. One was only flagged at first: it gets the model to invent an error figure. Now an answer with unsupported numbers is rewritten once, and withheld if no tool supports it. In a small live test they blocked 8 of 8, against 4 of 8 for the model alone. The model-alone number varies between runs. None of my 25 normal test questions were blocked by mistake. These are my own test cases, so I wouldn't claim protection against every attack. I know three gaps: the input filter misses reworded or translated attacks, the number check catches invented numbers but not a real number with the wrong label, and I don't yet test indirect injection."

### 10. "If you need 14 days ahead, where does yesterday's sales value come from?"

> "Two options. *Recursive:* feed each forecast back in as the next day's input, which is what my 16-day test measures. *Direct:* only use lags of 14 days or more, or train one model per horizon, so no forecast depends on another. Direct avoids the feedback but gives up the most recent sales. I tested both on the same 21 forecasts. Per store and family, the recursive model has a 15.5% error and the direct one 16.9%. On training days the average of the two looked best, but on the test year the gain was gone, so I kept the recursive model. Over 338 days the direct one is far better, 61,247 against 194,830, though that is only one forecast."

### 11. "Your 5.9% error is national. How good is one store?"

> "Much less exact: 15.5% per store and product family at 16 days. In the national total, store errors partly cancel out. A 4-week average gets 17.7%, so my lead is 12% there, not 42%. And for fresh produce the simple average is better: 12.3% against 14.4%."

### 12. "What did you do about fresh produce?"

> "I let training days choose for each family, LightGBM or the 4-week average, with a model that never saw those days. They clearly chose the average for produce, 19 of 21 forecasts. On the test year the total error went from 15.5% to 15.2%. That is not significant, p = 0.27, so I report it as a fix for produce, not as a better model. One caveat: I noticed the produce problem on the test year, so the gain may be slightly optimistic, even though the choice itself used only training days."

---

## Sources

| Numbers | File |
| :--- | :--- |
| Model errors | `reports/rolling_16day_benchmark.csv`, `reports/model_comparison_table.csv`, `reports/horizon_benchmark.csv` |
| Forecast chosen per family | `reports/family_choice.json`, `reports/family_choice_by_family.csv` |
| Error per store and family | `reports/store_family_16day_benchmark.csv`, `reports/store_family_16day_breakdown.csv` |
| Significance tests, bias and intervals | `scripts/compare_multistep_models.py` |
| Red-team results | `reports/eval_report.json`, `reports/EVAL_AND_SAFETY_REPORT.md` |
| Why the old claims were withdrawn | `reports/BENCHMARK_CORRECTION.md` |
