# Model Card: Corporación Favorita Sales Forecaster

This card describes the LightGBM model shipped in `models/lgbm_model.pkl` and `models/lgbm_model.txt`.

## Model details

*   **Type:** one global LightGBM regressor for all 1,782 store × product-family series
*   **Objective:** Tweedie (variance power 1.2), which suits sales that are never negative and often zero
*   **Size:** 295 trees, 63 leaves, learning rate 0.05. These settings were not tuned.
*   **Inputs:** 31 numeric features. Store and product family are not inputs; the model knows a series only through its own sales history.
*   **Trained:** 23 December 2026, with `notebooks/07_lightgbm_forecasting.ipynb`
*   **License:** MIT

## Intended use

*   **Use it for:** forecasting sales per store and product family from 1 to about 16 days ahead.
*   **Use with care:** horizons beyond a few weeks. The model has to reuse its own predictions, and over 338 days its error is almost twice that of the seasonal naive.
*   **Don't use it for:** other retailers or countries, or stock decisions without a person checking them.

## Data

*   **Source:** Kaggle, Corporación Favorita Store Sales: 3,000,888 daily rows, 54 stores in 22 cities, 33 product families.
*   **Training period:** 1 January 2013 to 11 September 2016.
*   **Test period:** 12 September 2016 to 15 August 2017 (338 days).
*   **Choosing the number of trees:** early stopping on the last 90 training days, then a refit on the full training period. The test period was not used.
*   **Preparation:**
    *   Missing oil prices are filled forward, and a forecast only uses the previous day's price.
    *   25 December and 1 January are marked as closed days. Special events, such as football matches, have their own flag.
    *   Holidays are matched to each store by city and state, and moved holidays count on their new date.
    *   Days before a product was first sold in a store are left out of training. The first weeks after a launch are kept, with empty lags.
    *   Lags and rolling statistics use only earlier days. In the lags, a closed day gets the same weekday one week earlier instead of 0.
    *   25 December is always forecast as 0.

## Results

National daily totals. The headline is 21 rolling 16-day forecasts, where every model knows the same past sales (`reports/rolling_16day_benchmark.csv`).

| Setting | LightGBM MAE | Seasonal naive MAE | 4-week weekday average MAE | Best other model |
| :--- | ---: | ---: | ---: | ---: |
| **16 days ahead, rolling** | **49,626** (WMAPE 5.9%) | 110,648 | 86,238 | 80,323 (SARIMA) |
| One day ahead (sees sales up to yesterday) | 45,016 (WMAPE 5.3%) | 108,365 | not tested | not tested |
| One 338-day forecast | 194,830 (WMAPE 23.0%) | 104,951 | not tested | 81,464 (Prophet) |

*   Over 16 days, the error is 42% below the 4-week weekday average (better in 20 of 21 forecasts), 55% below the seasonal naive and 38% below SARIMA (p = 0.0005). LightGBM also uses planned promotions, which SARIMA does not see.
*   **Per store and family, 16 days ahead, WMAPE is 15.5%**, against 17.7% for the 4-week weekday average and 21.1% for the seasonal naive (better than the 4-week average in 16 of 21 forecasts, p = 0.02).
*   By store type, that error runs from 14.1% (type A) to 18.4% (type C). LightGBM beats the 4-week average for all five types.
*   By product family, it ranges from 13% to 17% for most large families. For PRODUCE (15% of sales) the 4-week average is better: 12.3% against 14.4%. Rarely sold families such as BOOKS and BABY CARE have errors above 100%.
*   Per store and family, one-day-ahead WMAPE over the last 30 test days is 12.9%. The national figure for the same days is 4.9%.
*   In the first 28 days after a launch, one-day-ahead WMAPE is 15.6%. For series older than a year it is 13.7%.

The full split by product family, store type and days ahead is in `reports/store_family_16day_breakdown.csv`. Results are not broken down by region.

## What drives the forecasts

SHAP values are on the log scale because of the Tweedie objective, so read them as multipliers, not units. The 7-day average of sales is the strongest input (about half of the total SHAP effect), followed by yesterday's sales (19%) and same-day promotions (6%). SHAP describes how the model works, not what causes sales.

## Limitations

*   **Not for long forecasts.** Over one 338-day forecast it feeds on its own predictions and does worse than the seasonal naive.
*   **One test year.** All results come from September 2016 to August 2017.
*   **Ranges are slightly too narrow.** The app shows single forecasts. Ranges per store and family were tested: the 80% range covers 77.5% of days and the 95% range 93.4%.
*   **Weak on fresh produce.** Use the 4-week weekday average for PRODUCE: it was better on training days (11.4% against 17.0%) and on the test year (12.3% against 14.4%). Choosing per family lowers the total error from 15.5% to 15.2%, which is not statistically significant (p = 0.27). The choice per family is in `reports/family_choice_by_family.csv`.
*   **Not refitted.** The model has not learned from the last 11 months of the data.
*   **Slightly low on average.** The 16-day forecasts are about 1% too low.
*   **Shocks.** It cannot foresee events such as the April 2016 earthquake.

## Ethical considerations

*   **Privacy:** the data contains store totals and no information about individual customers.
*   **Fairness:** if the model under-forecasts some areas, stores there could run short of products. The error is similar across store types (14.1% to 18.4%), but regions were not checked.
