# Model Card: Corporación Favorita Sales Forecaster

This card describes the LightGBM model shipped in `models/lgbm_model.pkl` and `models/lgbm_model.txt`.

## Model details

*   **Type:** one global LightGBM regressor for all 1,782 store × product-family series
*   **Objective:** Tweedie (variance power 1.2), which suits sales that are never negative and often zero
*   **Size:** 193 trees, 63 leaves, learning rate 0.05. These settings were not tuned.
*   **Inputs:** 30 numeric features. Store and product family are not inputs; the model knows a series only through its own sales history.
*   **Trained:** 23 December 2026, with `notebooks/07_lightgbm_forecasting.ipynb`
*   **License:** MIT

## Intended use

*   **Use it for:** forecasting tomorrow's sales per store and product family, once today's sales are known.
*   **Use with care:** forecasts several days ahead. The model has to reuse its own predictions, and the error grows.
*   **Don't use it for:** other retailers or countries, new stores in their first 28 days, or stock decisions without a person checking them.

## Data

*   **Source:** Kaggle, Corporación Favorita Store Sales: 3,000,888 daily rows, 54 stores in 22 cities, 33 product families.
*   **Training period:** 1 January 2013 to 11 September 2016.
*   **Test period:** 12 September 2016 to 15 August 2017 (338 days).
*   **Choosing the number of trees:** early stopping on the last 90 training days, then a refit on the full training period. The test period was not used.
*   **Preparation:**
    *   Missing oil prices are filled forward from the last known price.
    *   Holidays are matched to each store by city and state, and moved holidays count on their new date.
    *   Days before a product was first sold in a store are left out of training.
    *   Lags and rolling statistics use only earlier days.

## Results

National daily totals over the 338 test days. The canonical table is `reports/model_comparison_table.csv`.

| Setting | LightGBM MAE | Seasonal naive MAE | Best classical MAE |
| :--- | ---: | ---: | ---: |
| One day ahead (sees sales up to yesterday) | **48,208** (WMAPE 5.7%) | 108,365 | not tested |
| 338 days ahead, blind | 107,900 (WMAPE 12.8%) | 107,961 | 94,592 (SARIMA), 97,145 (Prophet) |

*   One day ahead, the model's error is 55.5% below the seasonal naive's.
*   For the long blind forecast, it only matches the seasonal naive. SARIMA and Prophet do better and are statistically tied.
*   Per store and family, WMAPE over the last 30 test days is 13.0%. The national figure for the same days is 4.8%.

Results are not broken down by store type, region or product family.

## What drives the forecasts

SHAP values are on the log scale because of the Tweedie objective, so read them as multipliers, not units. The 7-day average of sales is by far the strongest input, followed by same-day promotions and the long-run average of the series. SHAP describes how the model works, not what causes sales.

## Limitations

*   **One test window.** The model was not tested on rolling windows, and the business horizon of about 16 days was checked on one window only.
*   **No uncertainty range.** It gives single forecasts without intervals.
*   **Oil prices.** The blind forecast reads real future oil prices, which would not be known in practice.
*   **1 January.** Only 25 December is marked as a closed day, although almost no stores trade on 1 January.
*   **Shocks.** It cannot foresee events such as the April 2016 earthquake.

## Ethical considerations

*   **Privacy:** the data contains store totals and no information about individual customers.
*   **Fairness:** if the model under-forecasts some areas, stores there could run short of products. This has not been checked.
