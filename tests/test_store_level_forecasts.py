"""The saved ARIMA, SARIMA and Prophet forecasts for single stores must fit the data the dashboard shows."""
import os

import numpy as np
import pandas as pd
import pytest

from app.config import REPO_ROOT

KEYS = ["store_nbr", "family", "date"]
MODELS = ["arima", "sarima", "prophet", "weekday_average"]
# Store 6 had sold family 1 for only a week, and ARIMA cannot be fitted to the six sales days of store 22, family 20.
NO_FORECAST = {("arima", 6, 1), ("sarima", 6, 1), ("prophet", 6, 1), ("arima", 22, 20)}


@pytest.fixture(scope="module")
def tables():
    forecasts = pd.read_csv(os.path.join(REPO_ROOT, "reports", "store_level_forecasts.csv"), parse_dates=["date"])
    shown = pd.read_csv(os.path.join(REPO_ROOT, "data", "processed", "feature_store.csv"), usecols=KEYS + ["sales", "sales_lag_7"],
                        parse_dates=["date"])
    return forecasts, shown


def test_there_is_one_forecast_for_every_row_of_the_dashboard(tables):
    forecasts, shown = tables
    assert not forecasts.duplicated(KEYS).any()
    assert len(forecasts) == len(shown) == len(forecasts.merge(shown, on=KEYS))
    long = forecasts.melt(id_vars=KEYS, value_vars=MODELS, var_name="model")
    missing = long[~np.isfinite(long["value"])]
    assert set(zip(missing["model"], missing["store_nbr"], missing["family"])) == NO_FORECAST
    assert len(missing) == len(NO_FORECAST) * forecasts["date"].nunique()
    assert (long["value"].dropna() >= 0).all()


def test_forecasts_belong_to_the_right_store_and_product(tables):
    """A mix-up of stores, products or units would push the error far above the simple baseline."""
    df = tables[0].merge(tables[1], on=KEYS)
    baseline = (df["sales_lag_7"] - df["sales"]).abs().sum()
    for m in MODELS:
        assert (df[m] - df["sales"]).abs().sum() < 1.5 * baseline, m
