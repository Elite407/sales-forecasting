"""ARIMA, SARIMA and Prophet for every store x product family, for the dashboard's Forecast Explorer.

The orders and settings are the ones selected on national sales (reports/national_models.json); only the
parameters are fitted again for each series. Every model is fitted on the days before the dashboard window.

* ARIMA and SARIMA then forecast one day ahead: before each day they see the real sales up to the day
  before, like the LightGBM line in the same chart. Their parameters are not refitted inside the window.
* Prophet does not use recent sales, so its line is one forecast for the whole window (1 to 30 days ahead).
  Its yearly pattern is switched off for a series with less than a year of sales.
* `weekday_average` is the simple baseline: the mean of the same weekday in the four weeks before each day.

    python scripts/store_level_forecasts.py [workers]   # writes reports/store_level_forecasts.csv
"""
from __future__ import annotations

import logging
import sys
import time
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import national_models as nm
import numpy as np
import pandas as pd

OUT = nm.REPORTS / "store_level_forecasts.csv"
FEATURE_STORE = nm.DATA / "processed" / "feature_store.csv"
KINDS = ("arima", "sarima", "prophet")
MIN_DAYS = 60  # fewer days with a history than this is not enough to fit a yearly or weekly pattern


def one_step(model: nm.SarimaForecaster, y_new: pd.Series) -> np.ndarray:
    """One-day-ahead forecasts for y_new: each day is predicted from the real sales up to the day before."""
    res = model.update(y_new).result
    f = res.get_prediction(start=y_new.index[0], end=y_new.index[-1]).predicted_mean
    return nm.zero_when_closed(pd.DataFrame({"p": model._to_units(np.asarray(f))}, index=y_new.index))["p"].to_numpy()


def weekday_average(y: pd.Series, n_test: int, weeks: int = 4) -> np.ndarray:
    """Mean of the same weekday in the last four weeks. Closure days are left out, and forecast as 0."""
    seen = y.where(nm.closure_flags(y.index).sum(axis=1) == 0)
    mean = pd.concat([seen.shift(7 * w) for w in range(1, weeks + 1)], axis=1).mean(axis=1).iloc[-n_test:]
    return nm.zero_when_closed(mean.to_frame("p"))["p"].to_numpy()


def forecast_series(job):
    """All three models for one series. A series with no sales before the window is forecast as 0.

    A series with fewer than MIN_DAYS days since its first sale, or a fit that fails, gets no forecast (NaN).
    """
    store, family, dates, values, n_test, kinds = job
    warnings.simplefilter("ignore")
    logging.disable(logging.WARNING)
    y = pd.Series(values.astype(float), index=pd.DatetimeIndex(dates, freq="D"))
    train, test = y.iloc[:-n_test], y.iloc[-n_test:]
    out = {"store_nbr": store, "family": family, "date": test.index, "weekday_average": weekday_average(y, n_test)}
    seconds, failed = {}, []
    sold = np.flatnonzero(train.to_numpy() > 0)
    train = train.iloc[sold[0]:] if len(sold) else train.iloc[:0]  # days before the first sale are no history
    for kind in kinds:
        t0 = time.perf_counter()
        if len(train) < MIN_DAYS:
            out[kind] = np.zeros(n_test) if not len(sold) else np.full(n_test, np.nan)
            continue
        scale = 1.0
        if kind != "prophet" and not nm.load_choice()[kind]["log"]:
            scale = nm.RAW_SCALE / train.mean()  # raw-scale models expect values near 1 after RAW_SCALE
        try:
            # A yearly pattern cannot be learned from less than a year of sales. With it switched on, Prophet's
            # forecasts for store 52, which opened 88 days before the window, were about ten times too high.
            changes = {"yearly": False} if kind == "prophet" and len(train) < 365 else {}
            model, predict = nm.fit_chosen(kind, train * scale, **changes)
            p = predict(test.index)["predicted"].to_numpy() if kind == "prophet" else one_step(model, test * scale)
            out[kind] = p / scale
        except Exception as exc:  # one bad series must not stop the other 1,781
            out[kind] = np.full(n_test, np.nan)
            failed.append((store, family, kind, repr(exc)[:120]))
        seconds[kind] = time.perf_counter() - t0
    return pd.DataFrame(out), seconds, failed


def jobs(kinds=KINDS):
    window = pd.read_csv(FEATURE_STORE, usecols=["date", "store_nbr", "family"], parse_dates=["date"])
    names = {n: c for c, n in enumerate(sorted(pd.read_csv(nm.DATA / "train.csv", usecols=["family"])["family"].unique()))}
    df = pd.read_csv(nm.DATA / "train.csv", usecols=["date", "store_nbr", "family", "sales"], parse_dates=["date"],
                     dtype={"sales": "float32", "store_nbr": "int16", "family": "category"})
    n_test = window["date"].nunique()
    days = pd.date_range(df["date"].min(), window["date"].max(), freq="D")
    wide = df.pivot_table(index="date", columns=["store_nbr", "family"], values="sales", observed=True)
    del df
    wide = wide.reindex(days).fillna(0.0).astype("float32")  # 25 December has no rows: a true 0
    assert days[-n_test] == window["date"].min()
    return [(int(s), names[f], days, wide[(s, f)].to_numpy(), n_test, kinds) for s, f in wide.columns]


def main(workers: int = 4) -> None:
    todo = jobs()
    parts, failed, t0 = [], [], time.time()
    with ProcessPoolExecutor(workers) as pool:
        for i, (part, _, bad) in enumerate(pool.map(forecast_series, todo, chunksize=4), 1):
            parts.append(part)
            failed += bad
            if i % 100 == 0:
                print(f"{i} of {len(todo)} series, {time.time() - t0:,.0f} s", flush=True)
    table = pd.concat(parts, ignore_index=True)
    columns = [*KINDS, "weekday_average"]
    table[columns] = table[columns].round(3)
    table.to_csv(OUT, index=False)
    print(f"{len(table):,} rows, {len(failed)} failed fits, missing: {table[columns].isna().sum().to_dict()}")
    print(failed[:10])


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 4)
