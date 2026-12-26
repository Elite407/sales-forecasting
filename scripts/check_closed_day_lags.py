"""
Should a closed day enter the sales lags as 0, or as the same weekday one week earlier? (M62)

Decided on TRAINING days only: LightGBM is trained on the days before the last 336 training days, then
scored on 21 rolling 16-day forecasts through them. The test window is never read.

Run from the repo root (needs about 8 GB of memory):  python scripts/check_closed_day_lags.py
"""
import lightgbm as lgb
import numpy as np
import pandas as pd

import national_models as nm
import rebuild_benchmark as rb

PARAMS = {"objective": "tweedie", "tweedie_variance_power": 1.2, "learning_rate": 0.05, "num_leaves": 63,
          "min_child_samples": 20, "verbosity": -1, "seed": 42}
TREES = 359  # the tree count of the shipped model when this was decided


def training_rows(sales, exog, stop, closed_lag):
    launched = np.cumsum(sales > 0, axis=1) > 0
    closed = exog["is_closed"] == 1
    lag_hist = np.where(launched, sales, np.nan)
    roll_hist = np.where(closed, np.nan, lag_hist)
    if closed_lag == "week":
        rb.replace_closed_days(lag_hist, closed, range(lag_hist.shape[1]))
    run_sum, run_n = np.zeros(len(sales)), np.zeros(len(sales))
    X, y = [], []
    for i in range(28, stop):
        if i == 28:
            run_sum, run_n = np.nansum(roll_hist[:, :28], axis=1), (~np.isnan(roll_hist[:, :28])).sum(axis=1)
        feats = rb.sales_features_at(lag_hist, roll_hist, i, run_sum, run_n)
        keep = launched[:, i - 1]
        X.append(np.column_stack([feats[c] if c in rb.SALES_DERIVED else exog[c][:, i]
                                  for c in rb.MODEL_FEATURES])[keep].astype(np.float32))
        y.append(sales[keep, i])
        run_sum = run_sum + np.nan_to_num(roll_hist[:, i])
        run_n = run_n + ~np.isnan(roll_hist[:, i])
    return np.concatenate(X), np.concatenate(y)


def main() -> None:
    dates, sales, exog = rb.panel_to_arrays(rb.build_dense_panel(unknown_promos=False))
    exog["is_shut"][:] = 0  # this decision was made before the shut-store rule (scripts/check_data_rules.py)
    index = pd.DatetimeIndex(dates)
    train, _ = nm.split(nm.load_national())
    national = pd.Series(sales.sum(axis=0), index=index).reindex(train.index)
    first = len(train) - nm.N_ORIGINS * nm.HORIZON
    stop = int(np.flatnonzero(index == train.index[first])[0])
    rows = []
    for closed_lag in ("zero", "week"):
        X, y = training_rows(sales, exog, stop, closed_lag)
        model = lgb.train(PARAMS, lgb.Dataset(X, label=y, feature_name=rb.MODEL_FEATURES), num_boost_round=TREES)
        blocks = []
        for o in nm.rolling_origins(train, first):
            mask = index.isin(train.index[o:o + nm.HORIZON])
            fc = rb.forecast_national(model, dates, sales, exog, mask, recursive=True, closed_lag=closed_lag)
            blocks.append(nm._block(national, o, fc.to_numpy()))
        f = pd.concat(blocks, ignore_index=True)
        after = f[f["date"].dt.strftime("%m-%d").isin(["12-26", "01-02"])]
        rows.append({"closed_day_in_lags": closed_lag, **{k: round(v, 2) for k, v in nm.score(f).items()},
                     "MAE_day_after_closure": round(float((after["predicted"] - after["actual"]).abs().mean()), 2)})
        print(rows[-1], flush=True)
    pd.DataFrame(rows).to_csv(rb.REPORTS / "closed_day_lag_check.csv", index=False)


if __name__ == "__main__":
    main()
