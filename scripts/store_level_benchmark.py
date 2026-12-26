"""How accurate are 16-day forecasts for ONE store and ONE product family? (M74)

The headline benchmark scores national totals, where store errors partly cancel out. This script scores the
same 21 rolling 16-day forecasts for each of the 1,782 store x family series, and tests two alternatives to
the shipped model:

* recursive: the shipped model. It forecasts day by day and feeds its own forecasts back as lags.
* direct:    one model that forecasts all 16 days at once. It only uses sales known before the forecast
             starts, plus the number of days ahead, so it never reads its own forecasts.
* average:   the mean of the two.

The choice between them uses the last 96 TRAINING days (6 forecasts), with models that never saw those days.
The prediction ranges come from the errors on the same days. The test year only gives the final scores.

    python scripts/store_level_benchmark.py     # needs data/clean_merged.csv; run it on Colab (about 10 minutes)
"""
from __future__ import annotations

import json
import pickle
import sys
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.stats import ttest_1samp

sys.path.insert(0, str(Path(__file__).resolve().parent))
import national_models as nm
import rebuild_benchmark as rb

H = nm.HORIZON
VAL_ORIGINS = 6
ORIGIN_STEP = 10          # one training forecast every 10 days: shares no factor with 7, so every weekday is covered
MAX_ROUNDS = 500
LEVELS = {"80": (0.10, 0.90), "95": (0.025, 0.975)}
HORIZON_BINS = [0, 5, 10, H]
PARAMS = {"objective": "tweedie", "tweedie_variance_power": 1.2, "metric": "mae", "learning_rate": 0.05,
          "num_leaves": 63, "min_child_samples": 20, "verbosity": -1, "seed": 42}  # as in notebook 07

KNOWN_AHEAD = [f for f in rb.MODEL_FEATURES if f not in rb.SALES_DERIVED and f != "dcoilwtico"]
DIRECT_FEATURES = ["days_ahead", *KNOWN_AHEAD, "dcoilwtico", "last_day", *[f"same_weekday_{k}" for k in (1, 2, 3, 4)],
                   "same_weekday_mean_4", "rolling_mean_7", "rolling_std_7", "rolling_mean_28", "rolling_std_28",
                   "expanding_mean_sales"]
NAMES = {"recursive": "LightGBM (shipped, recursive)", "direct": "LightGBM (direct)",
         "average": "LightGBM (average of both)", "weekday_average": "4-week weekday average",
         "last_week": "Seasonal naive"}
CANDIDATES = ("recursive", "direct", "average")
BASELINES = ("weekday_average", "last_week")


# ----------------------------------------------------------------------- direct model
def active(closed, launched, shut, o: int) -> np.ndarray:
    """Series that can sell on day `o`, as far as anyone knows the day before: launched, and not in a long shutdown."""
    return launched[:, o - 1] & ~rb.long_shut(closed, shut, o)


def direct_features(lag_hist, roll_hist, exog, o: int, days: int = H, oil_from: int | None = None) -> np.ndarray:
    """Features for the forecasts of days o .. o+days-1, shape (days * series, features). Sales before day `o` only."""
    n = lag_hist.shape[0]
    seen = ~np.isnan(roll_hist[:, :o])
    count = seen.sum(axis=1)
    fixed = {"expanding_mean_sales": np.where(count > 0, np.nansum(roll_hist[:, :o], axis=1) / np.maximum(count, 1), np.nan),
             "last_day": lag_hist[:, o - 1], "dcoilwtico": exog["dcoilwtico"][:, o if oil_from is None else oil_from]}
    for w in (7, 28):
        fixed[f"rolling_mean_{w}"], fixed[f"rolling_std_{w}"] = rb._nan_mean_std(roll_hist[:, o - w:o])
    blocks = []
    for h in range(1, days + 1):
        target = o + h - 1
        newest = target - 7 * ((h - 1) // 7 + 1)      # latest same weekday that is already known
        weekday = {f"same_weekday_{k}": lag_hist[:, newest - 7 * (k - 1)] for k in (1, 2, 3, 4)}
        weekday["same_weekday_mean_4"] = rb._nan_mean_std(np.column_stack(list(weekday.values())))[0]
        feats = {**fixed, **weekday, **{c: exog[c][:, target] for c in KNOWN_AHEAD}, "days_ahead": np.full(n, h)}
        blocks.append(np.column_stack([feats[c] for c in DIRECT_FEATURES]).astype(np.float32))
    return np.vstack(blocks)


def direct_training_rows(sales, launched, lag_hist, roll_hist, exog, origins) -> tuple[np.ndarray, np.ndarray]:
    X, y = [], []
    for o in origins:
        shut = exog["is_shut"][:, o:o + H].T.ravel() == 1  # a shut store says nothing about demand (M92)
        keep = np.tile(launched[:, o - 1], H) & ~shut
        X.append(direct_features(lag_hist, roll_hist, exog, o)[keep])
        y.append(sales[:, o:o + H].T.ravel()[keep])
    return np.vstack(X), np.concatenate(y)


def recursive_training_rows(sales, launched, lag_hist, roll_hist, exog, days) -> tuple[np.ndarray, np.ndarray]:
    """The training rows of notebook 07: one day ahead, real sales up to the day before."""
    known = ~np.isnan(roll_hist)
    run_sum, run_n = np.cumsum(np.where(known, roll_hist, 0), axis=1), np.cumsum(known, axis=1)
    X, y = [], []
    for i in days:
        keep = launched[:, i - 1] & (exog["is_shut"][:, i] != 1)
        f = rb.sales_features_at(lag_hist, roll_hist, i, run_sum[:, i - 1], run_n[:, i - 1])
        X.append(np.column_stack([f[c] if c in rb.SALES_DERIVED else exog[c][:, i]
                                  for c in rb.MODEL_FEATURES]).astype(np.float32)[keep])
        y.append(sales[keep, i])
    return np.vstack(X), np.concatenate(y)


def fit_early_stopping(train, valid, names) -> lgb.Booster:
    data = lgb.Dataset(train[0], label=train[1], feature_name=names)
    return lgb.train(PARAMS, data, num_boost_round=MAX_ROUNDS,
                     valid_sets=[lgb.Dataset(valid[0], label=valid[1], reference=data)],
                     callbacks=[lgb.early_stopping(30), lgb.log_evaluation(100)])


# -------------------------------------------------------------------------- forecasts
def is_christmas(dates) -> np.ndarray:
    d = pd.DatetimeIndex(dates)
    return np.asarray((d.month == 12) & (d.day == 25))


def direct_forecast(model, lag_hist, roll_hist, exog, active_at_origin, dates, o, days=H, oil_from=None) -> np.ndarray:
    raw = model.predict(direct_features(lag_hist, roll_hist, exog, o, days, oil_from)).reshape(days, -1).T
    p = np.where(active_at_origin[:, None], np.clip(raw, 0, None), 0.0)
    p[:, is_christmas(dates[o:o + days])] = 0.0
    return p


def baseline_forecasts(lag_hist, roll_hist, active_at_origin, dates, o) -> dict[str, np.ndarray]:
    """Per series: last week, and the mean of the last four same weekdays.

    They read the same cleaned histories as LightGBM, so closed days (M93), shut stores (M92) and days before a
    launch (M94) are not counted as zero sales. A weekday without any history gets the mean of the days there are.
    """
    week = np.arange(H) % 7
    average, any_day = (rb._nan_mean_std(w)[0] for w in (
        roll_hist[:, o - 28:o].reshape(-1, 4, 7).transpose(0, 2, 1).reshape(-1, 4), roll_hist[:, o - 28:o]))
    average = average.reshape(-1, 7)
    average = np.where(np.isnan(average), any_day[:, None], average)
    out = {"last_week": lag_hist[:, o - 7:o][:, week], "weekday_average": average[:, week]}
    for k, p in out.items():
        out[k] = p = np.where(active_at_origin[:, None], np.nan_to_num(p), 0.0)
        p[:, is_christmas(dates[o:o + H])] = 0.0
    return out


def rolling_forecasts(recursive_model, direct_model, dates, sales, exog, closed, launched, origins) -> dict[str, np.ndarray]:
    """name -> forecasts of shape (origins, series, 16 days)."""
    shut = exog["is_shut"] == 1
    lag_hist, roll_hist = rb.histories(sales, closed, launched, shut)
    out = {k: [] for k in NAMES}
    for o in origins:
        mask = np.zeros(len(dates), dtype=bool)
        mask[o:o + H] = True
        rec = rb.forecast_series(recursive_model, dates, sales, exog, mask, recursive=True).to_numpy()
        can_sell = active(closed, launched, shut, o)
        dir_ = direct_forecast(direct_model, lag_hist, roll_hist, exog, can_sell, dates, o)
        for k, p in {"recursive": rec, "direct": dir_, "average": (rec + dir_) / 2,
                     **baseline_forecasts(lag_hist, roll_hist, can_sell, dates, o)}.items():
            out[k].append(p)
    return {k: np.stack(v) for k, v in out.items()}


def chained_direct(model, dates, sales, exog, closed, launched, first) -> np.ndarray:
    """One forecast of the whole test period from a single start: 16 days at a time, each block reading the one before."""
    shut = exog["is_shut"] == 1
    can_sell = active(closed, launched, shut, first)
    shut[:, first:] = rb.long_shut(closed, shut, first)[:, None]
    known = launched.copy()
    known[:, first:] = known[:, [first - 1]]
    hist = sales.copy()
    hist[:, first:] = np.nan
    for o in range(first, sales.shape[1], H):
        days = min(H, sales.shape[1] - o)
        lag_hist, roll_hist = rb.histories(hist, closed, known, shut)
        hist[:, o:o + days] = direct_forecast(model, lag_hist, roll_hist, exog, can_sell, dates, o, days, first)
    return hist[:, first:]


# ---------------------------------------------------------------------------- scoring
def wmape(actual, predicted) -> float:
    return float(np.abs(predicted - actual).sum() / actual.sum() * 100)


def score_table(actual: np.ndarray, forecasts: dict[str, np.ndarray], names: dict[str, str] = NAMES) -> pd.DataFrame:
    """Error per store and family, plus the national error of the same forecasts."""
    by_origin = {k: np.abs(p - actual).mean(axis=(1, 2)) for k, p in forecasts.items()}
    by_series = {k: np.abs(p - actual).sum(axis=(0, 2)) for k, p in forecasts.items()}
    sells = actual.sum(axis=(0, 2)) > 0
    rows = []
    for k, p in forecasts.items():
        row = {"Model": names[k], "WMAPE": wmape(actual, p), "MAE": np.abs(p - actual).mean(),
               "Bias_%": (p - actual).sum() / actual.sum() * 100}
        for b in BASELINES:
            diff = by_origin[k] - by_origin[b]
            row[f"Beats_{b}"] = f"{(diff < 0).sum()} of {len(diff)}" if k != b else ""
            row[f"p_vs_{b}"] = float(ttest_1samp(diff, 0).pvalue) if k != b else np.nan
            row[f"Series_better_than_{b}_%"] = (by_series[k] < by_series[b])[sells].mean() * 100 if k != b else np.nan
        row["National_MAE"] = np.abs(p.sum(axis=1) - actual.sum(axis=1)).mean()
        row["National_WMAPE"] = wmape(actual.sum(axis=1), p.sum(axis=1))
        rows.append(row)
    return pd.DataFrame(rows).sort_values("WMAPE").round(4).reset_index(drop=True)


def breakdown(actual, forecasts, groups: dict[str, np.ndarray]) -> pd.DataFrame:
    """WMAPE by product family, store type and days ahead."""
    rows = []
    for kind, labels in groups.items():
        for value in pd.unique(labels):
            m = labels == value
            pick = (lambda a: a[:, :, m]) if kind == "days_ahead" else (lambda a: a[:, m, :])
            a = pick(actual)
            rows.append({"group": kind, "value": value, "share_of_sales_%": a.sum() / actual.sum() * 100,
                         **{f"{k}_WMAPE": wmape(a, pick(p)) if a.sum() else np.nan for k, p in forecasts.items()},
                         **{f"{k}_bias_%": (pick(forecasts[k]) - a).sum() / a.sum() * 100 if a.sum() else np.nan
                            for k in CANDIDATES}})
    return pd.DataFrame(rows).round(3)


# ----------------------------------------------------------------------------- ranges
def fit_ranges(actual, predicted, n_bins: int = 10) -> dict:
    """Quantiles of the relative error, by size of the forecast and by days ahead."""
    horizon = np.broadcast_to(np.arange(1, H + 1), predicted.shape)
    use = predicted > 0                      # 0 means "not launched yet" or 25 December: no range needed
    p, h = predicted[use], horizon[use]
    rel = (actual[use] - p) / (p + 1)
    edges = np.unique(np.quantile(p, np.linspace(0, 1, n_bins + 1)[1:-1]))
    size, ahead = np.digitize(p, edges), np.digitize(h, HORIZON_BINS[1:-1], right=True)
    q = {name: np.array([[np.quantile(rel[(size == s) & (ahead == a)], lohi) for a in range(len(HORIZON_BINS) - 1)]
                         for s in range(len(edges) + 1)]) for name, lohi in LEVELS.items()}
    return {"edges": edges, "quantiles": q}


def apply_ranges(ranges, predicted, level: str) -> tuple[np.ndarray, np.ndarray]:
    horizon = np.broadcast_to(np.arange(1, H + 1), predicted.shape)
    q = ranges["quantiles"][level][np.digitize(predicted, ranges["edges"]),
                                   np.digitize(horizon, HORIZON_BINS[1:-1], right=True)]
    lo, hi = (np.clip(predicted + q[..., j] * (predicted + 1), 0, None) for j in (0, 1))
    return np.where(predicted > 0, lo, 0.0), np.where(predicted > 0, hi, 0.0)


def range_report(ranges, actual, predicted) -> dict:
    use = predicted > 0
    out = {}
    for level in LEVELS:
        lo, hi = apply_ranges(ranges, predicted, level)
        inside = (actual >= lo) & (actual <= hi)
        out[level] = {"coverage_%": round(float(inside[use].mean() * 100), 2),
                      "above_%": round(float((actual > hi)[use].mean() * 100), 2),
                      "below_%": round(float((actual < lo)[use].mean() * 100), 2),
                      "mean_width_over_mean_sales": round(float((hi - lo)[use].mean() / actual[use].mean()), 3),
                      "coverage_by_days_ahead_%": {
                          f"{a + 1}-{b}": round(float(inside[..., a:b][use[..., a:b]].mean() * 100), 2)
                          for a, b in zip(HORIZON_BINS[:-1], HORIZON_BINS[1:])}}
    return out


# ----------------------------------------------------------------------------- driver
def main() -> None:
    panel = rb.build_dense_panel()
    keys = panel[["store_nbr", "family_code"]].drop_duplicates().sort_values(["store_nbr", "family_code"])
    dates, sales, exog = rb.panel_to_arrays(panel)
    del panel
    assert (np.diff(pd.DatetimeIndex(dates)) == np.timedelta64(1, "D")).all(), "the panel must hold every calendar day"
    closed, launched = exog["is_closed"] == 1, np.cumsum(sales > 0, axis=1) > 0
    lag_hist, roll_hist = rb.histories(sales, closed, launched, exog["is_shut"] == 1)

    first = int(len(dates) * nm.TRAIN_SHARE)
    test_origins = list(range(first, len(dates) - H + 1, H))
    val_origins = [first - H * k for k in range(VAL_ORIGINS, 0, -1)]
    val_first = val_origins[0]
    print(f"Choice on {pd.Timestamp(dates[val_first]).date()} .. {pd.Timestamp(dates[first - 1]).date()}, "
          f"test from {pd.Timestamp(dates[first]).date()} ({len(test_origins)} forecasts)")

    # --- 1. choose on training days, with models that never saw those days ---------
    data = (sales, launched, lag_hist, roll_hist, exog)
    print("\nRecursive model without the last 96 training days...")
    rec_val = fit_early_stopping(recursive_training_rows(*data, range(28, val_first)),
                                 recursive_training_rows(*data, range(val_first, first)), rb.MODEL_FEATURES)
    print("\nDirect model without the last 96 training days...")
    dir_val = fit_early_stopping(direct_training_rows(*data, range(35, val_first - H + 1, ORIGIN_STEP)),
                                 direct_training_rows(*data, val_origins), DIRECT_FEATURES)

    def actuals(origins):
        return np.stack([sales[:, o:o + H] for o in origins])

    val = rolling_forecasts(rec_val, dir_val, dates, sales, exog, closed, launched, val_origins)
    val_table = score_table(actuals(val_origins), val)
    chosen = min(CANDIDATES, key=lambda k: wmape(actuals(val_origins), val[k]))
    print("\n--- Training days (used to choose) ---\n" + val_table.to_string(index=False))
    print("Chosen:", NAMES[chosen])
    val_table.to_csv(rb.REPORTS / "store_family_16day_selection.csv", index=False)

    # --- 2. final models and test scores -------------------------------------------
    print(f"\nDirect model on all training days ({dir_val.best_iteration} trees)...")
    X, y = direct_training_rows(*data, range(35, first - H + 1, ORIGIN_STEP))
    direct = lgb.train(PARAMS, lgb.Dataset(X, label=y, feature_name=DIRECT_FEATURES),
                       num_boost_round=dir_val.best_iteration)
    del X, y
    direct.save_model(str(rb.MODELS / "lgbm_direct16.txt"))
    with open(rb.MODELS / "lgbm_model.pkl", "rb") as fh:
        shipped = pickle.load(fh)

    test, actual = rolling_forecasts(shipped, direct, dates, sales, exog, closed, launched, test_origins), actuals(test_origins)
    table = score_table(actual, test)
    table.to_csv(rb.REPORTS / "store_family_16day_benchmark.csv", index=False)
    print("\n--- Test year, per store and family ---\n" + table.to_string(index=False))

    by_origin = {k: np.abs(test[k] - actual).mean(axis=(1, 2)) for k in CANDIDATES}
    versus = {k: {"better_forecasts": int((by_origin[k] < by_origin["recursive"]).sum()),
                  "p": round(float(ttest_1samp(by_origin[k] - by_origin["recursive"], 0).pvalue), 4)}
              for k in CANDIDATES if k != "recursive"}
    print("\nAgainst the shipped model:", versus)

    # LightGBM's national error must repeat the published one. The baselines may differ a little: here they are
    # built per series, where shut stores and launches are known, and the published ones use the national total.
    published = pd.read_csv(rb.REPORTS / "rolling_16day_benchmark.csv").set_index("Model")["MAE"]
    ours = table.set_index("Model")["National_MAE"]
    check = {n: (round(float(ours[n]), 2), float(published[p])) for n, p in
             {NAMES["recursive"]: "LightGBM (bottom-up, recursive)", NAMES["weekday_average"]: "4-week weekday average",
              NAMES["last_week"]: "Seasonal naive"}.items()}
    print("\nNational MAE here vs published:", check)

    stores = pd.read_csv(rb.DATA / "stores.csv").set_index("store_nbr")["type"]
    families = sorted(pd.read_csv(rb.DATA / "train.csv", usecols=["family"])["family"].unique())
    groups = {"family": keys["family_code"].map(dict(enumerate(families))).to_numpy(),
              "store_type": keys["store_nbr"].map(stores).to_numpy(), "days_ahead": np.arange(1, H + 1)}
    parts = breakdown(actual, test, groups)
    parts.to_csv(rb.REPORTS / "store_family_16day_breakdown.csv", index=False)
    print("\n" + parts.to_string(index=False))

    # --- 3. prediction ranges, learned on the training days --------------------------
    ranges = {k: fit_ranges(actuals(val_origins), val[k]) for k in CANDIDATES}
    coverage = {k: range_report(ranges[k], actual, test[k]) for k in CANDIDATES}
    print("\nRanges on the test year:", json.dumps(coverage, indent=2))

    # --- 4. one forecast of the whole test period (M65) ------------------------------
    long = chained_direct(direct, dates, sales, exog, closed, launched, first)
    national, total = sales[:, first:].sum(axis=0), long.sum(axis=0)
    # --- 5. what a supplied reopening date is worth (M92) ----------------------------
    shut = exog["is_shut"] == 1
    reopen = {}
    for j, o in enumerate(test_origins):
        for s in np.unique(keys["store_nbr"].to_numpy()[rb.long_shut(closed, shut, o)]):
            m = keys["store_nbr"].to_numpy() == s
            if sales[m, o:o + H].sum() == 0:
                continue  # it stayed shut
            mask = np.zeros(len(dates), dtype=bool)
            mask[o:o + H] = True
            told = rb.forecast_series(shipped, dates, sales, exog, mask, recursive=True, known_openings=True).to_numpy()
            reopen[f"store {s}, 16 days from {pd.Timestamp(dates[o]).date()}"] = {
                "sold": round(float(actual[j][m].sum())), "forecast": round(float(test["recursive"][j][m].sum())),
                "forecast_with_reopening_date": round(float(told[m].sum()))}
    print("\nStores that reopened during a forecast:", json.dumps(reopen, indent=2))

    long_scores = {"days": len(national), "direct_chained_national_MAE": round(float(np.abs(total - national).mean()), 2),
                   "direct_chained_national_WMAPE": round(wmape(national, total), 4)}
    print("\nOne long forecast:", long_scores)

    (rb.REPORTS / "store_family_16day.json").write_text(json.dumps({
        "chosen_on_training_days": chosen, "validation_start": str(pd.Timestamp(dates[val_first]).date()),
        "test_start": str(pd.Timestamp(dates[first]).date()), "forecasts": len(test_origins),
        "trees": {"recursive_validation": rec_val.best_iteration, "direct": dir_val.best_iteration},
        "national_check": {k: {"here": a, "published": b} for k, (a, b) in check.items()},
        "against_shipped_on_test": versus, "ranges_on_test": coverage,
        "ranges_of_shipped_model": {"size_edges": ranges["recursive"]["edges"].round(4).tolist(), "horizon_bins": HORIZON_BINS,
                   "relative_error_quantiles": {k: v.round(4).tolist() for k, v in ranges["recursive"]["quantiles"].items()}},
        "long_forecast": long_scores, "reopened_stores": reopen}, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
