"""
Rebuild the canonical model benchmark on ONE identical national test window.

Why this script exists
----------------------
The original benchmark compared models that did not see the same problem:

1. **Information asymmetry.** LightGBM was scored with `sales_lag_1` / `rolling_mean_7`
   computed from *observed* sales, i.e. one-step-ahead forecasting with ground truth
   re-fed every day. ARIMA/SARIMA/Prophet produced a single 338-step forecast with no
   feedback. Lower error for LightGBM was partly a consequence of a richer information
   set, not only a better model.
2. **Different test windows.** `data/feature_store.csv` was a 249-date random sample of
   the dense panel, so the LightGBM test split covered ~50 scattered dates spread over a
   year. The classical models used 338 *consecutive* national days.
3. **No naive baseline.** Neither a naive nor a seasonal-naive forecast was reported, so
   there was no way to tell whether any model beat "assume last week repeats".
4. **No scale-free metric.** MAPE/SMAPE are unstable on retail data containing zeros.

This script fixes all four, and scores every model on the horizon the business needs:

- **Headline:** 21 rolling 16-day forecasts over the test window. Every model sees real sales up to the day
  before each forecast starts and nothing after it. Oil prices are frozen at their last known value.
- **Second table:** one day ahead, and one 338-day forecast from a single origin, on the same test days.

Outputs
-------
- `reports/rolling_16day_benchmark.csv`: the headline table
- `reports/model_comparison_table.csv` : one-day-ahead and 338-day results
- `reports/lgbm_rolling16.csv`         : LightGBM's national rolling forecasts
- `reports/seasonal_naive_rolling16.csv`, `reports/weekday_average_rolling16.csv`: the same for the two baselines
- `reports/benchmark_metrics.json`     : all numbers plus run metadata

Run from the repo root:  python scripts/rebuild_benchmark.py
Only the headline table, from the saved forecasts (seconds):  python scripts/rebuild_benchmark.py --headline
"""

from __future__ import annotations

import json
import pickle
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import ttest_1samp

sys.path.insert(0, str(Path(__file__).resolve().parent))
import national_models as nm

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
REPORTS = ROOT / "reports"
MODELS = ROOT / "models"

SEASONAL_PERIOD = 7
LONG_SHUT = 7                       # a store shut for this many days in a row is expected to stay shut (M92)
PROMO_START = "2014-04-01"          # first day with any promotion in the data (M96)
DATA_RULES = REPORTS / "data_rules.json"

MODEL_FEATURES = [
    "day_of_week", "month", "day_of_month", "is_weekend",
    "is_month_start", "is_month_end", "is_payday", "is_day_after_payday", "days_since_payday",
    "month_sin", "month_cos", "dow_sin", "dow_cos",
    "sales_lag_1", "sales_lag_7", "sales_lag_14", "sales_lag_28",
    "rolling_mean_7", "rolling_mean_28", "rolling_std_7", "rolling_std_28",
    "expanding_mean_sales", "dcoilwtico", "onpromotion",
    "promo_lag_1", "promo_lag_7", "promo_rolling_mean_7",
    "is_holiday", "is_event", "is_closed", "is_earthquake_period",
]

# Sales-derived features must be recomputed from the (possibly predicted) history.
# Calendar and promotions are known in advance and may be used as-is. Oil prices are not: a multi-step
# forecast keeps the last price known when it was made (see forecast_national).
SALES_DERIVED = {
    "sales_lag_1", "sales_lag_7", "sales_lag_14", "sales_lag_28",
    "rolling_mean_7", "rolling_mean_28", "rolling_std_7", "rolling_std_28",
    "expanding_mean_sales",
}


# --------------------------------------------------------------------------- metrics
def compute_metrics(actual: np.ndarray, predicted: np.ndarray, mase_denominator: float) -> dict:
    """MAE, RMSE, MAPE, SMAPE, WMAPE, MASE for one national forecast."""
    actual = np.asarray(actual, dtype=float)
    predicted = np.asarray(predicted, dtype=float)
    err = actual - predicted
    abs_err = np.abs(err)

    nonzero = actual != 0
    mape = float(np.mean(np.abs(err[nonzero] / actual[nonzero])) * 100) if nonzero.any() else float("nan")

    denom = np.abs(actual) + np.abs(predicted)
    smape_terms = np.where(denom == 0, 0.0, 2.0 * abs_err / np.where(denom == 0, 1.0, denom))

    return {
        "MAE": float(np.mean(abs_err)),
        "RMSE": float(np.sqrt(np.mean(err ** 2))),
        "MAPE": mape,
        "SMAPE": float(np.mean(smape_terms) * 100),
        "WMAPE": float(abs_err.sum() / np.abs(actual).sum() * 100),
        "MASE": float(np.mean(abs_err) / mase_denominator),
    }


def seasonal_naive_mae_in_sample(train_series: np.ndarray, m: int = SEASONAL_PERIOD) -> float:
    """MASE denominator: in-sample MAE of the seasonal naive forecast on TRAIN only."""
    train_series = np.asarray(train_series, dtype=float)
    if len(train_series) <= m:
        raise ValueError("training series too short for the seasonal period")
    return float(np.mean(np.abs(train_series[m:] - train_series[:-m])))


# ----------------------------------------------------------------------- dense panel
def promo_missing() -> bool:
    """Are promotions before April 2014 "unknown" instead of 0? Decided on training days by scripts/check_data_rules.py."""
    return bool(json.loads(DATA_RULES.read_text(encoding="utf-8"))["promo_missing_before_start"]) if DATA_RULES.exists() else False


def build_dense_panel(unknown_promos: bool | None = None) -> pd.DataFrame:
    """Load the dense daily panel and rebuild every non-sales-derived feature.

    Feature definitions replicate notebooks/03_feature_engineering.ipynb exactly.
    """
    print("Loading dense panel (data/clean_merged.csv)...")
    wanted = {"date", "store_nbr", "family", "sales", "onpromotion",
              "dcoilwtico", "is_holiday", "is_event", "is_closed", "is_shut"}
    df = pd.read_csv(
        DATA / "clean_merged.csv",
        parse_dates=["date"],
        usecols=lambda c: c in wanted,
    )
    if wanted - set(df.columns):
        raise ValueError(f"clean_merged.csv is out of date, run notebook 01 first: missing {wanted - set(df.columns)}")

    fams = sorted(df["family"].unique())
    df["family_code"] = df["family"].map({f: i for i, f in enumerate(fams)})
    df = df.sort_values(["store_nbr", "family_code", "date"]).reset_index(drop=True)

    # Calendar / cyclical
    df["day_of_week"] = df["date"].dt.dayofweek
    df["day_of_month"] = df["date"].dt.day
    df["month"] = df["date"].dt.month
    df["is_weekend"] = df["day_of_week"].isin([5, 6]).astype(int)
    df["is_month_start"] = df["date"].dt.is_month_start.astype(int)
    df["is_month_end"] = df["date"].dt.is_month_end.astype(int)
    # Quincena paydays: the 15th and the last calendar day of the month; the real
    # lift is the day after (16th / 1st). days_since_payday is 0 on both paydays.
    df["is_payday"] = ((df["day_of_month"] == 15) | (df["is_month_end"] == 1)).astype(int)
    df["is_day_after_payday"] = ((df["day_of_month"] == 16) |
                                 (df["date"].dt.is_month_start)).astype(int)
    df["days_since_payday"] = np.where(
        df["is_month_end"] == 1, 0,
        np.where(df["day_of_month"] >= 15, df["day_of_month"] - 15, df["day_of_month"])).astype(int)
    # Pedernales earthquake aftermath (demand shock, separate from holidays).
    df["is_earthquake_period"] = (
        (df["date"] >= "2016-04-16") & (df["date"] <= "2016-05-15")).astype(int)
    df["month_sin"] = np.sin(2 * np.pi * df["month"] / 12)
    df["month_cos"] = np.cos(2 * np.pi * df["month"] / 12)
    df["dow_sin"] = np.sin(2 * np.pi * df["day_of_week"] / 7)
    df["dow_cos"] = np.cos(2 * np.pi * df["day_of_week"] / 7)

    # Promotional features (shift(1) first, exactly as in notebook 03)
    if promo_missing() if unknown_promos is None else unknown_promos:
        df["onpromotion"] = df["onpromotion"].where(df["date"] >= PROMO_START)
    grp = [df["store_nbr"], df["family_code"]]
    promo_shifted = df.groupby(["store_nbr", "family_code"])["onpromotion"].shift(1)
    df["promo_lag_1"] = promo_shifted
    df["promo_lag_7"] = df.groupby(["store_nbr", "family_code"])["onpromotion"].shift(7)
    df["promo_rolling_mean_7"] = (
        promo_shifted.groupby(grp).rolling(7, min_periods=1).mean().reset_index(level=[0, 1], drop=True)
    )

    # Forward-fill only (no interpolation): the last known price is what a forecaster
    # has; interpolation would peek at the next trading day (M9). bfill only seeds the
    # single leading gap with the first known price.
    # The newest price a forecaster has is the previous day's (M31).
    prices = df.drop_duplicates("date").set_index("date")["dcoilwtico"].sort_index().ffill().bfill()
    df["dcoilwtico"] = df["date"].map(prices.shift(1).bfill())
    return df


def panel_to_arrays(df: pd.DataFrame) -> tuple:
    """Reshape the long panel into (n_series, n_dates) arrays for fast recursive rollout."""
    dates = np.array(sorted(df["date"].unique()))
    series_keys = df[["store_nbr", "family_code"]].drop_duplicates().sort_values(
        ["store_nbr", "family_code"]
    ).reset_index(drop=True)
    n_series, n_dates = len(series_keys), len(dates)
    print(f"Panel: {n_series} series x {n_dates} dates")

    date_idx = {d: i for i, d in enumerate(dates)}
    key_idx = {(s, f): i for i, (s, f) in enumerate(zip(series_keys["store_nbr"], series_keys["family_code"]))}

    rows = df["date"].map(date_idx).to_numpy()
    cols = df.set_index(["store_nbr", "family_code"]).index.map(key_idx).to_numpy()

    def to_grid(col: str) -> np.ndarray:
        grid = np.full((n_series, n_dates), np.nan, dtype=np.float64 if col == "sales" else np.float32)
        grid[cols, rows] = df[col].to_numpy()
        return grid

    sales = to_grid("sales")
    exog = {c: to_grid(c) for c in MODEL_FEATURES if c not in SALES_DERIVED}
    exog["is_shut"] = to_grid("is_shut")  # not a model input: it only cleans the sales history

    if np.isnan(sales).any():
        raise ValueError("panel is not dense: missing (series, date) sales cells")
    return dates, sales, exog


def replace_closed_days(hist: np.ndarray, closed: np.ndarray, days) -> None:
    """In the lag history, a closed day gets the value of the same weekday one week earlier (M62).

    A closure zero is not low demand. Go through `days` in order: 1 January looks back at 25 December.
    """
    for i in days:
        if i >= 7:
            week_ago = hist[:, i - 7]
            hist[:, i] = np.where(closed[:, i] & ~np.isnan(week_ago) & ~np.isnan(hist[:, i]), week_ago, hist[:, i])


def histories(sales: np.ndarray, closed: np.ndarray, launched: np.ndarray, shut: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The sales histories behind the lags and behind the rolling windows, exactly as in notebook 03.

    Both are NaN before a series' first sale. On a day the whole store was shut (M92), both hold the same weekday
    one week earlier, so a reopened store starts from its last normal weeks. National closure days get the same
    value in the lags, and are left out of the windows.
    """
    lag_hist = np.where(launched, sales, np.nan)
    replace_closed_days(lag_hist, closed | shut, range(lag_hist.shape[1]))
    return lag_hist, np.where(closed & ~shut, np.nan, lag_hist)


def long_shut(closed: np.ndarray, shut: np.ndarray, i: int) -> np.ndarray:
    """Stores shut on every one of the LONG_SHUT days before day `i`: forecast as 0 until they sell again."""
    return (closed | shut)[:, i - LONG_SHUT:i].all(axis=1)


def _nan_mean_std(window: np.ndarray) -> tuple:
    """Row-wise mean and ddof=1 std ignoring NaN (pandas rolling, min_periods=1)."""
    ok = ~np.isnan(window)
    n = ok.sum(axis=1)
    filled = np.where(ok, window, 0.0)
    with np.errstate(invalid="ignore", divide="ignore"):
        mean = np.where(n > 0, filled.sum(axis=1) / n, np.nan)
        sq = np.where(ok, (filled - mean[:, None]) ** 2, 0.0).sum(axis=1)
        std = np.where(n > 1, np.sqrt(sq / (n - 1)), np.nan)
    return mean, std


def sales_features_at(lag_hist: np.ndarray, roll_hist: np.ndarray, i: int,
                      run_sum: np.ndarray, run_n: np.ndarray) -> dict:
    """Sales-derived features for date index `i`, using only history strictly before `i`.

    Mirrors notebook 03. `lag_hist` and `roll_hist` come from `histories`, so no structural zero enters them.
    """
    with np.errstate(invalid="ignore", divide="ignore"):
        expanding = np.where(run_n > 0, run_sum / run_n, np.nan)
    feats = {f"sales_lag_{k}": lag_hist[:, i - k] for k in (1, 7, 14, 28)}
    feats["expanding_mean_sales"] = expanding
    for w in (7, 28):
        feats[f"rolling_mean_{w}"], feats[f"rolling_std_{w}"] = _nan_mean_std(roll_hist[:, i - w:i])
    return feats


def forecast_series(
    model,
    dates: np.ndarray,
    sales: np.ndarray,
    exog: dict,
    test_mask: np.ndarray,
    recursive: bool,
    closed_lag: str = "week",
    known_openings: bool = False,
) -> pd.DataFrame:
    """Roll the model forward over the test window: one row per store x family series, one column per day.

    recursive=False -> one-step-ahead: true sales are re-fed as lags every day.
    recursive=True  -> genuine multi-step: the model's own predictions become its lags.
    closed_lag="zero" keeps the zeros of closed days in the lags (only for scripts/check_closed_day_lags.py).
    A series with no sale before day `i` is forecast as 0 (nothing is known about it yet), and so is a store that
    has been shut for LONG_SHUT days. When it reopens is not known at the origin. known_openings=True shows what
    changes if the business supplies those dates.
    """
    first = np.flatnonzero(test_mask)[0]
    closed, shut = exog["is_closed"] == 1, exog["is_shut"] == 1
    launched = np.cumsum(sales > 0, axis=1) > 0
    if recursive:
        if not known_openings:  # nobody knows at the origin which stores will be shut later
            shut = shut.copy()
            shut[:, first:] = long_shut(closed, shut, first)[:, None]
        # Launches after the forecast origin are unknown at the origin.
        launched[:, first:] = launched[:, [first - 1]]
        # So are oil prices: keep the last one known at the origin.
        oil = exog["dcoilwtico"].copy()
        oil[:, first:] = oil[:, [first]]
        exog = {**exog, "dcoilwtico": oil}
    last = np.flatnonzero(test_mask)[-1]

    lag_hist, roll_hist = histories(sales, closed, launched, shut)
    if closed_lag == "zero":
        lag_hist = np.where(launched, sales, np.nan)
    seen = roll_hist[:, :first]
    run_sum, run_n = np.nansum(seen, axis=1), (~np.isnan(seen)).sum(axis=1)

    out = {}
    for i in range(first, last + 1):
        feats = sales_features_at(lag_hist, roll_hist, i, run_sum, run_n)
        X = np.column_stack([
            feats[c] if c in SALES_DERIVED else exog[c][:, i] for c in MODEL_FEATURES
        ])
        preds = np.where(launched[:, i - 1], np.clip(model.predict(X), 0, None), 0.0)
        # After the origin `shut` holds only what is assumed or supplied; one day ahead, only the past is used.
        preds = np.where(shut[:, i] if recursive else long_shut(closed, shut, i), 0.0, preds)
        day = pd.Timestamp(dates[i])
        if (day.month, day.day) == (12, 25):
            preds = np.zeros_like(preds)  # every store is closed

        if test_mask[i]:
            out[pd.Timestamp(dates[i])] = preds
            if recursive:
                lag_hist[:, i] = np.where(launched[:, i], preds, np.nan)
                if closed_lag == "week":
                    replace_closed_days(lag_hist, closed | shut, [i])
                roll_hist[:, i] = np.where(closed[:, i] & ~shut[:, i], np.nan, lag_hist[:, i])

        run_sum = run_sum + np.nan_to_num(roll_hist[:, i])
        run_n = run_n + ~np.isnan(roll_hist[:, i])

    return pd.DataFrame(out)


def forecast_national(*args, **kwargs) -> pd.Series:
    """The national daily total of `forecast_series` (same arguments)."""
    return forecast_series(*args, **kwargs).sum(axis=0).sort_index()


# --------------------------------------------------------------------- headline table
def classical_names() -> dict[str, str]:
    choice = nm.load_choice()
    return {"arima": choice["arima"]["label"].rsplit(" ", 1)[0], "sarima": choice["sarima"]["label"].rsplit(" ", 1)[0],
            "prophet": "Prophet"}


def write_headline_table(lgbm: pd.DataFrame, names: dict, y: pd.Series, first: int) -> tuple[pd.DataFrame, float]:
    """Score every model's rolling 16-day forecasts, each compared with both simple baselines."""
    naive = nm.rolling_seasonal_naive(y, first)
    naive.to_csv(REPORTS / "seasonal_naive_rolling16.csv", index=False)
    average = nm.rolling_weekday_average(y, first, weeks=4)
    average.to_csv(REPORTS / "weekday_average_rolling16.csv", index=False)
    rolling = {
        "LightGBM (bottom-up, recursive)": lgbm,
        **{name: pd.read_csv(REPORTS / f"{kind}_rolling16.csv", parse_dates=["origin", "date"])
           for kind, name in names.items()},
        "4-week weekday average": average,
        "Seasonal naive": naive,
    }
    baselines = {"seasonal_naive": "Seasonal naive", "4_week_average": "4-week weekday average"}
    by_origin = {name: (f["predicted"] - f["actual"]).abs().groupby(f["origin"]).mean() for name, f in rolling.items()}
    rows = []
    for name, f in rolling.items():
        assert list(f["date"]) == list(lgbm["date"]) and np.allclose(f["actual"], lgbm["actual"], rtol=1e-4), name
        s = nm.score(f)
        row = {"Model": name, "MAE": round(s["MAE"], 2), "WMAPE": round(s["WMAPE"], 4), "Bias": round(s["bias"], 2)}
        for key, baseline in baselines.items():
            diff = by_origin[name] - by_origin[baseline]
            row[f"Beats_{key}"] = f"{int((diff < 0).sum())} of {len(diff)}" if name != baseline else ""
            row[f"p_vs_{key}"] = round(float(ttest_1samp(diff, 0).pvalue), 4) if name != baseline else np.nan
        rows.append({**row, "Interval_95_coverage": round(nm.coverage(f), 1) if "lower_ci" in f else np.nan,
                     "forecasts": len(by_origin[name]), "days_scored": len(f)})
    table = pd.DataFrame(rows).sort_values("MAE").reset_index(drop=True)
    table.to_csv(REPORTS / "rolling_16day_benchmark.csv", index=False)
    best, second = table["Model"].iloc[:2]
    p_top = float(ttest_1samp(by_origin[best] - by_origin[second], 0).pvalue)
    print(table.to_string(index=False))
    print(f"{best} vs {second}: paired t-test over {len(by_origin[best])} forecasts, p = {p_top:.3f}")
    return table, p_top


def headline_payload(table: pd.DataFrame, p_top: float) -> dict:
    return {"rolling_16_day": table.astype(object).where(table.notna(), None).to_dict(orient="records"),
            "rolling_top_two_p_value": round(p_top, 4)}


def one_step_classical(y: pd.Series, first: int) -> dict[str, pd.Series]:
    """ARIMA and SARIMA one day ahead, with real sales up to the day before, like LightGBM's one-day row (M91)."""
    out = {}
    for kind, name in classical_names().items():
        if kind != "prophet":  # Prophet does not use recent sales
            out[name] = nm.fit_chosen(kind, y.iloc[:first])[0].one_step(y.iloc[first:])
    return out


def headline_only() -> None:
    """Rebuild the headline table from the saved forecasts. Needs data/train.csv, but no model and no dense panel."""
    y = nm.load_national()
    lgbm = pd.read_csv(REPORTS / "lgbm_rolling16.csv", parse_dates=["origin", "date"])
    table, p_top = write_headline_table(lgbm, classical_names(), y, len(y) - len(nm.split(y)[1]))
    path = REPORTS / "benchmark_metrics.json"
    payload = json.loads(path.read_text(encoding="utf-8"))
    path.write_text(json.dumps({**payload, **headline_payload(table, p_top)}, indent=2), encoding="utf-8")


# ---------------------------------------------------------------------------- driver
def main() -> None:
    # --- 1. the shared test window, taken from the stored classical forecasts ----
    names = classical_names()
    classical = {name: pd.read_csv(REPORTS / f"{kind}_forecast.csv", parse_dates=["date"]).set_index("date").sort_index()
                 for kind, name in names.items()}

    reference = classical[names["sarima"]]
    window = reference.index
    print(f"Classical test window: {window.min().date()} .. {window.max().date()} ({len(window)} days)")

    # --- 2. dense panel + model ---------------------------------------------------
    panel = build_dense_panel()
    dates, sales, exog = panel_to_arrays(panel)

    with open(MODELS / "lgbm_model.pkl", "rb") as fh:
        model = pickle.load(fh)
    if model.feature_name() != MODEL_FEATURES:
        raise ValueError("lgbm_model.pkl was trained on a different feature list than MODEL_FEATURES")

    date_index = pd.DatetimeIndex(dates)
    test_mask = date_index.isin(window)
    shared = date_index[test_mask]
    print(f"Shared scoring window: {len(shared)} days present in BOTH the panel and the forecasts")
    if len(shared) < len(window):
        missing = sorted(set(window) - set(shared))
        print(f"  ({len(missing)} classical date(s) absent from the panel, e.g. "
              f"{[str(d.date()) for d in missing[:3]]} - store-closure days; excluded from all models)")

    # --- 3. national actuals + MASE denominator -----------------------------------
    national = pd.Series(sales.sum(axis=0), index=date_index).sort_index()
    actual = national.loc[shared]

    # Cross-check the panel against the actuals the classical notebooks recorded.
    drift = float((actual - reference["actual"].reindex(shared)).abs().max())
    print(f"Max |panel actual - stored actual|: {drift:,.2f}")

    train_national = national.loc[national.index < shared.min()]
    mase_denom = seasonal_naive_mae_in_sample(train_national.to_numpy())
    print(f"MASE denominator (in-sample seasonal-naive MAE, m=7): {mase_denom:,.2f}")

    results: dict[str, dict] = {}
    notes: dict[str, str] = {}

    # --- 4. naive baselines -------------------------------------------------------
    results["Naive (one-step, y[t-1])"] = compute_metrics(
        actual.to_numpy(), national.shift(1).loc[shared].to_numpy(), mase_denom)
    notes["Naive (one-step, y[t-1])"] = "Repeats yesterday. One-step information set."

    y = nm.load_national()
    first = len(y) - len(nm.split(y)[1])
    results["Seasonal Naive (one-step, y[t-7])"] = compute_metrics(
        actual.to_numpy(), nm.one_step_seasonal_naive(y, first).loc[shared].to_numpy(), mase_denom)
    notes["Seasonal Naive (one-step, y[t-7])"] = (
        "Repeats the same weekday last week (a closed day is replaced by the week before).")

    results["4-week weekday average (one-step)"] = compute_metrics(
        actual.to_numpy(), nm.one_step_weekday_average(y, first).loc[shared].to_numpy(), mase_denom)
    notes["4-week weekday average (one-step)"] = "Mean of the same weekday in the last four weeks, closed days left out."

    for name, p in one_step_classical(y, first).items():
        results[f"{name} (one-step)"] = compute_metrics(actual.to_numpy(), p.loc[shared].to_numpy(), mase_denom)
        notes[f"{name} (one-step)"] = "National daily series. Sees true sales up to t-1, like the LightGBM one-step row."

    # Frozen-origin seasonal naive: the honest multi-step baseline. From a single origin,
    # repeat the last observed week forward over the whole horizon with no new data.
    origin = national.loc[national.index < shared.min()].tail(SEASONAL_PERIOD).to_numpy()
    horizon = np.arange(len(shared))
    frozen = np.where((shared.month == 12) & (shared.day == 25), 0.0, origin[horizon % SEASONAL_PERIOD])
    results["Seasonal Naive (multi-step, frozen origin)"] = compute_metrics(
        actual.to_numpy(), frozen, mase_denom)
    notes["Seasonal Naive (multi-step, frozen origin)"] = (
        "Last observed week tiled across the horizon. Same information set as ARIMA/SARIMA/Prophet.")

    # --- 5. classical models ------------------------------------------------------
    for name, f in classical.items():
        results[name] = compute_metrics(
            actual.to_numpy(), f["predicted"].reindex(shared).to_numpy(), mase_denom)
        notes[name] = f"National daily series. Single {len(window)}-step forecast, no feedback."

    # --- 6. LightGBM, both information sets ---------------------------------------
    print("\nLightGBM one-step-ahead (observed lags re-fed daily)...")
    one_step = forecast_national(model, dates, sales, exog, test_mask, recursive=False)
    results["LightGBM [National] - one-step"] = compute_metrics(
        actual.to_numpy(), one_step.loc[shared].to_numpy(), mase_denom)
    notes["LightGBM [National] - one-step"] = (
        "Bottom-up sum of 1,782 store x family forecasts. Sees true sales up to t-1: "
        "compare it only with the other one-step rows.")

    print(f"LightGBM recursive {len(shared)}-step (own predictions fed back)...")
    recursive = forecast_national(model, dates, sales, exog, test_mask, recursive=True)
    results["LightGBM [National] - recursive multi-step"] = compute_metrics(
        actual.to_numpy(), recursive.loc[shared].to_numpy(), mase_denom)
    notes["LightGBM [National] - recursive multi-step"] = (
        "Bottom-up sum, lags rebuilt from the model's own predictions. "
        "Same information set as the classical rows: THIS is the apples-to-apples comparison.")

    # --- 6b. error vs forecast horizon --------------------------------------------
    # A 337-step recursive forecast is an extreme horizon. Operationally the model is
    # used for daily replenishment over days-to-weeks, so measure how error grows with h.
    print("\nHorizon sweep (recursive rollout from a late origin)...")
    horizon_rows = []
    for h in (7, 14, 16, 28, 56):
        h_mask = np.zeros(len(date_index), dtype=bool)
        h_mask[-h:] = True
        h_dates = date_index[h_mask]
        h_actual = national.loc[h_dates].to_numpy()

        h_one = forecast_national(model, dates, sales, exog, h_mask, recursive=False)
        h_rec = forecast_national(model, dates, sales, exog, h_mask, recursive=True)

        origin_week = national.loc[national.index < h_dates.min()].tail(SEASONAL_PERIOD).to_numpy()
        h_naive = origin_week[np.arange(h) % SEASONAL_PERIOD]

        horizon_rows.append({
            "horizon_days": h,
            "window_start": str(h_dates.min().date()),
            "window_end": str(h_dates.max().date()),
            "lgbm_one_step_MAE": round(float(np.mean(np.abs(h_actual - h_one.to_numpy()))), 2),
            "lgbm_recursive_MAE": round(float(np.mean(np.abs(h_actual - h_rec.to_numpy()))), 2),
            "seasonal_naive_frozen_MAE": round(float(np.mean(np.abs(h_actual - h_naive))), 2),
        })
        print(f"  h={h:3d}: one-step {horizon_rows[-1]['lgbm_one_step_MAE']:>12,.0f} | "
              f"recursive {horizon_rows[-1]['lgbm_recursive_MAE']:>12,.0f} | "
              f"seas-naive {horizon_rows[-1]['seasonal_naive_frozen_MAE']:>12,.0f}")

    horizon_df = pd.DataFrame(horizon_rows)
    horizon_df["recursive_penalty_x"] = (
        horizon_df["lgbm_recursive_MAE"] / horizon_df["lgbm_one_step_MAE"]).round(3)
    horizon_df["beats_seasonal_naive"] = (
        horizon_df["lgbm_recursive_MAE"] < horizon_df["seasonal_naive_frozen_MAE"])
    horizon_df.to_csv(REPORTS / "horizon_benchmark.csv", index=False)

    # --- 6c. HEADLINE: rolling 16-day forecasts, every model --------------------------------
    print("\nRolling 16-day forecasts (LightGBM recursive, oil frozen at each origin)...")
    y = nm.load_national()
    first = len(y) - len(nm.split(y)[1])
    actual_by_date = national.reindex(y.index)
    blocks = []
    for o in nm.rolling_origins(y, first):
        mask = date_index.isin(y.index[o:o + nm.HORIZON])
        fc = forecast_national(model, dates, sales, exog, mask, recursive=True)
        blocks.append(nm._block(actual_by_date, o, fc.to_numpy()))
    lgbm = pd.concat(blocks, ignore_index=True)
    lgbm.to_csv(REPORTS / "lgbm_rolling16.csv", index=False)
    rolling_table, p_top = write_headline_table(lgbm, names, y, first)

    # --- 7. write the canonical table ---------------------------------------------
    table = pd.DataFrame(results).T
    table.index.name = "Model"
    table = table[["MAE", "RMSE", "MAPE", "SMAPE", "WMAPE", "MASE"]].round(4)
    table["N_test_days"] = len(shared)
    table["Notes"] = [notes[m] for m in table.index]
    table = table.sort_values("MAE")
    table.to_csv(REPORTS / "model_comparison_table.csv")

    payload = {
        "generated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "test_window": {"start": str(shared.min().date()), "end": str(shared.max().date()),
                        "n_days": len(shared)},
        "mase_denominator_in_sample_seasonal_naive_mae": round(mase_denom, 4),
        "panel_vs_stored_actual_max_abs_diff": round(drift, 4),
        "metrics": {m: {k: round(v, 4) for k, v in vals.items()} for m, vals in results.items()},
        "horizon_sweep": horizon_rows,
        **headline_payload(rolling_table, p_top),
        "notes": notes,
    }
    (REPORTS / "benchmark_metrics.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")

    print("\n" + "=" * 100)
    print(f"CANONICAL BENCHMARK  |  {len(shared)} national daily test days  "
          f"({shared.min().date()} .. {shared.max().date()})")
    print("=" * 100)
    print(table[["MAE", "RMSE", "MAPE", "SMAPE", "WMAPE", "MASE"]].to_string())
    print("\nMASE < 1 beats the seasonal naive's error on the TRAINING years. To compare on the test window, use the MAE column.")
    print("\n--- Error vs forecast horizon ---")
    print(horizon_df.to_string(index=False))
    print("\nWrote reports/model_comparison_table.csv, reports/horizon_benchmark.csv "
          "and reports/benchmark_metrics.json")


if __name__ == "__main__":
    headline_only() if "--headline" in sys.argv[1:] else main()
