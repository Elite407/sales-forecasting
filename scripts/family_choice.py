"""LightGBM or the 4-week weekday average? One choice per product family, made on training days. (M89)

On the test year, the simple average beat LightGBM for PRODUCE, 15% of all sales. Picking PRODUCE by hand would use
the test year to choose. So the rule below was fixed before any result was seen:

* The options for each family are LightGBM (the shipped, recursive forecast) and the 4-week weekday average.
* The option with the lower total error wins, over the 21 forecasts in the last 336 TRAINING days. These are the
  same days on which national_models.py chose the SARIMA and Prophet settings.
* The LightGBM used for the choice is trained only on the days before those 336. Its number of trees comes from the
  90 days before them, as in notebook 07.
* The test year is scored once, with the shipped model and the fixed choice.

    python scripts/family_choice.py     # needs data/clean_merged.csv; run it on Colab
"""
from __future__ import annotations

import json
import pickle

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.stats import ttest_1samp

import national_models as nm
import rebuild_benchmark as rb
import store_level_benchmark as sb

H = nm.HORIZON
OPTIONS = {"lightgbm": "LightGBM", "weekday_average": "4-week weekday average"}
NAMES = {"per_family": "Choice per family", "lightgbm": sb.NAMES["recursive"],
         "weekday_average": sb.NAMES["weekday_average"], "last_week": sb.NAMES["last_week"]}


def forecasts(model, dates, sales, exog, closed, origins) -> dict[str, np.ndarray]:
    """name -> forecasts of shape (origins, series, 16 days)."""
    out = {"lightgbm": [], "weekday_average": [], "last_week": []}
    launched, shut = np.cumsum(sales > 0, axis=1) > 0, exog["is_shut"] == 1
    hist = rb.histories(sales, closed, launched, shut)
    for o in origins:
        mask = np.zeros(len(dates), dtype=bool)
        mask[o:o + H] = True
        out["lightgbm"].append(rb.forecast_series(model, dates, sales, exog, mask, recursive=True).to_numpy())
        for k, p in sb.baseline_forecasts(*hist, sb.active(closed, launched, shut, o), dates, o).items():
            out[k].append(p)
    return {k: np.stack(v) for k, v in out.items()}


def errors_by_family(actual, predicted, family) -> pd.DataFrame:
    """WMAPE of each option per family, and in how many of the forecasts the average was better."""
    rows = {}
    for f in np.unique(family):
        m = family == f
        a = actual[:, m]
        total = {k: np.abs(predicted[k][:, m] - a).sum(axis=(1, 2)) for k in OPTIONS}
        rows[int(f)] = {**{f"{k}_WMAPE": total[k].sum() / a.sum() * 100 if a.sum() else np.nan for k in OPTIONS},
                        "average_better_in": int((total["weekday_average"] < total["lightgbm"]).sum())}
    return pd.DataFrame.from_dict(rows, orient="index")


def choose(errors: pd.DataFrame) -> dict[int, str]:
    """The option with the lower error. LightGBM stays when there is no difference or nothing was sold."""
    return {int(f): "weekday_average" if r["weekday_average_WMAPE"] < r["lightgbm_WMAPE"] else "lightgbm"
            for f, r in errors.iterrows()}


def apply_choice(choice: dict[int, str], predicted, family) -> np.ndarray:
    use_average = np.array([choice[int(f)] == "weekday_average" for f in family])
    return np.where(use_average[None, :, None], predicted["weekday_average"], predicted["lightgbm"])


def fit_before(end: int, sales, launched, lag_hist, roll_hist, exog) -> lgb.Booster:
    """Notebook 07's training on the days before `end`: early stopping on the last 90 days, then a refit on all."""
    data = (sales, launched, lag_hist, roll_hist, exog)
    early, late = (sb.recursive_training_rows(*data, days) for days in (range(28, end - 90), range(end - 90, end)))
    trees = sb.fit_early_stopping(early, late, rb.MODEL_FEATURES).best_iteration
    print(f"Refit on all {end} days with {trees} trees")
    X, y = np.vstack([early[0], late[0]]), np.concatenate([early[1], late[1]])
    return lgb.train(sb.PARAMS, lgb.Dataset(X, label=y, feature_name=rb.MODEL_FEATURES), num_boost_round=trees)


def main() -> None:
    panel = rb.build_dense_panel()
    keys = panel[["store_nbr", "family_code"]].drop_duplicates().sort_values(["store_nbr", "family_code"])
    family = keys["family_code"].to_numpy()
    dates, sales, exog = rb.panel_to_arrays(panel)
    del panel
    assert (np.diff(pd.DatetimeIndex(dates)) == np.timedelta64(1, "D")).all(), "the panel must hold every calendar day"
    closed, launched = exog["is_closed"] == 1, np.cumsum(sales > 0, axis=1) > 0
    lag_hist, roll_hist = rb.histories(sales, closed, launched, exog["is_shut"] == 1)
    names = dict(enumerate(sorted(pd.read_csv(rb.DATA / "train.csv", usecols=["family"])["family"].unique())))

    def actuals(origins):
        return np.stack([sales[:, o:o + H] for o in origins])

    # --- 1. choose, on training days only -------------------------------------------
    first = int(len(dates) * nm.TRAIN_SHARE)
    start = first - nm.N_ORIGINS * H
    chosen_on = list(range(start, first, H))
    print(f"Choice on {pd.Timestamp(dates[start]).date()} .. {pd.Timestamp(dates[first - 1]).date()} ({len(chosen_on)} forecasts)")
    train = forecasts(fit_before(start, sales, launched, lag_hist, roll_hist, exog), dates, sales, exog, closed, chosen_on)
    train_errors = errors_by_family(actuals(chosen_on), train, family)
    choice = choose(train_errors)
    print("4-week average chosen for:", [names[f] for f, c in choice.items() if c == "weekday_average"])
    train["per_family"] = apply_choice(choice, train, family)
    print("\n--- Training days ---\n" + sb.score_table(actuals(chosen_on), train, NAMES).to_string(index=False))

    # --- 2. one score on the test year -----------------------------------------------
    test_origins = list(range(first, len(dates) - H + 1, H))
    with open(rb.MODELS / "lgbm_model.pkl", "rb") as fh:
        shipped = pickle.load(fh)
    actual, test = actuals(test_origins), forecasts(shipped, dates, sales, exog, closed, test_origins)
    test["per_family"] = apply_choice(choice, test, family)
    table = sb.score_table(actual, test, NAMES)
    print("\n--- Test year ---\n" + table.to_string(index=False))

    def against_shipped(a, p, axis_sum):
        """Paired test over the forecasts: the choice per family against LightGBM for everything."""
        err = {k: np.abs((p[k] - a).sum(axis=1) if axis_sum else p[k] - a).reshape(len(a), -1).mean(axis=1)
               for k in ("per_family", "lightgbm")}
        diff = err["per_family"] - err["lightgbm"]
        return {"better_forecasts": int((diff < 0).sum()), "of": len(diff),
                "p": round(float(ttest_1samp(diff, 0).pvalue), 4) if diff.any() else None}

    versus = {"per_store_and_family": against_shipped(actual, test, False), "national": against_shipped(actual, test, True)}
    print("\nAgainst the shipped model on the test year:", versus)

    per_family = train_errors.add_prefix("train_").join(errors_by_family(actual, test, family).add_prefix("test_"))
    per_family.insert(0, "family", [names[f] for f in per_family.index])
    per_family.insert(1, "choice", [OPTIONS[choice[f]] for f in per_family.index])
    per_family["share_of_test_sales_%"] = [actual[:, family == f].sum() / actual.sum() * 100 for f in per_family.index]
    print("\n" + per_family.round(3).to_string(index=False))

    table.to_csv(rb.REPORTS / "family_choice_benchmark.csv", index=False)
    per_family.round(4).to_csv(rb.REPORTS / "family_choice_by_family.csv", index=False)
    (rb.REPORTS / "family_choice.json").write_text(json.dumps({
        "chosen_on": [str(pd.Timestamp(dates[start]).date()), str(pd.Timestamp(dates[first - 1]).date())],
        "test_start": str(pd.Timestamp(dates[first]).date()), "forecasts": len(test_origins),
        "against_shipped_on_test": versus,
        "choice": {names[f]: c for f, c in choice.items()}}, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
