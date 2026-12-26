import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import family_choice as fc
import rebuild_benchmark as rb
import store_level_benchmark as sb


def test_each_family_gets_the_option_with_the_lower_error():
    actual = np.full((3, 4, fc.H), 100.0)
    family = np.array([0, 1, 0, 1])
    lgbm = actual + np.array([5, 20, 5, 20])[None, :, None]
    average = actual + np.array([10, 10, 10, 10])[None, :, None]
    predicted = {"lightgbm": lgbm, "weekday_average": average}
    errors = fc.errors_by_family(actual, predicted, family)
    assert errors["lightgbm_WMAPE"].round(6).tolist() == [5, 20] and errors["average_better_in"].tolist() == [0, 3]
    choice = fc.choose(errors)
    assert choice == {0: "lightgbm", 1: "weekday_average"}
    mixed = fc.apply_choice(choice, predicted, family)
    np.testing.assert_array_equal(mixed[:, family == 0], lgbm[:, family == 0])
    np.testing.assert_array_equal(mixed[:, family == 1], average[:, family == 1])


def test_lightgbm_stays_on_a_tie_or_without_sales():
    errors = pd.DataFrame({"lightgbm_WMAPE": [10.0, np.nan], "weekday_average_WMAPE": [10.0, np.nan]})
    assert set(fc.choose(errors).values()) == {"lightgbm"}


def test_the_model_for_the_choice_never_sees_the_days_it_is_judged_on(monkeypatch):
    dates = pd.date_range("2016-01-01", periods=300)
    rng = np.random.default_rng(0)
    sales = rng.integers(1, 100, size=(4, 300)).astype(float)
    exog = {c: rng.random((4, 300)).astype(np.float32) for c in rb.MODEL_FEATURES if c not in rb.SALES_DERIVED}
    exog["is_shut"] = np.zeros((4, 300), dtype=np.float32)
    closed, launched = np.zeros((4, 300), dtype=bool), np.ones((4, 300), dtype=bool)
    seen = []
    original = sb.recursive_training_rows
    monkeypatch.setattr(sb, "recursive_training_rows", lambda *a: seen.extend(a[-1]) or original(*a))
    a = fc.fit_before(200, sales, launched, *rb.histories(sales, closed, launched, closed), exog)
    assert max(seen) == 199 and len(seen) == len(set(seen)) == 172
    changed = sales.copy()
    changed[:, 200:] = 9999
    b = fc.fit_before(200, changed, launched, *rb.histories(changed, closed, launched, closed), exog)
    X = rng.random((50, len(rb.MODEL_FEATURES)))
    np.testing.assert_array_equal(a.predict(X), b.predict(X))
    assert len(dates) == 300


def test_published_choice_follows_the_rule_and_belongs_to_the_shipped_model():
    by_family = pd.read_csv(rb.REPORTS / "family_choice_by_family.csv")
    errors = by_family.rename(columns={f"train_{k}_WMAPE": f"{k}_WMAPE" for k in fc.OPTIONS})
    assert [fc.OPTIONS[c] for c in fc.choose(errors).values()] == by_family["choice"].tolist()

    table = pd.read_csv(rb.REPORTS / "family_choice_benchmark.csv").set_index("Model")
    store_level = pd.read_csv(rb.REPORTS / "store_family_16day_benchmark.csv").set_index("Model")
    for k in ("lightgbm", "weekday_average", "last_week"):
        assert abs(table.loc[fc.NAMES[k], "WMAPE"] - store_level.loc[fc.NAMES[k], "WMAPE"]) < 0.001

    used = np.where(by_family["choice"] == "LightGBM", by_family["test_lightgbm_WMAPE"], by_family["test_weekday_average_WMAPE"])
    total = (used * by_family["share_of_test_sales_%"]).sum() / 100
    assert abs(total - table.loc["Choice per family", "WMAPE"]) < 0.01
