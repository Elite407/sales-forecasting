import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import rebuild_benchmark as rb
import store_level_benchmark as sb

H = sb.H


class Copy:
    """A stand-in model: returns one of its input columns."""

    def __init__(self, features, name):
        self.col = features.index(name)

    def predict(self, X):
        return np.asarray(X)[:, self.col].astype(float)


@pytest.fixture()
def panel():
    dates = pd.date_range("2016-09-01", periods=160).to_numpy()
    rng = np.random.default_rng(0)
    sales = rng.integers(1, 100, size=(3, 160)).astype(float)
    sales[2, :60] = 0                                         # launched on day 60
    d = pd.DatetimeIndex(dates)
    closed = np.tile(((d.month == 12) & (d.day == 25)) | ((d.month == 1) & (d.day == 1)), (3, 1))
    sales[closed] = 0
    exog = {c: rng.random((3, 160)).astype(np.float32) for c in rb.MODEL_FEATURES if c not in rb.SALES_DERIVED}
    exog["is_closed"] = closed.astype(np.float32)
    return dates, sales, exog, closed, np.cumsum(sales > 0, axis=1) > 0


def test_direct_features_do_not_see_the_future(panel):
    dates, sales, exog, closed, launched = panel
    o = 100
    before = sb.direct_features(*sb.histories(sales, closed, launched), exog, o)
    changed = sales.copy()
    changed[:, o:] = 9999
    oil = {**exog, "dcoilwtico": exog["dcoilwtico"].copy()}
    oil["dcoilwtico"][:, o + 1:] = 9999
    np.testing.assert_array_equal(before, sb.direct_features(*sb.histories(changed, closed, launched), oil, o))


def test_direct_model_uses_the_latest_known_same_weekday(panel):
    dates, sales, exog, closed, launched = panel
    o = 100                                                   # 10 December: no closed day in the four weeks before
    p = sb.direct_forecast(Copy(sb.DIRECT_FEATURES, "same_weekday_1"), *sb.histories(sales, closed, launched),
                           exog, launched[:, o - 1], dates, o)
    expected = sales[:, o - 7:o][:, np.arange(H) % 7].copy()
    expected[:, sb.is_christmas(dates[o:o + H])] = 0
    np.testing.assert_allclose(p, expected)


def test_series_are_zero_before_launch_and_on_christmas(panel):
    dates, sales, exog, closed, launched = panel
    model = Copy(sb.DIRECT_FEATURES, "days_ahead")
    hist = sb.histories(sales, closed, launched)
    assert (sb.direct_forecast(model, *hist, exog, launched[:, 49], dates, 50)[2] == 0).all()
    p = sb.direct_forecast(model, *hist, exog, launched[:, 109], dates, 110)
    assert (p[:, sb.is_christmas(dates[110:126])] == 0).all() and p.sum() > 0


def test_national_forecast_is_the_sum_of_the_series(panel):
    dates, sales, exog, _, _ = panel
    mask = np.zeros(160, dtype=bool)
    mask[100:116] = True
    args = (Copy(rb.MODEL_FEATURES, "rolling_mean_7"), dates, sales, exog, mask)
    per_series = rb.forecast_series(*args, recursive=True)
    assert per_series.shape == (3, H)
    np.testing.assert_allclose(rb.forecast_national(*args, recursive=True), per_series.sum(axis=0))


def test_recursive_training_rows_match_what_the_forecast_uses(panel):
    """The model fitted for the choice must get the same inputs as the shipped one gets when it forecasts."""
    dates, sales, exog, closed, launched = panel
    X, y = sb.recursive_training_rows(sales, launched, *sb.histories(sales, closed, launched), exog, [120])
    mask = np.zeros(160, dtype=bool)
    mask[120] = True
    for i, name in enumerate(rb.MODEL_FEATURES):
        used = rb.forecast_series(Copy(rb.MODEL_FEATURES, name), dates, sales, exog, mask, recursive=False).to_numpy()[:, 0]
        np.testing.assert_allclose(np.clip(X[:, i], 0, None), used, rtol=1e-5, err_msg=name)
    np.testing.assert_array_equal(y, sales[:, 120])


def test_long_forecast_never_reads_real_test_sales(panel):
    dates, sales, exog, closed, launched = panel
    model, first = Copy(sb.DIRECT_FEATURES, "same_weekday_mean_4"), 100
    p = sb.chained_direct(model, dates, sales, exog, closed, launched, first)
    changed = sales.copy()
    changed[:, first:] = 9999
    assert p.shape == (3, 60) and np.isfinite(p).all()
    np.testing.assert_array_equal(p, sb.chained_direct(model, dates, changed, exog, closed, launched, first))


def test_scores_and_ranges_on_known_errors():
    rng = np.random.default_rng(1)
    pred = rng.uniform(5, 500, size=(40, 50, H))
    actual = pred * rng.normal(1, 0.2, size=pred.shape)
    ranges = sb.fit_ranges(actual[:20], pred[:20])
    report = sb.range_report(ranges, actual[20:], pred[20:])
    assert 78 < report["80"]["coverage_%"] < 82 and 93.5 < report["95"]["coverage_%"] < 96.5
    table = sb.score_table(actual, {k: pred if k == "direct" else pred * 1.5 for k in sb.NAMES}).set_index("Model")
    assert table["WMAPE"].idxmin() == sb.NAMES["direct"]
    assert table.loc[sb.NAMES["direct"], "Beats_last_week"] == "40 of 40"


def test_published_store_level_results_belong_to_the_shipped_model():
    """The same forecasts, summed to the national total, must give the published headline errors."""
    table = pd.read_csv(rb.REPORTS / "store_family_16day_benchmark.csv").set_index("Model")
    headline = pd.read_csv(rb.REPORTS / "rolling_16day_benchmark.csv").set_index("Model")["MAE"]
    for ours, published in {"recursive": "LightGBM (bottom-up, recursive)", "weekday_average": "4-week weekday average",
                            "last_week": "Seasonal naive"}.items():
        assert table.loc[sb.NAMES[ours], "National_MAE"] == pytest.approx(headline[published], abs=0.02)
    parts = pd.read_csv(rb.REPORTS / "store_family_16day_breakdown.csv")
    for _, group in parts.groupby("group"):
        assert group["share_of_sales_%"].sum() == pytest.approx(100, abs=0.05)
        weighted = (group["recursive_WMAPE"] * group["share_of_sales_%"]).sum() / 100
        assert weighted == pytest.approx(table.loc[sb.NAMES["recursive"], "WMAPE"], abs=0.02)


def test_dashboard_shows_the_store_level_results():
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(str(rb.ROOT / "app" / "app.py"), default_timeout=120).run()
    assert not at.exception, [e.value for e in at.exception]
    error = pd.read_csv(rb.REPORTS / "store_family_16day_benchmark.csv").set_index("Model")["WMAPE"]
    assert any(f"off by {error[sb.NAMES['recursive']]:.1f}% of sales" in c.value for c in at.caption)
    chosen = pd.read_csv(rb.REPORTS / "family_choice_benchmark.csv").set_index("Model")["WMAPE"]
    assert any(f"Its error is {chosen['Choice per family']:.1f}%" in c.value for c in at.caption)
