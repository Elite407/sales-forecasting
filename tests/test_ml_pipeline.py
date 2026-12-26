import json
import os

import lightgbm as lgb
import numpy as np
import pandas as pd
import pytest

from app.config import FAMILY_NAMES, MODEL_FEATURES, REPO_ROOT
from app.data_loader import load_comparison, load_data, load_model, load_rolling
from app.genai.tools import build_tools_dict, get_genai_declarations


@pytest.fixture(scope="module")
def dataset():
    return load_data()


@pytest.fixture(scope="module")
def lgbm_model():
    return load_model()


def test_feature_store_schema_and_dimensions(dataset):
    assert len(dataset) > 40000
    for feat in MODEL_FEATURES:
        assert feat in dataset.columns, f"Missing required model feature: {feat}"
    assert dataset["store_nbr"].nunique() == 54
    assert dataset["family"].nunique() == len(FAMILY_NAMES)


def test_app_features_match_shipped_model(lgbm_model):
    """The app must feed the booster exactly the columns, in order, that it was trained on."""
    assert MODEL_FEATURES == lgbm_model.feature_name()


def test_lag_features_have_no_lookahead_leakage(dataset):
    """For consecutive calendar days within a store-family series, sales_lag_1(t) == sales(t-1)."""
    sample_slices = [(1, 0), (1, 12), (3, 12), (44, 3)]
    checked_pairs = 0
    for store, fam in sample_slices:
        sub = dataset[(dataset["store_nbr"] == store) & (dataset["family"] == fam)].sort_values("date")
        sub = sub.reset_index(drop=True)
        for i in range(1, len(sub)):
            day_diff = (sub.loc[i, "date"] - sub.loc[i - 1, "date"]).days
            if day_diff == 1:
                assert np.isclose(sub.loc[i, "sales_lag_1"], sub.loc[i - 1, "sales"], atol=1e-4)
                checked_pairs += 1
    assert checked_pairs >= 10, "Expected consecutive daily rows to verify lag alignment."


def test_lgbm_predictions_deterministic_and_finite(dataset, lgbm_model):
    sub = dataset.head(25)
    X = sub[MODEL_FEATURES].apply(pd.to_numeric, errors="coerce").astype(float)
    preds_a = lgbm_model.predict(X.values)
    preds_b = lgbm_model.predict(X.values)
    assert np.all(np.isfinite(preds_a))
    assert np.allclose(preds_a, preds_b)


def test_bottom_up_benchmark_integrity():
    comp = load_comparison()
    assert not comp.empty
    assert "MAE" in comp.columns
    assert "Model" in comp.columns


def test_all_ten_tools_registered_and_callable(dataset, lgbm_model):
    tools_dict = build_tools_dict(dataset, lgbm_model)
    decls = get_genai_declarations()
    decl_names = {d.name for d in decls[0].function_declarations}
    assert len(tools_dict) == 10
    assert decl_names == set(tools_dict.keys())


def test_model_comparison_tool_matches_benchmark_table(dataset, lgbm_model):
    comp = load_comparison()
    out = build_tools_dict(dataset, lgbm_model)["get_model_comparison"]()
    one_step = comp["Model"].str.contains("one-step")
    for key, rows in (("best_one_step", comp[one_step]), ("best_multi_step", comp[~one_step])):
        best = rows.loc[rows["MAE"].idxmin()]
        assert out[key]["model"] == best["Model"]
        assert np.isclose(out[key]["mae"], best["MAE"], atol=0.01)


def test_headline_benchmark_is_rolling_and_uses_one_window():
    """The headline is the business horizon, and every model is scored on the same days."""
    roll = load_rolling()
    assert roll["days_scored"].nunique() == 1 and roll["forecasts"].nunique() == 1
    assert {"SARIMA", "Prophet", "LightGBM", "Seasonal naive"} <= {
        next((k for k in ("SARIMA", "ARIMA", "Prophet", "LightGBM", "Seasonal naive") if m.startswith(k)), m) for m in roll["Model"]}
    intervals = roll["Interval_95_coverage"].dropna()
    assert intervals.between(85, 100).all(), "95% intervals should hold about 95% of the test days"


def test_shap_values_are_reported_on_the_models_scale(dataset, lgbm_model):
    """The Tweedie model adds SHAP values on the log scale; showing them as units gave forecasts of 8 instead of 4,005."""
    import shap

    row = dataset[dataset["sales_lag_1"].notna()]
    row = row[(row["store_nbr"] == 3) & (row["date"] == "2017-08-01")].nlargest(1, "sales")
    X = row[MODEL_FEATURES].astype(float)
    predicted = float(lgbm_model.predict(X)[0])
    explainer = shap.TreeExplainer(lgbm_model)
    base = float(np.ravel(explainer.expected_value)[0])
    assert np.isclose(np.exp(base + explainer.shap_values(X)[0].sum()), predicted, rtol=1e-3)
    out = build_tools_dict(dataset, lgbm_model)["get_shap_drivers"](
        store=3, family=int(row["family"].iloc[0]), date="2017-08-01")
    assert np.isclose(out["predicted_sales"], predicted, atol=0.06)
    assert all(np.isclose(d["sales_multiplier"], np.exp(d["shap_log_impact"]), rtol=0.02, atol=0.02)
               for d in out["top_drivers"])


def test_dashboard_renders_without_errors(dataset, lgbm_model):
    """Runs the whole Streamlit page, so a model/data/config mismatch cannot reach the live demo."""
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(os.path.join(REPO_ROOT, "app", "app.py"), default_timeout=120).run()
    assert not at.exception, [e.value for e in at.exception]
    # The safety tab's sandbox shows blocked attacks with st.error on purpose; anything else is a real failure.
    errors = [e.value for e in at.error if not e.value.startswith(("**BLOCKED**", "**REJECTED**"))]
    assert not errors, errors
    assert len(at.tabs) >= 8

    # Rendering is not enough: the forecast shown in the SHAP tab must be the model's own, in sales units.
    shown = {m.label: m.value for m in at.metric}
    chosen = at.selectbox(key="shap_anomaly_select").value
    day, store, rest = chosen.split(" — ", 2)
    codes = {name: code for code, name in FAMILY_NAMES.items()}
    row = dataset[(dataset["date"] == day) & (dataset["store_nbr"] == int(store.split()[1]))
                  & (dataset["family"] == codes[rest.rsplit(" (Sales", 1)[0]])]
    predicted = float(lgbm_model.predict(row[MODEL_FEATURES].astype(float))[0])
    assert shown["Model Predicted"] == f"{predicted:,.0f}"
    # One-step and blind forecasts are not comparable, so the headline must name its horizon.
    assert "16-Day-Ahead MAE" in shown


def test_closed_days_never_enter_the_lags_as_zero_and_25_december_is_forecast_as_zero():
    import sys

    sys.path.insert(0, os.path.join(REPO_ROOT, "scripts"))
    import national_models as nm
    import rebuild_benchmark as rb

    days = pd.date_range("2016-12-11", "2017-01-05")
    closed = np.array([[(d.month, d.day) in ((12, 25), (1, 1)) for d in days]])
    sales = np.where(closed, 0.0, 100.0 + np.arange(len(days)))
    hist = sales.copy()
    rb.replace_closed_days(hist, closed, range(len(days)))
    at = {d.strftime("%m-%d"): i for i, d in enumerate(days)}
    assert hist[0, at["12-25"]] == hist[0, at["01-01"]] == sales[0, at["12-18"]]
    assert (hist[~closed] == sales[~closed]).all()

    fc = nm.zero_when_closed(pd.DataFrame({"predicted": 5.0}, index=days))["predicted"]
    assert fc["2016-12-25"] == 0 and (fc.drop(pd.Timestamp("2016-12-25")) == 5).all()


def test_model_files_match_their_checksums():
    """Git once changed the line endings of lgbm_model.txt on Windows, and LightGBM could not load it."""
    import hashlib

    models = os.path.join(REPO_ROOT, "models")
    with open(os.path.join(models, "checksums.json"), encoding="utf-8") as f:
        expected = json.load(f)
    for name, digest in expected.items():
        with open(os.path.join(models, name), "rb") as f:
            assert hashlib.sha256(f.read()).hexdigest() == digest, name
    assert lgb.Booster(model_file=os.path.join(models, "lgbm_model.txt")).num_trees() > 0


def test_caches_are_cleared_when_a_result_file_changes(tmp_path, monkeypatch):
    """After a deploy without a restart, the dashboard kept showing the old evaluation report."""
    import app.data_loader as dl

    report = tmp_path / "comparison.csv"
    report.write_text("Model,MAE\nA,1\n")
    monkeypatch.setattr(dl, "COMPARISON_PATH", str(report))
    dl.clear_caches_if_files_changed()
    assert dl.load_comparison()["MAE"].iloc[0] == 1
    report.write_text("Model,MAE\nA,2\n")
    os.utime(report, (1, 1))
    assert dl.load_comparison()["MAE"].iloc[0] == 1  # still cached
    dl.clear_caches_if_files_changed()
    assert dl.load_comparison()["MAE"].iloc[0] == 2
    monkeypatch.undo()
    dl.clear_caches_if_files_changed()  # do not leave the fake table cached for other tests


def test_forecast_explorer_shows_every_model_with_the_published_errors():
    """The national view must show the same errors as the headline table, and every forecast."""
    from streamlit.testing.v1 import AppTest

    from app.tabs.forecast_explorer import MODELS, error_table, national_forecasts

    errors = error_table(national_forecasts(), list(MODELS)).set_index("Model")["MAE"]
    published = load_rolling().set_index("Model")["MAE"]
    for name, row in {"LightGBM": "LightGBM (bottom-up, recursive)", "SARIMA": "SARIMA (1,0,1)(0,1,1)[7]", "Prophet": "Prophet",
                      "ARIMA": "ARIMA (7,1,0)", "4-week weekday average": "4-week weekday average", "Same day last week": "Seasonal naive"}.items():
        assert np.isclose(errors[name], published[row], atol=0.02), name

    at = AppTest.from_file(os.path.join(REPO_ROOT, "app", "app.py"), default_timeout=120).run()
    # Store 6 has no classical forecast for family 1: the page says so, and the models are back for the next product.
    for family, rows in ((1, 3), (12, len(MODELS))):
        at.selectbox(key="explore_store").set_value(6)
        at.selectbox(key="explore_family").set_value(family).run()
        assert not at.exception, [e.value for e in at.exception]
        assert set(at.multiselect(key="store_models").value) == set(MODELS)
        table = next(d.value for d in at.dataframe if "Error, % of sales" in d.value.columns)
        assert len(table) == rows
        assert any("No forecast from SARIMA, Prophet, ARIMA" in i.value for i in at.info) == (rows == 3)
    at.radio(key="explore_level").set_value("All stores together").run()
    assert not at.exception, [e.value for e in at.exception]
    assert set(at.multiselect(key="national_models").value) == set(MODELS)


def test_headline_table_includes_the_stronger_baseline():
    """Repeating one week is easy to beat. A 4-week average is not, and it must stay in the table."""
    import sys

    sys.path.insert(0, os.path.join(REPO_ROOT, "scripts"))
    import national_models as nm

    days = pd.date_range("2016-11-28", periods=60)
    y = pd.Series(100.0 + days.dayofweek, index=days)
    y[pd.Timestamp("2016-12-25")] = y[pd.Timestamp("2017-01-01")] = 0.0
    f = nm.rolling_weekday_average(y, 42)
    assert (f["predicted"] == f["actual"]).all()  # closed Sundays are left out of the Sunday average

    roll = load_rolling().set_index("Model")
    average, best = roll.loc["4-week weekday average", "MAE"], roll["MAE"].min()
    assert best < average < roll.loc["Seasonal naive", "MAE"]
    from app.data_loader import benchmark_summary
    summary = benchmark_summary()["rolling_16_day"]
    assert summary["four_week_average_mae"] == average
    assert np.isclose(summary["change_vs_average_pct"], (best / average - 1) * 100)


def test_national_baselines_do_not_copy_closed_days():
    """M93: repeating last week turned 25 December and 1 January into forecasts of almost nothing."""
    import sys

    sys.path.insert(0, os.path.join(REPO_ROOT, "scripts"))
    import national_models as nm

    days = pd.date_range("2016-11-28", periods=60)
    y = pd.Series(100.0 + days.dayofweek, index=days)
    y[pd.Timestamp("2016-12-25")] = y[pd.Timestamp("2017-01-01")] = 0.0
    f = nm.rolling_seasonal_naive(y, 28).set_index("date")["predicted"]  # starts on 26 December, after a closed Sunday
    assert f["2017-01-08"] == 106
    assert nm.one_step_seasonal_naive(y, 28)["2017-01-08"] == nm.one_step_weekday_average(y, 28)["2017-01-08"] == 106


def test_log_model_can_forecast_the_mean_instead_of_the_median():
    """M82: undoing the log gives the median, which lies below the mean of skewed sales."""
    import sys

    sys.path.insert(0, os.path.join(REPO_ROOT, "scripts"))
    import national_models as nm

    days = pd.date_range("2015-02-01", periods=300)
    y = pd.Series(np.exp(10 + np.random.default_rng(0).normal(0, 0.4, 300)), index=days)
    median = nm.SarimaForecaster((0, 0, 0), growth=True).fit(y)
    mean = nm.SarimaForecaster((0, 0, 0), growth=True, mean=True)
    mean.result = median.result
    ahead = pd.date_range(days[-1] + pd.Timedelta(days=1), periods=16)
    m, a = median.forecast(ahead), mean.forecast(ahead)
    assert np.allclose(a["predicted"] / m["predicted"], np.exp(np.log(y).var(ddof=0) / 2), rtol=0.02)
    assert np.allclose(a[["lower_ci", "upper_ci"]], m[["lower_ci", "upper_ci"]])  # the range does not move
    assert abs(a["predicted"].mean() / y.mean() - 1) < 0.02


def test_installed_streamlit_can_send_an_image():
    """M95: with a newer starlette every st.image failed with error 500, and no other test noticed."""
    import asyncio

    gzip = pytest.importorskip("streamlit.web.server.starlette.starlette_gzip_middleware")
    from starlette.responses import Response

    app = gzip.SelectiveGZipMiddleware(Response(bytes(5000), media_type="image/png"), minimum_size=500, compresslevel=5)
    scope = {"type": "http", "method": "GET", "path": "/media/chart.png", "headers": [(b"accept-encoding", b"gzip")]}
    sent = []

    async def receive():
        return {"type": "http.request"}

    async def send(message):
        sent.append(message)

    asyncio.run(app(scope, receive, send))  # fails here when the two versions do not fit: pip install -r requirements.txt
    assert sent[0]["status"] == 200 and len(b"".join(m.get("body", b"") for m in sent)) > 0
