"""The analyst's tools must return what their names and descriptions promise."""
import json

import numpy as np
import pytest

from app.data_loader import load_data, load_model
from app.genai.tools import build_tools_dict, genai_retrieve_context, get_genai_declarations


@pytest.fixture(scope="module")
def dataset():
    return load_data()


@pytest.fixture(scope="module")
def scan(dataset):
    return build_tools_dict(dataset, load_model())["scan_top_anomalies"]


def test_lower_anomaly_scores_mean_more_unusual(dataset):
    """The sign convention the sorting relies on: every row the forest flagged scores below every normal row."""
    by_forest = dataset[dataset["is_restart"] == 0]
    flagged = by_forest["is_anomaly"] == 1
    assert by_forest.loc[flagged, "anomaly_score"].max() < 0 <= by_forest.loc[~flagged, "anomaly_score"].min()


def test_top_anomalies_are_the_most_unusual_days_not_the_biggest(dataset, scan):
    """Sorted by sales, the first "top anomaly" had a score of -0.001, almost normal."""
    flagged = dataset[dataset["is_anomaly"] == 1]
    out = scan(top_n=20)
    scores = [r["anomaly_score"] for r in out["top_anomalies"]]
    assert scores == sorted(scores) and len(scores) == 20
    assert np.allclose(scores, flagged["anomaly_score"].nsmallest(20), atol=0.0006)
    assert out["top_anomalies"][0]["actual_sales"] < flagged["sales"].max()

    quito = scan(city="Quito", top_n=1)["top_anomalies"][0]
    assert quito["city"] == "Quito"
    assert quito["anomaly_score"] == pytest.approx(flagged.loc[flagged["city"] == "Quito", "anomaly_score"].min(), abs=0.0006)


def test_top_anomalies_with_missing_values_are_valid_json(dataset, scan):
    """Some flagged days have no 7-day average or no score. NaN is not valid JSON, so they must be null."""
    restart = dataset[(dataset["is_restart"] == 1) & dataset["anomaly_score"].isna()].iloc[0]
    day = str(restart["date"].date())
    out = scan(family=int(restart["family"]), start_date=day, end_date=day, top_n=20)
    assert out["top_anomalies"][-1]["anomaly_score"] is None  # flagged by a rule, not by the score, so it comes last
    json.dumps(out, allow_nan=False)
    json.dumps(scan(top_n=20), allow_nan=False)


def test_the_tool_says_how_it_sorts(scan):
    declared = {d.name: d.description for d in get_genai_declarations()[0].function_declarations}
    for text in (declared["scan_top_anomalies"], scan()["sorted_by"]):
        assert "most unusual" in text and "not the days with the highest sales" in text


def test_oil_context_does_not_claim_that_oil_drives_sales():
    found = genai_retrieve_context("Why does oil price volatility matter for Ecuador retail forecasting?")
    oil = next(text for text in found if "WTI" in text)
    assert "does not drive sales in the short run" in oil and "consumer demand" not in oil
