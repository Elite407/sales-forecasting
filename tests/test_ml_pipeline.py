import numpy as np
import pandas as pd
import pytest

from app.config import FAMILY_NAMES, MODEL_FEATURES
from app.data_loader import load_comparison, load_data, load_model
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
