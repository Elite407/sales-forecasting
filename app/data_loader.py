import json
import os
import pandas as pd
import streamlit as st
from .config import (
    MODEL_PATH, DATA_PATH, COMPARISON_PATH, ROLLING_PATH, METRICS_PATH, MODEL_FEATURES, THREAT_MODEL_PATH, load_verified_model
)

@st.cache_resource
def _seen_files():
    return {}

def clear_caches_if_files_changed():
    """Streamlit Cloud can update the files without restarting, and the caches would keep serving the old ones."""
    folders = {os.path.dirname(p) for p in (MODEL_PATH, COMPARISON_PATH)}
    files = [DATA_PATH, THREAT_MODEL_PATH] + [entry.path for d in folders if os.path.isdir(d) for entry in os.scandir(d) if entry.is_file()]
    stamp = sorted((p, os.path.getmtime(p)) for p in files if os.path.exists(p))
    if _seen_files().get("stamp") != stamp:
        st.cache_data.clear()
        st.cache_resource.clear()
        _seen_files()["stamp"] = stamp

@st.cache_resource
def load_model():
    return load_verified_model()

@st.cache_data
def load_data():
    return pd.read_csv(DATA_PATH, parse_dates=["date"])

@st.cache_data
def load_comparison():
    return pd.read_csv(COMPARISON_PATH)

@st.cache_data
def load_rolling():
    return pd.read_csv(ROLLING_PATH)

def top_two_sentence(rolling):
    """Say whether the best two models on the rolling benchmark can really be told apart."""
    first, second = list(rolling["all_mae"])[:2]
    p = rolling["top_two_p_value"]
    if p < 0.05:
        return f"{first} is significantly better than {second} (paired t-test, p = {p:.3f})."
    return f"{first} and {second} are statistically tied (paired t-test, p = {p:.2f})."

def rolling_summary():
    """The headline: 16-day forecasts, where every model knows the same past sales."""
    roll = load_rolling().set_index("Model")
    naive = float(roll.loc["Seasonal naive", "MAE"])
    average = float(roll.loc["4-week weekday average", "MAE"])
    best = roll["MAE"].idxmin()
    return {
        "model": str(best),
        "mae": float(roll.loc[best, "MAE"]),
        "wmape": float(roll.loc[best, "WMAPE"]),
        "seasonal_naive_mae": naive,
        "change_vs_naive_pct": (float(roll.loc[best, "MAE"]) / naive - 1) * 100,
        "four_week_average_mae": average,
        "change_vs_average_pct": (float(roll.loc[best, "MAE"]) / average - 1) * 100,
        "forecasts": int(roll.loc[best, "forecasts"]),
        "all_mae": {str(m): float(v) for m, v in roll["MAE"].sort_values().items()},
        "top_two_p_value": float(load_json_artifact(METRICS_PATH)["rolling_top_two_p_value"]),
    }

def benchmark_summary():
    """Headline benchmark figures, always read from the canonical comparison table.

    One-step rows see true sales up to the previous day; multi-step rows forecast the whole window blind.
    They answer different questions, so each group has its own best model and its own seasonal-naive baseline.
    """
    comp = load_comparison().set_index("Model")
    one_step = comp.index.str.contains("one-step")

    def best_of(rows, naive_label):
        best = rows["MAE"].idxmin()
        naive = float(comp.loc[naive_label, "MAE"])
        second = rows["MAE"].drop(best).idxmin()  # the naive baseline alone is easy to beat (M91)
        return {
            "model": str(best),
            "mae": float(rows.loc[best, "MAE"]),
            "wmape": float(rows.loc[best, "WMAPE"]),
            "seasonal_naive_mae": naive,
            "change_vs_naive_pct": (float(rows.loc[best, "MAE"]) / naive - 1) * 100,
            "runner_up": str(second),
            "runner_up_mae": float(rows.loc[second, "MAE"]),
            "change_vs_runner_up_pct": (float(rows.loc[best, "MAE"]) / float(rows.loc[second, "MAE"]) - 1) * 100,
        }

    return {
        "test_days": int(comp["N_test_days"].iloc[0]),
        "one_step": best_of(comp[one_step], "Seasonal Naive (one-step, y[t-7])"),
        "multi_step": best_of(comp[~one_step], "Seasonal Naive (multi-step, frozen origin)"),
        "rolling_16_day": rolling_summary(),
    }

@st.cache_data
def load_text_artifact(path):
    if not os.path.exists(path):
        return None
    with open(path, "r") as f:
        return f.read()

@st.cache_data
def load_json_artifact(path):
    if not os.path.exists(path):
        return None
    with open(path, "r") as f:
        return json.load(f)

@st.cache_data
def load_csv_artifact(path):
    if not os.path.exists(path):
        return None
    return pd.read_csv(path, parse_dates=["date"] if "date" in pd.read_csv(path, nrows=0).columns else None)

def initialize_data_and_model():
    """Wrapper to load core data with error handling for the main app."""
    clear_caches_if_files_changed()
    try:
        model = load_model()
    except Exception as e:
        st.error(f"Could not load model from `{MODEL_PATH}`: {e}")
        st.stop()

    try:
        df = load_data()
    except Exception as e:
        st.error(f"Could not load data from `{DATA_PATH}`: {e}")
        st.stop()

    missing_cols = [c for c in MODEL_FEATURES if c not in df.columns]
    if missing_cols:
        st.error(f"feature_store.csv is missing columns the model needs: {missing_cols}")
        st.stop()
        
    return model, df
