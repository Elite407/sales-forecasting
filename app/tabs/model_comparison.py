import json
import os

import pandas as pd
import streamlit as st
from ..data_loader import benchmark_summary, load_comparison, load_csv_artifact, load_rolling, top_two_sentence
from ..config import (COMPARISON_PATH, FAMILY_CHOICE_JSON_PATH, FAMILY_CHOICE_PATH, FEATURE_IMPORTANCE_IMG, PROPHET_IMG,
                      STABILITY_PATH, STORE_LEVEL_PARTS_PATH, STORE_LEVEL_PATH)

SHIPPED = "LightGBM (shipped, recursive)"
AVERAGE = "4-week weekday average"
PER_FAMILY = "Choice per family"


def stability_note(average_mae: float) -> str | None:
    """How far the headline error moves when the same model is trained again on slightly different rows."""
    runs = load_csv_artifact(STABILITY_PATH)
    if runs is None:
        return None
    mae = runs.loc[runs["shut_store_rule"], "National_MAE"]
    return (f"One training run is not exact: {len(mae)} more runs of the same LightGBM model, each without a different random 0.4% of the training rows, "
            f"gave an MAE from {mae.min():,.0f} to {mae.max():,.0f}. The worst is still {100 * (1 - mae.max() / average_mae):.0f}% below the 4-week average.")


def render_store_level():
    """The same 16-day forecasts, scored for each store and product family instead of the national total."""
    table, parts = load_csv_artifact(STORE_LEVEL_PATH), load_csv_artifact(STORE_LEVEL_PARTS_PATH)
    if table is None or parts is None:
        return
    chosen = load_csv_artifact(FAMILY_CHOICE_PATH)
    if chosen is not None:
        table = pd.concat([chosen[chosen["Model"] == PER_FAMILY], table], ignore_index=True)
    st.subheader("The same forecasts, per store and product family")
    shown = table[["Model", "WMAPE", "Bias_%", "Beats_weekday_average"]].rename(columns={
        "WMAPE": "Error, % of sales", "Bias_%": "Bias, % of sales", "Beats_weekday_average": "Beats 4-week average"}).fillna({"Beats 4-week average": "–"})
    st.dataframe(shown.round(1), use_container_width=True, hide_index=True)
    error = table.set_index("Model")["WMAPE"]
    families = parts[parts["group"] == "family"]
    lead = table.set_index("Model").loc[SHIPPED]
    worse = families[families["recursive_WMAPE"] > families["weekday_average_WMAPE"]]
    st.caption(
        f"For one store and one product family, 16-day forecasts are off by {error[SHIPPED]:.1f}% of sales, against {error[AVERAGE]:.1f}% for the "
        f"4-week average (better in {lead['Beats_weekday_average']} forecasts, p = {lead['p_vs_weekday_average']:.2f}). The national error is lower because store errors partly cancel out. The simple average is better for "
        f"{len(worse)} of {len(families)} families, which make up {worse['share_of_sales_%'].sum():.0f}% of sales."
    )
    if chosen is not None and os.path.exists(FAMILY_CHOICE_JSON_PATH):
        with open(FAMILY_CHOICE_JSON_PATH, encoding="utf-8") as fh:
            info = json.load(fh)
        versus = info["against_shipped_on_test"]["per_store_and_family"]
        averages = [f for f, c in info["choice"].items() if c == "weekday_average"]
        st.caption(
            f"*{PER_FAMILY}* uses the 4-week average for the {len(averages)} families where it did better on training days, and LightGBM for the rest. "
            f"Its error is {error[PER_FAMILY]:.1f}%, lower than LightGBM alone in {versus['better_forecasts']} of {versus['of']} forecasts "
            f"(p = {versus['p']:.2f}; above 0.05, the gain could be chance)."
        )
    with st.expander("Error by product family, store type and days ahead"):
        st.dataframe(parts[["group", "value", "share_of_sales_%", "recursive_WMAPE", "weekday_average_WMAPE"]].rename(columns={
            "group": "Split by", "value": "Value", "share_of_sales_%": "Share of sales, %",
            "recursive_WMAPE": "LightGBM error, %", "weekday_average_WMAPE": "4-week average error, %"}).round(1),
            use_container_width=True, hide_index=True)


def render():
    st.header("Model Comparison")
    try:
        roll = benchmark_summary()["rolling_16_day"]
        st.subheader("Headline: rolling 16-day forecasts")
        st.dataframe(load_rolling(), use_container_width=True, hide_index=True)
        st.caption(f"{roll['forecasts']} forecasts in a row over the test window, with the same past sales known to every model. {top_two_sentence(roll)}")
        if note := stability_note(roll["four_week_average_mae"]):
            st.caption(note)
        render_store_level()
        st.subheader("One day ahead, and one 338-day forecast")
        comp = load_comparison()
        st.dataframe(comp, use_container_width=True)

        if "MAE" in comp.columns and comp["MAE"].max() / max(comp["MAE"].min(), 1e-9) > 100:
            st.caption(
                "⚠️ MAE values span more than two orders of magnitude across rows — "
                "that's usually a sign some rows were fit on a different granularity "
                "(e.g. national aggregate vs. single store-family). Worth double-checking "
                "before treating this table as a like-for-like comparison."
            )
    except FileNotFoundError:
        st.info(f"`{COMPARISON_PATH}` not found in the repo.")
    except Exception as e:
        st.warning(f"Could not load model comparison table: {e}")

    c1, c2 = st.columns(2)
    with c1:
        st.subheader("LightGBM Feature Importance")
        try:
            st.image(FEATURE_IMPORTANCE_IMG, use_container_width=True)
        except Exception:
            st.info("Feature importance image not found.")
    with c2:
        st.subheader("Prophet Components")
        try:
            st.image(PROPHET_IMG, use_container_width=True)
        except Exception:
            st.info("Prophet components image not found.")
