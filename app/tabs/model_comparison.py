import streamlit as st
from ..data_loader import benchmark_summary, load_comparison, load_rolling, top_two_sentence
from ..config import COMPARISON_PATH, FEATURE_IMPORTANCE_IMG, PROPHET_IMG

def render():
    st.header("Model Comparison")
    try:
        roll = benchmark_summary()["rolling_16_day"]
        st.subheader("Headline: rolling 16-day forecasts")
        st.dataframe(load_rolling(), use_container_width=True, hide_index=True)
        st.caption(f"{roll['forecasts']} forecasts in a row over the test window, with the same past sales known to every model. {top_two_sentence(roll)}")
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
