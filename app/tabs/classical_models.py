import streamlit as st
import numpy as np
import plotly.graph_objects as go
from ..data_loader import load_text_artifact, load_json_artifact, load_csv_artifact
from ..config import (
    ARIMA_SUMMARY_PATH, SARIMA_SUMMARY_PATH, PROPHET_SUMMARY_PATH, NATIONAL_MODELS_PATH,
    ARIMA_FORECAST_PATH, SARIMA_FORECAST_PATH, PROPHET_FORECAST_PATH,
    PROPHET_IMG
)

def _calc_metrics(fc_df):
    if fc_df is None or fc_df.empty:
        return None
    pred_col = "predicted" if "predicted" in fc_df.columns else "yhat" if "yhat" in fc_df.columns else None
    if not pred_col or "actual" not in fc_df.columns:
        return None
    actual = fc_df["actual"].values
    pred = fc_df[pred_col].values
    mae = float(np.mean(np.abs(actual - pred)))
    rmse = float(np.sqrt(np.mean((actual - pred) ** 2)))
    mask = actual >= 10
    mape = float(np.mean(np.abs((actual[mask] - pred[mask]) / actual[mask])) * 100) if np.any(mask) else 0.0
    return {"mae": mae, "rmse": rmse, "mape": mape}

def render():
    st.header("Classical Model Diagnostics & Macro Baselines")
    st.caption(
        "ARIMA, SARIMA, and Prophet were fit on the unified national daily sales "
        "aggregate to establish rigorous macro-level baselines for evaluating "
        "granular machine learning performance."
    )

    arima_summary = load_text_artifact(ARIMA_SUMMARY_PATH)
    sarima_summary = load_text_artifact(SARIMA_SUMMARY_PATH)
    prophet_summary = load_json_artifact(PROPHET_SUMMARY_PATH)
    arima_fc = load_csv_artifact(ARIMA_FORECAST_PATH)
    sarima_fc = load_csv_artifact(SARIMA_FORECAST_PATH)
    prophet_fc = load_csv_artifact(PROPHET_FORECAST_PATH)

    no_metrics = {"mae": float("nan"), "rmse": float("nan"), "mape": float("nan")}
    arima_metrics = _calc_metrics(arima_fc) or no_metrics
    sarima_metrics = _calc_metrics(sarima_fc) or no_metrics
    prophet_metrics = _calc_metrics(prophet_fc) or no_metrics
    labels = load_json_artifact(NATIONAL_MODELS_PATH) or {}
    arima_name, sarima_name = (labels.get(k, {}).get("label", k.upper()) for k in ("arima", "sarima"))

    have_any_forecast = any(x is not None for x in (arima_fc, sarima_fc, prophet_fc))

    if have_any_forecast:
        st.subheader("📈 One 338-Day Forecast vs. Actual (National Daily Sales)")
        st.caption("A stress test: each line is a single forecast made on the last training day. Rolling 16-day results are in the Model Comparison tab.")
        fig = go.Figure()
        base = next(x for x in (arima_fc, sarima_fc, prophet_fc) if x is not None)
        if "date" in base.columns and "actual" in base.columns:
            fig.add_trace(go.Scatter(
                x=base["date"], y=base["actual"], name="Actual Daily Sales",
                line=dict(color="#0F172A", width=2.5)
            ))
        for name, fc, color in [
            (arima_name, arima_fc, "#64748B"),
            (sarima_name, sarima_fc, "#10B981"),
            ("Prophet", prophet_fc, "#8B5CF6"),
        ]:
            if fc is not None:
                y_col = "predicted" if "predicted" in fc.columns else "yhat"
                if y_col in fc.columns:
                    fig.add_trace(go.Scatter(
                        x=fc["date"], y=fc[y_col], name=name,
                        line=dict(color=color, width=2, dash="dash")
                    ))
        fig.update_layout(
            height=460, xaxis_title="Date", yaxis_title="National Daily Sales (Units)",
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
            margin=dict(l=20, r=20, t=50, b=20)
        )
        st.plotly_chart(fig, use_container_width=True)

    # ---------------------------------------------------------
    # Responsive Model Cards Layout
    # ---------------------------------------------------------
    st.subheader("🔬 Model Diagnostic Cards")

    # Card 1: ARIMA
    with st.container(border=True):
        header_col, badge_col = st.columns([3, 1])
        with header_col:
            st.markdown(f"### 1. {arima_name}")
            st.caption("Autoregressive Integrated Moving Average on national series without seasonal differencing.")
        with badge_col:
            st.markdown(
                "<div style='text-align: right;'><span style='background-color: #E2E8F0; color: #475569; "
                "padding: 6px 14px; border-radius: 9999px; font-weight: 600; font-size: 0.82rem; "
                "display: inline-block;'>Baseline</span></div>",
                unsafe_allow_html=True
            )
        
        m_c1, m_c2, m_c3 = st.columns(3)
        with m_c1:
            st.metric("MAE", f"{arima_metrics['mae']:,.0f}", help="Mean Absolute Error on national test window")
        with m_c2:
            st.metric("RMSE", f"{arima_metrics['rmse']:,.0f}", help="Root Mean Squared Error")
        with m_c3:
            st.metric("MAPE", f"{arima_metrics['mape']:.2f}%", help="Mean Absolute Percentage Error")

        with st.expander(f"📄 View {arima_name} Statsmodels Diagnostic Summary", expanded=False):
            if arima_summary:
                st.code(arima_summary, language=None)
            else:
                st.info(f"`{ARIMA_SUMMARY_PATH}` not found.")

    # Card 2: SARIMA
    with st.container(border=True):
        header_col, badge_col = st.columns([3, 1])
        with header_col:
            st.markdown(f"### 2. {sarima_name}")
            st.caption("Seasonal ARIMA with 7-day weekly periodicity capturing weekend demand lifts.")
        with badge_col:
            st.markdown(
                "<div style='text-align: right;'><span style='background-color: #DCFCE7; color: #166534; "
                "padding: 6px 14px; border-radius: 9999px; font-weight: 600; font-size: 0.82rem; "
                "display: inline-block;'>Seasonal Benchmark</span></div>",
                unsafe_allow_html=True
            )
        
        m_c1, m_c2, m_c3 = st.columns(3)
        with m_c1:
            st.metric("MAE", f"{sarima_metrics['mae']:,.0f}", delta=f"{(sarima_metrics['mae'] / arima_metrics['mae'] - 1) * 100:.1f}% vs ARIMA", delta_color="inverse", help="Mean Absolute Error on national test window")
        with m_c2:
            st.metric("RMSE", f"{sarima_metrics['rmse']:,.0f}", help="Root Mean Squared Error")
        with m_c3:
            st.metric("MAPE", f"{sarima_metrics['mape']:.2f}%", help="Mean Absolute Percentage Error")

        with st.expander(f"📄 View {sarima_name} Statsmodels Diagnostic Summary", expanded=False):
            if sarima_summary:
                st.code(sarima_summary, language=None)
            else:
                st.info(f"`{SARIMA_SUMMARY_PATH}` not found.")

    # Card 3: Prophet
    with st.container(border=True):
        header_col, badge_col = st.columns([3, 1])
        with header_col:
            st.markdown("### 3. Meta Prophet")
            st.caption("Decomposable Generalized Additive Model with trend, weekly and yearly seasonality, closure days and named national holidays.")
        with badge_col:
            st.markdown(
                "<div style='text-align: right;'><span style='background-color: #F3E8FF; color: #6B21A8; "
                "padding: 6px 14px; border-radius: 9999px; font-weight: 600; font-size: 0.82rem; "
                "display: inline-block;'>Decomposable Macro</span></div>",
                unsafe_allow_html=True
            )
        
        m_c1, m_c2, m_c3 = st.columns(3)
        with m_c1:
            st.metric("MAE", f"{prophet_metrics['mae']:,.0f}", delta=f"{(prophet_metrics['mae'] / arima_metrics['mae'] - 1) * 100:.1f}% vs ARIMA", delta_color="inverse", help="Mean Absolute Error on national test window")
        with m_c2:
            st.metric("RMSE", f"{prophet_metrics['rmse']:,.0f}", help="Root Mean Squared Error")
        with m_c3:
            st.metric("MAPE", f"{prophet_metrics['mape']:.2f}%", help="Mean Absolute Percentage Error")

        with st.expander("📄 View Prophet Model Configuration & Components", expanded=False):
            if prophet_summary:
                st.markdown(f"- **Growth Specification:** `{prophet_summary.get('growth', 'linear')}`")
                st.markdown(f"- **Active Seasonalities:** `{', '.join(prophet_summary.get('seasonalities', []))}`")
                st.markdown(f"- **Calendar Event Windows Modeled:** `{prophet_summary.get('n_holiday_dates', 'n/a')}`")
                st.markdown(f"- **Trend Changepoints:** `{prophet_summary.get('n_changepoints', 25)}`")
            else:
                st.info(f"`{PROPHET_SUMMARY_PATH}` not found.")
            try:
                st.image(PROPHET_IMG, use_container_width=True, caption="Prophet Trend, Weekly Seasonality, and Holiday Effects")
            except Exception:
                pass
