import os

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from ..config import FAMILY_NAMES, MODEL_FEATURES, REPO_ROOT
from ..data_loader import load_csv_artifact

REPORTS = os.path.join(REPO_ROOT, "reports")
STORE_LEVEL_PATH = os.path.join(REPORTS, "store_level_forecasts.csv")

# column -> (name, colour, dash). Colours were checked for colour-blind readers; the dash is a second cue.
# No sixth colour passes that check, so the two simple baselines share grey and differ by their dash.
MODELS = {
    "lightgbm": ("LightGBM", "#D97706", "solid"),
    "sarima": ("SARIMA", "#0D9488", "dash"),
    "prophet": ("Prophet", "#BE185D", "dashdot"),
    "arima": ("ARIMA", "#1D4ED8", "dot"),
    "weekday_average": ("4-week weekday average", "#94A3B8", "solid"),
    "seasonal_naive": ("Same day last week", "#94A3B8", "dash"),
}
NATIONAL_FILES = {"lightgbm": "lgbm", "sarima": "sarima", "prophet": "prophet", "arima": "arima",
                  "weekday_average": "weekday_average", "seasonal_naive": "seasonal_naive"}


def national_forecasts():
    """Every model's rolling 16-day forecasts of total sales, one row per day."""
    table = None
    for column, name in NATIONAL_FILES.items():
        part = load_csv_artifact(os.path.join(REPORTS, f"{name}_rolling16.csv"))
        if part is None:
            continue
        if table is None:
            table = part[["date", "actual"]].copy()
        table = table.merge(part[["date", "predicted"]].rename(columns={"predicted": column}), on="date", how="left")
    return table


def store_forecasts(df, model):
    """Every model's forecast for every store, product and day in the loaded window."""
    X = df[MODEL_FEATURES].apply(pd.to_numeric, errors="coerce").astype(float)
    ok = X.notna().all(axis=1)
    table = df.loc[ok, ["date", "store_nbr", "family", "sales", "sales_lag_7"]].rename(
        columns={"sales": "actual", "sales_lag_7": "seasonal_naive"})
    table["lightgbm"] = model.predict(X[ok].values)
    classical = load_csv_artifact(STORE_LEVEL_PATH)
    if classical is not None:
        table = table.merge(classical, on=["store_nbr", "family", "date"], how="left")
    return table


def error_table(table, columns):
    """Average errors per model, best first, on the days where every model has a forecast."""
    rows = table.dropna(subset=columns)
    actual, total = rows["actual"], rows["actual"].sum()
    out = []
    for c in columns:
        err = rows[c] - actual
        out.append({
            "Model": MODELS[c][0],
            "MAE": err.abs().mean(),
            "Error, % of sales": err.abs().sum() / total * 100 if total > 0 else np.nan,
            "RMSE": np.sqrt((err ** 2).mean()),
            "Average over (+) or under (−)": err.mean(),
        })
    return pd.DataFrame(out).sort_values("MAE", ignore_index=True)


def _show(table, title, key, file_name, days_shown=None):
    """Model picker, date slider, chart, error table and download for one set of forecasts."""
    available = [c for c in MODELS if c in table.columns]
    chosen = st.multiselect(
        "Models to show", available, default=available, format_func=lambda c: MODELS[c][0], key=f"{key}_models")
    # A model without a forecast here stays selected, so it is back when another store is picked.
    chosen = [c for c in chosen if table[c].notna().any()]
    first, last = table["date"].min().date(), table["date"].max().date()
    start = max(first, last - pd.Timedelta(days=days_shown - 1)) if days_shown else first
    if first < last:
        lo, hi = st.slider("📅 Dates", min_value=first, max_value=last, value=(start, last), key=f"{key}_dates")
        shown = table[table["date"].dt.date.between(lo, hi)]
    else:
        shown = table
    if shown.empty:
        st.info("No data in the selected date range.")
        return

    fig = go.Figure()
    for c in reversed(chosen):  # the first model is drawn last, so it stays on top
        name, color, dash = MODELS[c]
        fig.add_trace(go.Scatter(x=shown["date"], y=shown[c], name=name, mode="lines",
                                 line=dict(color=color, width=2, dash=dash), hovertemplate="%{y:,.0f}"))
    fig.add_trace(go.Scatter(x=shown["date"], y=shown["actual"], name="Actual sales", mode="lines",
                             line=dict(color="#0F172A", width=3), hovertemplate="%{y:,.0f}"))
    fig.update_layout(
        title=title, height=470, hovermode="x unified", yaxis_title="Daily sales", yaxis_rangemode="tozero",
        legend=dict(orientation="h", yanchor="top", y=-0.12, x=0, traceorder="reversed"),
        margin=dict(l=20, r=20, t=50, b=20))
    st.plotly_chart(fig, use_container_width=True, key=f"{key}_chart")

    if chosen:
        errors = error_table(shown, chosen)
        days = len(shown.dropna(subset=chosen))
        st.markdown(f"**Errors on the {days} days shown, lowest first**")
        st.dataframe(errors.style.format({c: "{:,.1f}" for c in errors.columns if c != "Model"}, na_rep="–"),
                     use_container_width=True, hide_index=True)
    st.download_button(
        "⬇️ Download these forecasts (CSV)", key=f"{key}_download", file_name=file_name, mime="text/csv",
        data=shown[[c for c in ("date", "store_nbr", "family", "actual") if c in shown] + chosen].to_csv(index=False).encode("utf-8"))


def _render_national():
    st.caption(
        "Total sales of all 54 stores. Every line is a chain of 16-day forecasts, and all models know the same past "
        "sales at the start of each 16 days. LightGBM also sees planned promotions.")
    table = national_forecasts()
    if table is None:
        st.info("The national forecast files are missing.")
        return
    _show(table, "All stores: 16-day forecasts against actual sales", "national", "national_16_day_forecasts.csv", days_shown=80)


def _render_store(df, model):
    col1, col2 = st.columns(2)
    with col1:
        store = st.selectbox("Store number", sorted(df["store_nbr"].unique()), key="explore_store")
    with col2:
        family = st.selectbox(
            "Product family", sorted(df["family"].unique()),
            format_func=lambda code: FAMILY_NAMES.get(code, f"Family {code}"), key="explore_family")
    try:
        st.query_params["store"] = store
        st.query_params["family"] = family
    except Exception:
        pass  # Fallback for older Streamlit versions

    subset = df[(df["store_nbr"] == store) & (df["family"] == family)].sort_values("date")
    table = store_forecasts(subset, model) if not subset.empty else subset
    if table.empty:
        st.warning("No data available for this store and product in the current window.")
        return
    st.caption(
        "LightGBM, ARIMA and SARIMA forecast one day ahead: they know the real sales up to the day before. **Prophet** "
        "does not use recent sales, so its line was made once, before the first day shown.")
    if "arima" not in table.columns:
        st.info("The ARIMA, SARIMA and Prophet forecasts for single stores are not available yet.")
    else:
        gaps = [MODELS[c][0] for c in ("sarima", "prophet", "arima") if table[c].isna().all()]
        if gaps:
            st.info(f"No forecast from {', '.join(gaps)}: this store has sold this product on too few days to fit it.")
    _show(table, f"Store {store}, {FAMILY_NAMES.get(family, f'Family {family}')}", "store",
          f"forecast_store{store}_family{family}.csv")


def render(df, model):
    st.header("Forecast Explorer")
    level = st.radio("What to forecast", ["One store and product", "All stores together"], horizontal=True, key="explore_level")
    if level == "All stores together":
        _render_national()
    else:
        _render_store(df, model)
