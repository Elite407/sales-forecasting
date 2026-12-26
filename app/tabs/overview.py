import streamlit as st
from ..config import MODEL_FEATURES
from ..data_loader import benchmark_summary, load_comparison, load_rolling, top_two_sentence

def render(df, model):
    bench = benchmark_summary()
    roll = bench["rolling_16_day"]
    st.header("Executive Project Overview")
    st.markdown(
        """
        Welcome to the **Corporación Favorita Sales Forecasting Showcase**. This enterprise-grade platform 
        combines classical statistical time series modeling, high-dimensional gradient-boosted decision trees, 
        Explainable AI (SHAP), and Generative AI reasoning to predict grocery demand across Ecuador's premier supermarket network.
        """
    )

    # ---------------------------------------------------------
    # 1. Architecture & Methodology Narrative
    # ---------------------------------------------------------
    st.subheader("🏛️ Dual-Track Architecture & Granularity Alignment")
    
    col_arch1, col_arch2 = st.columns([3, 2], gap="medium")
    with col_arch1:
        st.markdown(
            f"""
            Forecasting retail demand at scale requires addressing both macro trends and micro-level dynamics:
            
            - **Macro Top-Down Track**: Classical statistical models (**ARIMA**, **SARIMA**, **Meta Prophet**) 
              fit directly on the national aggregate time-series to capture trend and weekly seasonality; Prophet also models official holidays.
            - **Granular Bottom-Up Track**: A high-capacity **LightGBM** regressor modeling all **1,782 Store × Product Family** combinations 
              simultaneously using {len(MODEL_FEATURES)} engineered features (lagged sales, rolling averages, cyclical calendar encodings, and external shocks).
            - **Granularity-Consistent Evaluation**: Predictions from all 1,782 series are aggregated bottom-up:
            """
        )
        st.latex(r"\hat{Y}_{t}^{\text{nat}} = \sum_{s=1}^{54} \sum_{f=1}^{33} \hat{y}_{s,f,t}")
        st.markdown(
            f"""
            This aggregation puts every model on the same national scale. **The headline test** is {roll['forecasts']} rolling 16-day forecasts, the
            horizon the business needs, with the same past sales known to every model. {top_two_sentence(roll)}
            LightGBM also uses planned promotions, which the national models do not see. **One day ahead**, it reaches {bench['one_step']['mae']:,.0f}, but it then
            sees the previous day's real sales, so that number is not comparable with the others.
            """
        )

    with col_arch2:
        with st.container(border=True):
            st.markdown("##### 📌 Key Performance Highlights")
            for title, row in (("16 days ahead, rolling", roll), ("One day ahead", bench["one_step"]), (f"{bench['test_days']} days ahead, blind", bench["multi_step"])):
                st.markdown(f"**{title}**")
                st.markdown(f"- **Lowest MAE**: {row['mae']:,.0f} units/day ({row['wmape']:.1f}% WMAPE), {row['model'].split(' - ')[0]}")
                st.markdown(f"- **Seasonal naive**: {row['seasonal_naive_mae']:,.0f} units/day ({row['change_vs_naive_pct']:+.1f}%)")
                if title == "One day ahead":
                    st.markdown(f"- **{row['runner_up'].split(' (')[0]}**, the closest model: {row['runner_up_mae']:,.0f} units/day ({row['change_vs_runner_up_pct']:+.1f}%)")
                if "four_week_average_mae" in row:
                    st.markdown(f"- **4-week weekday average**, the stronger baseline: {row['four_week_average_mae']:,.0f} units/day ({row['change_vs_average_pct']:+.1f}%)")

    # ---------------------------------------------------------
    # 2. Dataset Summary & Store Distribution
    # ---------------------------------------------------------
    st.subheader("📦 Dataset Scope & Operational Footprint")
    
    d1, d2, d3, d4 = st.columns(4)
    with d1:
        with st.container(border=True):
            st.metric("Total Historical Volume", "1.07B+", help="All-time unit volume across Ecuador")
    with d2:
        with st.container(border=True):
            st.metric("Store Network", "54 Stores", help="Located in 22 Ecuadorian cities")
    with d3:
        with st.container(border=True):
            st.metric("Merchandise Breadth", "33 Families", help="From Staple Groceries to Automotive")
    with d4:
        with st.container(border=True):
            st.metric("Interactive Slice", f"{len(df):,} Rows", help="Test sample window for rapid browser exploration")

    # ---------------------------------------------------------
    # 3. Macroeconomic & Exogenous Shocks Timeline
    # ---------------------------------------------------------
    st.subheader("⚡ Macroeconomic & Exogenous Shocks")
    st.caption("What outside events did, and did not do, to national sales.")

    shock_col1, shock_col2, shock_col3 = st.columns(3)
    
    with shock_col1:
        with st.container(border=True):
            st.markdown("#### 🛢️ Oil Price Collapse (2014–2016)")
            st.caption("A long-run trend, not a short-run driver")
            st.write(
                "WTI Crude dropped from **above $105 in mid-2014 to below $30 in early 2016** while sales kept growing. The two long-run "
                "trends run in opposite directions, but weekly changes are unrelated (correlation about 0.01)."
            )

    with shock_col2:
        with st.container(border=True):
            st.markdown("#### 🌋 7.8M Earthquake (Apr 16, 2016)")
            st.caption("Humanitarian Relief Spike")
            st.write(
                "A devastating earthquake struck Manabí/Esmeraldas. Immediate humanitarian response caused "
                "a measured **+17–45% lift** in GROCERY I, BEVERAGES and CLEANING over the pre-quake baseline."
            )

    with shock_col3:
        with st.container(border=True):
            st.markdown("#### 💵 Paydays and the Start of the Month")
            st.caption("A strong 1st, a small rise after the 15th")
            st.write(
                "Ecuadorian public and private sector salaries disburse on the 15th and end of each month, "
                "but the two paydays differ. Sales are about **28% higher on the 1st** than mid-month and fade over the next days, "
                "and only about 6% higher on the 16th (same weekday and month)."
            )

    # ---------------------------------------------------------
    # 4. Head-to-Head Model Benchmark Table
    # ---------------------------------------------------------
    st.subheader("🏆 National Head-to-Head Model Benchmark")
    st.markdown("**Rolling 16-day forecasts** (every model knows the same past sales)")
    st.dataframe(load_rolling(), use_container_width=True, hide_index=True)
    st.markdown(f"**One day ahead, and one {bench['test_days']}-day forecast**")
    st.dataframe(load_comparison(), use_container_width=True)

    # ---------------------------------------------------------
    # 5. Interactive Dashboard Navigation Guide
    # ---------------------------------------------------------
    st.subheader("🧭 Interactive Dashboard Navigation Guide")
    
    g_col1, g_col2 = st.columns(2)
    with g_col1:
        with st.container(border=True):
            st.markdown("##### 🔎 Forecast Explorer (Tab 1)")
            st.write("Drill down into any of the 1,782 Store × Product Family series with date range filtering and CSV export.")
            
            st.markdown("##### 🗂️ Category Trends (Tab 2)")
            st.write("Compare multi-family performance summed across all stores with automatic AI trend summarization.")

            st.markdown("##### 📐 Classical Models (Tab 3)")
            st.write("Inspect national time-series fits for ARIMA, SARIMA, and Prophet alongside statistical diagnostic summaries.")

    with g_col2:
        with st.container(border=True):
            st.markdown("##### 🧠 SHAP Explainer (Tab 4)")
            st.write("Understand feature importance rankings and inspect local waterfall attribution for sales anomalies.")

            st.markdown("##### 📊 Model Comparison (Tab 5)")
            st.write("Review cross-model evaluation metrics and inspect feature importance and seasonal decomposition plots.")

            st.markdown("##### 🤖 GenAI Analyst (Tab 6)")
            st.write("Engage with an autonomous conversational agent powered by Gemini with real-time tool calling.")
