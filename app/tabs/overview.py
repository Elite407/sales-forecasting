import streamlit as st
from ..config import MODEL_FEATURES
from ..data_loader import benchmark_summary, load_comparison

def render(df, model):
    bench = benchmark_summary()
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
              fit directly on the national aggregate time-series to capture national seasonality, macroeconomic oil shocks, and official holidays.
            - **Granular Bottom-Up Track**: A high-capacity **LightGBM** regressor modeling all **1,782 Store × Product Family** combinations 
              simultaneously using {len(MODEL_FEATURES)} engineered features (lagged sales, rolling averages, cyclical calendar encodings, and external shocks).
            - **Granularity-Consistent Evaluation**: Predictions from all 1,782 series are aggregated bottom-up:
            """
        )
        st.latex(r"\hat{Y}_{t}^{\text{nat}} = \sum_{s=1}^{54} \sum_{f=1}^{33} \hat{y}_{s,f,t}")
        st.markdown(
            f"""
            This aggregation puts every model on the same national scale and the same {bench['test_days']}-day window.
            **{bench['best_model']}** has the lowest MAE at {bench['best_mae']:,.0f}, against {bench['lgbm_one_step_mae']:,.0f} for LightGBM one step ahead.
            One-step forecasts see true sales up to the previous day; ARIMA, SARIMA and Prophet forecast the whole window blind.
            """
        )

    with col_arch2:
        with st.container(border=True):
            st.markdown("##### 📌 Key Performance Highlights")
            st.markdown(f"- **Best Model**: {bench['best_model']}")
            st.markdown(f"- **National MAE**: **{bench['best_mae']:,.0f} units/day** ({bench['best_wmape']:.1f}% WMAPE)")
            st.markdown(f"- **Seasonal Naive MAE**: {bench['seasonal_naive_mae']:,.0f} units/day")
            st.markdown(f"- **Change vs Seasonal Naive**: **{bench['change_vs_naive_pct']:.1f}%**")
            st.markdown(f"- **LightGBM MAE**: {bench['lgbm_one_step_mae']:,.0f} one-step, {bench['lgbm_recursive_mae']:,.0f} multi-step")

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
            st.metric("Store Network", "54 Stores", help="Located in 17 Ecuadorian cities")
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
    st.caption("Ecuador's dollarized economy is uniquely sensitive to external commodity cycles and natural disasters.")

    shock_col1, shock_col2, shock_col3 = st.columns(3)
    
    with shock_col1:
        with st.container(border=True):
            st.markdown("#### 🛢️ Oil Price Collapse (2014–2015)")
            st.caption("Macroeconomic Contraction")
            st.write(
                "WTI Crude dropped from **$105/bbl to $30/bbl**, reducing fiscal revenues and "
                "dampening consumer purchasing power across non-essential retail categories."
            )

    with shock_col2:
        with st.container(border=True):
            st.markdown("#### 🌋 7.8M Earthquake (Apr 16, 2016)")
            st.caption("Humanitarian Relief Spike")
            st.write(
                "A devastating earthquake struck Manabí/Esmeraldas. Immediate humanitarian response caused "
                "a measured **+20–45% lift** in GROCERY I, BEVERAGES and CLEANING over the pre-quake baseline."
            )

    with shock_col3:
        with st.container(border=True):
            st.markdown("#### 💵 Quincena Paydays (15th & EOM)")
            st.caption("Biweekly Liquidity Influx")
            st.write(
                "Ecuadorian public and private sector salaries disburse on the 15th and end of each month, "
                "generating sharp, recurring **biweekly retail demand spikes** across all 54 stores."
            )

    # ---------------------------------------------------------
    # 4. Head-to-Head Model Benchmark Table
    # ---------------------------------------------------------
    st.subheader("🏆 National Head-to-Head Model Benchmark")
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
