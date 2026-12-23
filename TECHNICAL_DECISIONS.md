# Technical Decisions

This document outlines the key architectural and engineering decisions made during the development of the Corporación Favorita Sales Forecasting project. These decisions reflect a deliberate balance between performance, maintainability, and user experience.

## 1. Why LightGBM over XGBoost?

For the core machine learning model, LightGBM was chosen over XGBoost (and other tree-based ensembles) for the practical reasons below. The two were not benchmarked against each other in this project, so this is a judgement, not a measured result:

*   **Training Speed on Large Datasets:** The Corporación Favorita dataset contains millions of rows. LightGBM's histogram-based algorithm and leaf-wise (best-first) tree growth strategy are designed for fast training on tables of this size.
*   **Memory Efficiency:** LightGBM stores binned feature values, which keeps memory use low on 3 million rows.
*   **Robust Global Model over Engineered Features:** The production model is a single *global* LightGBM trained on engineered **numeric** features — autoregressive lags, rolling-window statistics, cyclical calendar harmonics, payday/holiday/closure/earthquake flags, oil price and promotion signals. It does **not** pass the raw high-cardinality categoricals (`store_nbr`, `family`, `city`) as native `categorical_feature`s; series identity enters indirectly through each series' own lag and rolling history. LightGBM's histogram-based, leaf-wise training keeps this high-volume numeric feature set fast and memory-cheap to fit, and its tree splits are invariant to monotone scaling. (Label encoders are saved in `notebooks/01` should categorical splits be added later, but the shipped model leaves `categorical_feature` unset.)

## 2. Why TF-IDF for RAG instead of Vector Embeddings?

The Generative AI Analyst feature utilizes Retrieval-Augmented Generation (RAG) to ground its responses in a factual knowledge base. I opted for TF-IDF (Term Frequency-Inverse Document Frequency) over dense vector embeddings (e.g., OpenAI embeddings, SentenceTransformers):

*   **Highly Specific, Keyword-Driven Domain:** The knowledge base consists of specific historical facts (e.g., "April 16, 2016 earthquake", "WTI oil prices"). Lexical search via TF-IDF (word endings are trimmed, so "payday" also finds "paydays") excels at retrieving these specific facts based on user queries, often outperforming semantic search which might retrieve tangentially related but factually useless context.
*   **Zero-Dependency & Lightweight:** Implementing TF-IDF via `scikit-learn` requires no external API calls, no GPU acceleration, and adds virtually zero latency to the chat loop. It avoids the overhead of provisioning a vector database (like Pinecone or Milvus) for a relatively small and static set of domain rules.

## 3. Why Streamlit over Gradio or a Custom Frontend?

The interactive dashboard was built using Streamlit rather than Gradio or a custom React/FastAPI stack:

*   **Complex Layout Control:** Streamlit provides superior layout primitives (tabs, sidebars, multi-column layouts) which are essential for building a comprehensive, multi-view analytical dashboard. Gradio is often better suited for simpler, single-purpose ML model demonstrations.
*   **State Management:** The dashboard requires complex state management, particularly for the Generative AI chat interface and dynamic filtering (e.g., updating URL query parameters based on user selections). Streamlit's `st.session_state` and native query parameter handling make this straightforward.
*   **Rapid Iteration for Data Apps:** Streamlit's execution model (rerunning the script top-to-bottom on interaction) pairs perfectly with `st.cache_data` and `st.cache_resource`, allowing for rapid iteration on the data visualization and modeling logic without managing complex frontend/backend API contracts.

## 4. Why Aggregate LightGBM for Comparison?


Classical statistical models (ARIMA, SARIMA, Prophet) are typically trained on aggregated, top-level time series (e.g., National daily sales) because fitting them at the granular store-item level is computationally prohibitive and often excessively noisy. LightGBM, however, thrives on granular row-level data.

To put every model on the same scale, LightGBM's row-level predictions must be aggregated to the National level before computing error metrics (MAE, RMSE, MAPE) for head-to-head comparison against the classical baselines. Comparing row-level LightGBM errors directly to National-level ARIMA errors is a granularity mismatch that invalidates the evaluation.

Matching the scale is not enough. One day ahead, LightGBM sees the previous day's real sales. The headline benchmark therefore uses rolling 16-day forecasts, where LightGBM has to reuse its own predictions and every model knows the same past sales: LightGBM 56,687 MAE, SARIMA 80,323, Prophet 84,081. See `reports/rolling_16day_benchmark.csv`.
