# Resume Bullets & Interview Defense Cheat Sheet

This guide equips you with exact, high-impact resume bullet points and crisp technical answers for the 4 core architectural trade-offs in this project. Memorize these explanations so you can speak about them effortlessly in any technical interview.

---

## Part 1: Resume Bullet Points (Copy & Paste Ready)

Use 3 to 4 of these tailored bullets under your Projects section:

### Option A: Machine Learning & Time-Series Focused
- **Retail Demand Forecasting & Explainable AI Pipeline** | *Python, LightGBM, Statsmodels, Prophet, SHAP, Streamlit*
  - Engineered an end-to-end forecasting pipeline across **3.4M transaction records** (54 stores, 33 families), constructing 23 leakage-safe lag, rolling, and cyclical features.
  - Resolved the time-series granularity mismatch fallacy via **bottom-up aggregation** ($\sum \hat{y}_{s,f,t}$), achieving a **5.42% national MAPE (43,947 MAE)** and outperforming classical SARIMA baselines by **49.3%**.
  - Quantified macroeconomic demand shocks, including a **+300% surge** post-2016 Ecuador earthquake and a **+14.8% sales lift** during bi-monthly public sector paydays (*quincena*).
  - Deployed SHAP TreeExplainer to attribute feature gain, isolating 7-day autoregressive lags and promotional intensity as primary drivers of sales variance.

### Option B: Applied GenAI & Full-Stack ML Focused
- **Enterprise Forecasting System with GenAI Decision Agent** | *Python, LightGBM, Google Gemini 2.5 Flash, SHAP, Streamlit*
  - Developed a dual-track forecasting engine benchmarking ARIMA, SARIMA, Meta Prophet, and LightGBM across 1,782 granular retail time series.
  - Implemented an autonomous **Gemini 2.5 Flash** agent using **10 custom function-calling tools** to run multi-dimensional aggregations, scan network anomalies, and execute live counterfactual what-if simulations on the trained booster.
  - Optimized LLM token consumption by intercepting and stripping structured chart payloads (`_chart`) from API response context, rendering dynamic Plotly charts directly in the Streamlit UI.
  - Built a zero-dependency lexical retrieval engine using **TF-IDF** over domain facts, eliminating vector database overhead for static, keyword-heavy context.

---

## Part 2: The 4 Core Interview Defense Answers

When an interviewer asks about this project, they will test your understanding of your architectural choices. Here is how to answer each one directly and authoritatively:

---

### Trade-Off 1: Why comparing row-level LightGBM MAE to national-level SARIMA MAE is a granularity mismatch, and how bottom-up summation fixes it

> **Interviewer Question:** *"Your table compares LightGBM against SARIMA and ARIMA. Were they trained on the exact same target?"*

**Your Answer:**
> *"No, and that distinction is the foundation of the project. Classical models like SARIMA and Prophet are computationally intractable to fit individually across 1,782 separate store-by-family time series, so they are typically fitted to the aggregated national daily total (1 macro series averaging 700k–1M units/day).*
>
> *LightGBM, however, is trained at the granular row level (store $\times$ family $\times$ day) where volume is only 200–500 units/day. Comparing a row-level LightGBM MAE of 1.47 or 300 units directly against a national SARIMA MAE of 86,600 is an invalid comparison—they operate on completely different orders of magnitude.*
>
> *To create a mathematically sound, apples-to-apples benchmark, I used **bottom-up aggregation**: for each test date $t$, I summed all 1,782 granular LightGBM predictions to form the national total: $\hat{Y}_{t}^{\text{nat}} = \sum_{s=1}^{54} \sum_{f=1}^{33} \hat{y}_{s,f,t}$.*
>
> *When aggregated bottom-up, LightGBM achieves a national MAE of **43,947 (5.42% MAPE)**, cutting SARIMA's error (**86,618 MAE**) in half. Bottom-up wins because it preserves local store and family promotional dynamics, and uncorrelated errors cancel out across stores during summation ($\text{Var}(\sum \epsilon_i) = \sum \text{Var}(\epsilon_i)$)."*

---

### Trade-Off 2: Why TF-IDF beats a Vector Database for this RAG pipeline

> **Interviewer Question:** *"Why did you use TF-IDF for your knowledge base instead of a modern vector database like Pinecone, Chroma, or Milvus with dense embeddings?"*

**Your Answer:**
> *"Because using a vector database here would have been unnecessary engineering overhead. Our domain knowledge base consists of 16 specific, factual macroeconomic rules—such as the April 16, 2016 earthquake, the 2014–2016 WTI crude oil crash, and the bi-monthly 15th and month-end quincena paydays.*
>
> *In this domain, queries are keyword-critical (e.g., 'earthquake', 'oil price', 'payday'). Dense embeddings often introduce false semantic similarities—retrieving tangentially related text while missing exact historical event markers. Lexical search via **TF-IDF with cosine similarity** guarantees exact keyword retrieval.*
>
> *Furthermore, TF-IDF runs in memory via `scikit-learn` in under 2 milliseconds, requires zero external API calls or GPU compute, and adds zero third-party infrastructure dependencies. When you have a focused set of domain facts, TF-IDF provides deterministic retrieval with no operational bloat."*

---

### Trade-Off 3: Why LightGBM over XGBoost or CatBoost

> **Interviewer Question:** *"Why did you select LightGBM as your primary gradient boosting library instead of XGBoost?"*

**Your Answer:**
> *"Three reasons: training speed, memory consumption, and native categorical handling on a multi-million-row tabular dataset.*
>
> *1. **Histogram-based Binning & Leaf-Wise Growth:** Corporación Favorita has over 3 million rows. LightGBM discretizes continuous features into 256 discrete bins and grows trees leaf-wise (best-first) rather than level-wise (depth-first). This makes training 4 to 8 times faster than standard XGBoost while maintaining or improving accuracy.*
> *2. **Memory Footprint:** LightGBM stores integer bin indices rather than continuous float pointers, drastically reducing RAM usage—which was vital when performing rolling cross-validation across 1,782 series.*
> *3. **Native Categorical Features:** We have high-cardinality categorical variables like `store_nbr` (54) and `family` (33). LightGBM handles categorical splits natively by sorting histograms based on the target value, avoiding the sparsity, memory explosion, and overfitting of one-hot encoding."*

---

### Trade-Off 4: How your GenAI tool-calling loop works and saves tokens

> **Interviewer Question:** *"How does your Gemini GenAI agent actually query the data and render charts? What was your architecture for tool calling?"*

**Your Answer:**
> *"I implemented a multi-turn client-side tool execution loop using Google's `google-genai` SDK and `gemini-2.5-flash`:*
>
> *1. **Tool Registration:** I defined 10 native Python tools (`query_sales_summary`, `simulate_what_if`, `get_shap_drivers`, etc.) and registered their parameter types using `FunctionDeclaration` schemas.*
> *2. **Autonomous Routing:** When a user asks a question, Gemini inspects the schemas and returns a `FunctionCall` part specifying the tool name and arguments (e.g., calling `simulate_what_if` with `store=3`, `family='GROCERY I'`, `promo_lag_1=50`).*
> *3. **Local Execution & Interception:** My backend executes the corresponding Python function locally against the in-memory pandas feature store or the loaded `lgbm_model.pkl` booster.*
> *4. **Token Optimization & Chart Decoupling:** Many tools generate structured visualization specs (types, axes, data points). If we sent these large visual JSON structures back into Gemini's context window, it would waste tokens and increase latency. Instead, my loop **intercepts and strips the `_chart` payload** from the tool output before packing it into the `FunctionResponse` sent to Gemini.*
> *5. **Hybrid Rendering:** Gemini receives only the raw numerical results to formulate its strategic reasoning, while the Streamlit UI consumes the intercepted `_chart` payload to render an interactive Plotly figure directly in the chat timeline."*

---

### Part 3: The Bonus "Senior Trap" — Answering the Multi-Step Horizon Question

> **Interviewer Question:** *"Your LightGBM model uses `sales_lag_1`. If you have to forecast 14 days into the future, how do you handle day 2 through 14 when yesterday's sales aren't known yet?"*

**Your Answer:**
> *"That is the classic **exposure bias and recursive error accumulation problem** in autoregressive models. In my current evaluation window, I benchmarked 1-step-ahead tracking.*
>
> *In production, you have two choices:*
> *1. **Recursive Forecasting:** You feed the predicted $\hat{y}_{t+1}$ back in as the input for `sales_lag_1` and update rolling statistics. However, error accumulates exponentially over time, and the tree suffers from distribution shift because it was trained on pristine actuals, not noisy predictions.*
> *2. **Direct Horizon Forecasting:** The superior industrial approach is to train direct models or enforce a lag cutoff: the lowest lag used is `sales_lag_14`, allowing you to forecast the entire 14-day horizon simultaneously using only features known at time $t_0$, completely eliminating recursive error drift.*
>
> *I documented this exact trade-off along with Conformal Prediction uncertainty bands in our architectural roadmap (`FORECASTING_DILEMMAS_AND_ROADMAP.md`)."*
