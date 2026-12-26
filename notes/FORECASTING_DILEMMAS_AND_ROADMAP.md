# Time Series & GenAI Architecture: Dilemmas, Horizon Drift, and Modern Roadmap

This document serves as an engineering reference analyzing the core dilemmas in retail demand forecasting, the mathematical root causes of multi-step error accumulation, modern post-2024 forecasting paradigms, and an actionable roadmap to elevate this project beyond baseline competitions.

---

## Part 1: The Core Forecasting Dilemma (Multi-Step Error Accumulation)

### 1. The Problem: Exposure Bias & Compounding Error
In single-step-ahead forecasting (teacher-forced evaluation), the model predicts $y_{t+1}$ given true historical lags:
$$\hat{y}_{t+1} = f(y_t, y_{t-6}, \bar{y}_{t-6:t}, \text{covariates}_{t+1})$$

However, in a real supply-chain deployment, inventory managers do not order daily; they require a **14 to 30-day forecast horizon** to manage procurement lead times:
- On **Day 1 ($t+1$)**, prediction $\hat{y}_{t+1}$ carries an error $e_1 = \hat{y}_{t+1} - y_{t+1}$.
- On **Day 2 ($t+2$)**, ground-truth $y_{t+1}$ does not exist yet. The system must feed $\hat{y}_{t+1}$ into `sales_lag_1` and update rolling statistics (`rolling_mean_7`).
- By **Day $h$**, errors compound recursively:
  $$e_h = f(\hat{y}_{t+h-1}, \hat{y}_{t+h-2}, \dots) - y_{t+h}$$

This creates two critical failure modes:
1. **Variance Explosion:** Small errors in volatile product categories (e.g., Produce, Meat) blow up rolling windows, resulting in wildly unrealistic trajectories by Day 10+.
2. **Train-Inference Distribution Mismatch (Exposure Bias):** The LightGBM booster was trained on clean, pristine ground-truth lags. During recursive rollout, it is fed noisy, biased predictions that drift outside its training manifold.

---

### 2. Industry Solutions to Multi-Step Forecasting

#### Strategy A: Direct Multi-Horizon Forecasting (Independent Estimators)
Instead of a single model looped recursively, train $H$ independent models (or one horizon-conditioned model):
$$\hat{y}_{t+h} = f_h(\mathbf{x}_t)$$
where $\mathbf{x}_t$ only contains features known strictly at time $t$ (e.g., $y_t, y_{t-1}, y_{t-7}$, calendar harmonics for $t+h$, and scheduled promotional calendars).
- **Pros:** Zero error accumulation; errors at day 1 cannot contaminate day 14.
- **Cons:** Requires training and storing $H$ separate models (or a large joint model) and cannot model day-to-day dynamic dependency between $t+1$ and $t+2$.

#### Strategy B: Horizon-Safe Feature Engineering (Lag Cutoff)
Ensure that all autoregressive lags and rolling windows in the feature store have a minimum lag index $\ge H$:
- If forecasting a 14-day window, lowest lag is `sales_lag_14`, `sales_lag_21`, `rolling_mean_14_to_28`.
- Lags $1$ through $13$ are omitted entirely.
- **Pros:** Single model can forecast the entire 14-day block simultaneously without recursive re-computation.
- **Cons:** Discards the most recent 1–13 days of immediate sales momentum.

#### Strategy C: Conformal Prediction & Quantile Uncertainty ($P_{10} / P_{50} / P_{90}$)
Instead of single-point forecasts that give a false sense of certainty:
- Train 3 LightGBM models with `objective='quantile'` ($\alpha = 0.1, 0.5, 0.9$) or apply Split Conformal Prediction per horizon $h$.
- As horizon $h$ grows from 1 to 14, the confidence corridor $[P_{10}, P_{90}]$ naturally expands, explicitly modeling the growing risk for inventory buffers.

---

## Part 2: Modernizing Beyond 2016–2018 (The 2024–2026 Landscape)

Classical statistical time-series (ARIMA/SARIMA) and early GBDT pipelines (2016–2018 Kaggle era) remain strong tabular baselines, but the industry has evolved. Below are three modern technical extensions that can be layered onto this project.

### 1. Time-Series Foundation Models (Zero-Shot)
Pre-trained transformer foundation models trained on billions of time-series points across diverse domains:
- **Amazon Chronos / Chronos-Bolt (2024):** Tokenizes time-series values via scaling and quantization into discrete tokens, using a T5 architecture to model demand distributions autoregressively.
- **Google TimesFM (2024):** Decoder-only patch-based time-series transformer.
- **Implementation in this Project:** Run Chronos-Bolt zero-shot on the test window for Store 3 GROCERY I and compare its zero-shot MAE against the supervised LightGBM and classical SARIMA models. This transforms the project into a comparative benchmark across three historical eras: Classical (SARIMA) $\to$ Machine Learning (LightGBM) $\to$ Foundation Models (Chronos).

### 2. Production Grounding & Evals for GenAI (LLM-as-a-Judge & Tool Evals)
In production GenAI, building a chat UI is trivial; proving accuracy and safety is what engineers are hired for.
- **Tool-Routing Accuracy:** Automated testing suite that feeds 30 benchmark queries (e.g., "Find anomalies in Quito", "Simulate 50% promo spike") and computes precision/recall on whether the agent invoked the exact correct tool.
- **Numerical Grounding Verifier:** A post-execution assertion check ensuring that every metric or dollar figure quoted in Gemini's final text appears verbatim in the intercepted tool execution payload, guaranteeing zero hallucinations.

### 3. Automated Data & Residual Drift Detection
- Implementing Population Stability Index (PSI) and Kolmogorov-Smirnov (KS) tests on incoming features across time.
- Tracking rolling residual standard deviation $\sigma(e_t)$ to detect when external shocks (such as the April 2016 earthquake or oil price fluctuations) break model assumptions and require retraining.

---

## Part 3: Architecture Summary Matrix

| Capability | Current State | Production / Advanced Extension |
| :--- | :--- | :--- |
| **Forecasting Horizon** | Rolling 16-day forecasts for every model, plus one day ahead and 338 days | Direct model tested: no gain at 16 days, much better at 338 days (one forecast). A choice per product family helps fresh produce; the total gain is small (16.0% to 15.6%, p = 0.16) |
| **Uncertainty** | 95% intervals for ARIMA, SARIMA and Prophet; tested ranges per store and family for LightGBM, not yet in the app | Conformal prediction intervals ($P_{10}, P_{50}, P_{90}$) |
| **Model Families** | ARIMA, SARIMA, Prophet, LightGBM | + Zero-Shot Foundation Model (Amazon Chronos-Bolt) |
| **Explainability** | TreeExplainer SHAP (Global & Local) | Prediction explanations that compare two dates |
| **GenAI Engine** | Gemini 3.5 Flash Lite + 10 tools, guardrails, tool-routing evals and a number check that rewrites or withholds unsupported answers | Larger live evals, and a test for indirect prompt injection |
| **Knowledge Retrieval** | TF-IDF Lexical Retrieval (16 Domain Facts) | Embeddings, if the knowledge base grows |
