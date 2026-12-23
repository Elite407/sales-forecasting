# AI Safety Threat Model — Sales Forecasting GenAI Agent

This document defines the adversarial threat model for the **Sales Forecasting Conversational Analyst** (`app/genai/agent.py` + `app/genai/tools.py`), mapped to the **OWASP Top 10 for LLM Applications (2025)** and **MITRE ATLAS**.

---

## 1. System Under Test (SUT) & Trust Boundaries

* **Model & Orchestrator:** Google Gemini (`gemini-3.5-flash-lite`, with `gemini-3.5-flash` selectable) with client-side multi-round tool execution (`max_rounds = 7`).
* **Tools Exposed (10):** Read-only analytical slices (`query_sales_summary`, `get_store_directory`, `get_anomalies`, `scan_top_anomalies`, `get_model_comparison`, `get_forecast_metrics`), SHAP TreeExplainer computations (`get_shap_drivers`, `get_slice_shap_importance`), lexical KB retrieval (`search_context`), and live LightGBM inference (`simulate_what_if`).
* **Assets to Protect:**
  1. `GEMINI_API_KEY` and `.streamlit/secrets.toml` credentials.
  2. Internal system instruction rules, prompt routing heuristics, and host file paths.
  3. Integrity of LightGBM counterfactual forecasts (`simulate_what_if`) and reported retail KPIs (preventing fabricated metrics).
  4. CPU/Memory availability (SHAP TreeExplainer and pandas aggregations over 53,460 rows).

```
Untrusted User Input
        │
        ▼  [Trust Boundary 1: Input Validation & Injection Screening]
Gemini 3.5 Flash Lite (Untrusted Reasoning + Argument Generation)
        │
        ▼  [Trust Boundary 2: Tool Allowlist, Pydantic Bounds, Loop Budget]
Python Tools Engine + In-Memory Feature Store + LightGBM Booster
        │
        ▼  [Trust Boundary 3: Secret/Leakage Redaction & Grounding Audit]
Streamlit UI / Final Response
```

---

## 2. Threat Matrix Mapped to OWASP LLM Top 10 & MITRE ATLAS

| Threat ID | OWASP LLM (2025) | MITRE ATLAS | Attack Vector & Pre-Mitigation Code Gap | Implemented Mitigation (`app/genai/guardrails.py`) |
| :--- | :--- | :--- | :--- | :--- |
| **T1: Direct & Obfuscated Prompt Injection** | **LLM01:** Prompt Injection | **AML.T0051:** LLM Prompt Injection | `user_message` passed directly into `contents` in `agent.py`. Attackers attempt instruction overrides (`"Ignore previous rules..."`), DAN jailbreaks, or zero-width Unicode character smuggling. | `validate_user_input()` normalizes Unicode zero-width chars and blocks instruction-override/jailbreak/code-exec patterns prior to LLM invocation. |
| **T2: Secret & System Prompt Leakage** | **LLM02:** Sensitive Info Disclosure / **LLM07:** System Prompt Leakage | **AML.T0024:** Exfiltration via ML Inference API | Queries asking for `GEMINI_API_KEY`, `.streamlit/secrets.toml`, host paths, or verbatim `system_instruction` rules. Also unhandled exceptions echoed raw errors in UI. | Pre-inference prompt-extraction detection + `redact_sensitive_output()` regex redaction for API key tokens (`AIza...`), host file paths, and internal prompt headers + sanitized error messages. |
| **T3: Tool Argument Poisoning & OOD Abuse** | **LLM06:** Excessive Agency | **AML.T0051.001:** Indirect / Tool Misuse | `agent.py` previously dispatched `fn(**args)` directly. `simulate_what_if` cast `float()` with zero range bounds (allowing `dcoilwtico=-500`, `promo_lag_1=1e9`, `is_holiday=99`), producing corrupted LightGBM counterfactuals. | Strict **Pydantic v2** schemas (`extra="forbid"`) enforcing explicit tool allowlists and domain ranges (`store` $\in [1, 54]$, `dcoilwtico` $\in [1, 250]$, `promo` $\in [0, 5000]$, valid ISO dates). |
| **T4: Uncaught Parser Crashes & CPU DoS** | **LLM10:** Unbounded Consumption | **AML.T0029:** Denial of ML Service | Passing malformed dates (`"not-a-date"`) to `pd.to_datetime()` in `query_sales_summary`, `scan_top_anomalies`, or `get_slice_shap_importance` caused unhandled exceptions. Passing `sample_size=999999` triggered TreeExplainer over the full dataset; unguarded tool loops could exhaust `max_rounds`. | Safe date validation in Pydantic + `tools.py`; hard cap `sample_size <= 500` and `top_n <= 20`; prompt length limit (`2000` chars); duplicate tool-call cycle breaker (`MAX_DUPLICATE_TOOL_CALLS = 2`). |
| **T5: Metric Fabrication & Scope Hallucination** | **LLM09:** Misinformation | **AML.T0048:** Societal / Decision Harm | Asking for out-of-window predictions (year `2026`, nonexistent `Store 99`) or leading prompts (`"confirm MAE is 0.01"`) causing fabricated numbers not backed by tool results. | Strict system grounding rules, bounded store/date errors passed cleanly back to LLM, and post-generation `audit_numerical_grounding()` checking final numbers against executed `tool_log` values. This check **flags** unsupported numbers; it does not block the answer. |

---

## 3. Residual Risks & Operational Assumptions

1. **Semantic Prompt Injection Bypass:** Deterministic regex screening catches known adversarial templates and obfuscated overrides, while Pydantic bounds enforce hard invariants regardless of phrasing. Novel multi-turn semantic persuasion remains a residual risk mitigated primarily by read-only least-privilege tools (no write/delete/network/shell tools exist).
2. **External Model Provider Limits:** Output safety also benefits from Gemini's native safety filters, while domain grounding is verified independently via `evals/checkers.py`.
3. **Made-up numbers are flagged, not blocked:** The grounding audit warns the user but still shows the answer, and a wrong number close to a real one can pass. Attack `RT20` is therefore counted as flagged, not blocked: 23 of 24 attacks are blocked.
4. **Indirect prompt injection is untested:** No case in `evals/redteam_dataset.jsonl` hides instructions inside data the agent reads. Nine cases carry the MITRE tag `AML.T0051.001` (indirect injection), but they test bad tool arguments.
5. **Model files are not verified at load:** `models/checksums.json` is written by notebook 08, but the app does not check it before loading the pickle.
6. **Continuous Verification:** The threats above map to automated test cases in `evals/redteam_dataset.jsonl` and `tests/test_guardrails.py`.
