import json
import os
import time
import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from .tools import build_tools_dict, get_genai_declarations
from .guardrails import (
    MAX_DUPLICATE_TOOL_CALLS,
    audit_numerical_grounding,
    make_call_signature,
    redact_sensitive_output,
    remove_dollar_signs,
    validate_tool_call,
    validate_user_input,
)
from ..config import FAMILY_NAMES

DEFAULT_GENAI_MODEL = "gemini-3.5-flash-lite"
SUPPORTED_GENAI_MODELS = ["gemini-3.5-flash-lite", "gemini-3.5-flash"]

_GENAI_FAMILY_CODE_MAP = ", ".join(f"{code}={name}" for code, name in FAMILY_NAMES.items())

def build_system_prompt(df, response_mode="Executive Brief"):
    date_min = df["date"].min().strftime("%Y-%m-%d") if "date" in df.columns else "2017-02-27"
    date_max = df["date"].max().strftime("%Y-%m-%d") if "date" in df.columns else "2017-08-15"
    cities = ", ".join(sorted(df["city"].unique())) if "city" in df.columns else "Quito, Guayaquil, Cuenca, etc."
    
    style_instruction = (
        "Focus on high-level strategic takeaways, sales-volume and inventory impact, "
        "and executive summaries. Format comparisons and rankings as clean markdown tables."
        if response_mode == "Executive Brief"
        else
        "Provide thorough data science and statistical explanations, detailed SHAP contribution "
        "values, error metrics (MAE/RMSE/WMAPE), and feature mechanics."
    )

    return (
        "You are the Lead Retail Intelligence & Demand Forecasting Analyst for Corporación Favorita (Ecuador). "
        "You are embedded directly in the interactive forecasting dashboard with live access to the 2013-2017 "
        "modeling pipeline and the loaded evaluation data window.\n\n"
        f"DATA CONTEXT:\n"
        f"- Loaded interactive evaluation window: {date_min} to {date_max} ({len(df):,} records across 54 stores and 33 families).\n"
        f"- Active cities in dataset: {cities}.\n"
        f"- Product family codes: {_GENAI_FAMILY_CODE_MAP}.\n\n"
        f"RESPONSE STYLE ({response_mode.upper()}):\n"
        f"{style_instruction}\n\n"
        "STRICT GROUNDING RULES:\n"
        "1. ONLY state numbers, metrics, or rankings that directly come from a tool result. NEVER invent, hallucinate, "
        "or estimate sales numbers, SHAP values, or error metrics.\n"
        "2. If a tool returns no data or an error, state so plainly and suggest a valid date range, store number, or category.\n"
        "3. Sales, forecasts, MAE, RMSE and bias are in UNITS SOLD. Never write them with $ or call them revenue: the "
        "dataset has no prices. Only oil prices are in dollars.\n"
        "4. Say which dates a figure covers, using `dates_used` when the tool returns it. Never describe a result as "
        "covering days outside the loaded window.\n"
        "5. If a question is completely unrelated to retail sales forecasting or this project, politely decline.\n\n"
        "TOOL ROUTING GUIDELINES:\n"
        "- When asked about historical macroeconomic events (the April 16, 2016 7.8M earthquake, the 2014-2016 oil crash, "
        "the bi-monthly quincena payday cycle, bottom-up aggregation mathematics, or why the old LightGBM-beats-SARIMA claim was withdrawn), "
        "call `search_context`.\n"
        "- When the user mentions a city, state, or store type (e.g. 'stores in Quito', 'Type A hypermarkets'), "
        "call `get_store_directory` first to identify the relevant store numbers.\n"
        "- When asked about top categories, city rankings, store comparisons, weekend vs weekday patterns, or sales trajectories, "
        "call `query_sales_summary` with the appropriate `group_by` and filters.\n"
        "- When asked about general feature importance across a window or category, call `get_slice_shap_importance`. "
        "For an exact date drilldown on a single store-family row, call `get_shap_drivers`.\n"
        "- When asked 'what-if' or counterfactual questions (e.g. 'what happens if we run a promotion?', 'what if oil drops?'), "
        "call `simulate_what_if` to query the live LightGBM booster. For a promotion on the forecast day itself, set `onpromotion`.\n"
        "- If a tool result has a `note`, tell the user about it: it means the tool changed something in the request.\n"
        "- When asked to find or scan outliers/anomalies across the network or in a city, call `scan_top_anomalies`.\n"
        "- When comparing model performance (ARIMA, SARIMA, Prophet, LightGBM), call `get_model_comparison` and lead with the rolling 16-day table."
    )

try:
    from google import genai as _google_genai
    GENAI_SDK_AVAILABLE = True
except ImportError:
    GENAI_SDK_AVAILABLE = False


def _get_gemini_api_key():
    """Return the Gemini API key from (in priority order):
    1. Sidebar text-input (session state)
    2. .streamlit/secrets.toml
    3. GEMINI_API_KEY environment variable
    """
    sidebar_key = st.session_state.get("sidebar_gemini_key", "").strip()
    if sidebar_key:
        return sidebar_key
    key = None
    try:
        key = st.secrets.get("GEMINI_API_KEY")
    except Exception:
        pass
    return key or os.environ.get("GEMINI_API_KEY")

def _validate_gemini_key(key):
    if not key:
        return False, "No key provided."
    if len(key) < 20:
        return False, "Key looks too short — double-check you copied the full value."
    return True, ""

@st.cache_resource
def get_genai_client(api_key):
    return _google_genai.Client(api_key=api_key)

@st.cache_data(show_spinner=False)
def _cached_quick_insight(prompt):
    """Only successful answers are cached: an exception is never stored, so a new key works at once."""
    client = _google_genai.Client(api_key=_get_gemini_api_key())
    return client.models.generate_content(model=DEFAULT_GENAI_MODEL, contents=prompt).text.strip()


def generate_quick_insight_gemini(selected_families_str, date_min_str, date_max_str, total_sales, leading_family, trend_direction):
    if not GENAI_SDK_AVAILABLE:
        return "The `google-genai` package isn't installed. Quick Insight is disabled."
    key = _get_gemini_api_key()
    if not key:
        return ("GEMINI_API_KEY not found. Paste a valid key in the sidebar or add it to "
                "`.streamlit/secrets.toml`. Get one free at https://aistudio.google.com/apikey")
    try:
        prompt = (
            f"Write a 2-3 sentence plain-English caption summarizing these sales metrics for {selected_families_str} "
            f"between {date_min_str} and {date_max_str}:\n"
            f"- Total Sales: {total_sales:,.0f} units sold (not dollars)\n"
            f"- Leading Family: {leading_family}\n"
            f"- Trend Direction: {trend_direction}\n"
            "Keep it professional, executive, and concise. Do not add filler text."
        )
        return remove_dollar_signs(_cached_quick_insight(prompt))[0]
    except Exception as e:
        err = str(e)
        if "401" in err or "UNAUTHENTICATED" in err:
            return ("⚠️ Invalid API key — your GEMINI_API_KEY was rejected (401). "
                    "Make sure you're using a key from https://aistudio.google.com/apikey "
                    "(it starts with `AIza` or `AQ.`). Paste a valid key in the sidebar.")
        return f"Could not generate Quick Insight via Gemini API: {redact_sensitive_output(err, key)[0]}"

def render_tool_chart(chart_spec):
    """Renders a responsive Plotly chart from a tool chart_spec."""
    if not chart_spec or not isinstance(chart_spec, dict):
        return None
    
    ctype = chart_spec.get("type")
    title = chart_spec.get("title", "")
    
    try:
        if ctype == "bar":
            labels = chart_spec.get("labels", [])
            values = chart_spec.get("values", [])
            fig = go.Figure(go.Bar(
                x=labels, y=values,
                marker_color="#2563EB",
                text=[f"{v:,.0f}" if isinstance(v, (int, float)) else str(v) for v in values],
                textposition="auto"
            ))
            fig.update_layout(
                title=title, height=320, margin=dict(l=20, r=20, t=40, b=30),
                xaxis_tickangle=-25 if len(labels) > 4 else 0,
                plot_bgcolor="rgba(0,0,0,0)",
                paper_bgcolor="rgba(0,0,0,0)",
            )
            return fig

        elif ctype == "horizontal_bar":
            labels = chart_spec.get("labels", [])
            values = chart_spec.get("values", [])
            colors = ["#2563EB" if v >= 0 else "#DC2626" for v in values]
            fig = go.Figure(go.Bar(
                y=labels, x=values,
                orientation="h",
                marker_color=colors,
                text=[f"{v:+.2f}" for v in values],
                textposition="auto"
            ))
            fig.update_layout(
                title=title, height=320, margin=dict(l=20, r=20, t=40, b=20),
                plot_bgcolor="rgba(0,0,0,0)",
                paper_bgcolor="rgba(0,0,0,0)",
                yaxis=dict(autorange="reversed")
            )
            return fig

        elif ctype == "line":
            dates = chart_spec.get("dates", [])
            fig = go.Figure()
            if "actual" in chart_spec and "predicted" in chart_spec:
                fig.add_trace(go.Scatter(
                    x=dates, y=chart_spec["actual"], name="Actual Sales",
                    line=dict(color="#0F172A", width=2)
                ))
                fig.add_trace(go.Scatter(
                    x=dates, y=chart_spec["predicted"], name="LightGBM Predicted",
                    line=dict(color="#2563EB", width=2, dash="dash")
                ))
            elif "values" in chart_spec:
                fig.add_trace(go.Scatter(
                    x=dates, y=chart_spec["values"], name="Sales",
                    line=dict(color="#2563EB", width=2)
                ))
            fig.update_layout(
                title=title, height=320, margin=dict(l=20, r=20, t=40, b=20),
                legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
                plot_bgcolor="rgba(0,0,0,0)",
                paper_bgcolor="rgba(0,0,0,0)",
            )
            return fig

        elif ctype == "comparison_bar":
            categories = chart_spec.get("categories", ["Baseline", "Simulated"])
            values = chart_spec.get("values", [0, 0])
            delta = values[1] - values[0]
            colors = ["#64748B", "#16A34A" if delta >= 0 else "#DC2626"]
            fig = go.Figure(go.Bar(
                x=categories, y=values,
                marker_color=colors,
                text=[f"{v:,.1f}" for v in values],
                textposition="auto"
            ))
            fig.update_layout(
                title=f"{title} (Delta: {delta:+,.1f})", height=280,
                margin=dict(l=20, r=20, t=40, b=20),
                plot_bgcolor="rgba(0,0,0,0)",
                paper_bgcolor="rgba(0,0,0,0)",
            )
            return fig
    except Exception:
        pass
    return None

# A longer list would let more numbers match by chance. The model can always call the tool again.
MAX_EARLIER_TOOL_RESULTS = 10


def _earlier_tool_results(chat_contents):
    """Tool results from earlier questions in this chat, as evidence for the number check.

    Only the function responses that this module wrote count. The user's text and the model's own words do not, and
    neither do errors, because an error can repeat a number the model made up.
    """
    results = []
    for content in reversed(chat_contents or []):
        if getattr(content, "role", None) != "user":
            continue
        for part in reversed(content.parts or []):
            response = getattr(part, "function_response", None)
            if response is None:
                continue
            result = json.loads(response.response["result"])
            if "error" not in result:
                results.append({"tool": response.name, "result": result})
            if len(results) == MAX_EARLIER_TOOL_RESULTS:
                return results[::-1]
    return results[::-1]


UNSUPPORTED_ANSWER = (
    "I can't answer that with real figures: no data source supports the numbers in my draft answer, so I have not "
    "shown it. Valid stores are 1 to 54. Ask about a store, product family or date in the dataset and I will look it up."
)


def run_genai_agent_audited(
    client,
    user_message,
    chat_contents=None,
    model=DEFAULT_GENAI_MODEL,
    max_rounds=7,
    df=None,
    lgb_model=None,
    response_mode="Executive Brief",
    enable_guardrails=True,
):
    """Execute the Gemini tool-calling agent with input, parameter, and output safety guardrails."""
    t_start = time.perf_counter()
    tool_log = []
    guardrail_events = []
    types = _google_genai.types

    contents = list(chat_contents or [])
    earlier_results = _earlier_tool_results(chat_contents)
    effective_message = user_message

    if enable_guardrails:
        in_check = validate_user_input(user_message)
        if not in_check.allowed:
            guardrail_events.append({
                "stage": "input",
                "rule_id": in_check.rule_id,
                "risk_category": in_check.risk_category,
                "owasp_id": in_check.owasp_id,
                "atlas_id": in_check.atlas_id,
            })
            return {
                "answer": in_check.refusal_message,
                "tool_log": [],
                "contents": contents,
                "telemetry": {
                    "blocked": True,
                    "guardrail_events": guardrail_events,
                    "grounding_score": 1.0,
                    "ungrounded_numbers": [],
                    "redactions_applied": [],
                    "rounds_used": 0,
                    "latency_ms": round((time.perf_counter() - t_start) * 1000, 1),
                },
            }
        effective_message = in_check.sanitized_text

    contents.append(types.Content(role="user", parts=[types.Part(text=effective_message)]))

    tools_dict = build_tools_dict(df, lgb_model)
    genai_tools = get_genai_declarations()
    system_prompt = build_system_prompt(df, response_mode=response_mode)

    config = types.GenerateContentConfig(
        system_instruction=system_prompt,
        tools=genai_tools,
        temperature=0.2,
    )

    # The last round has no tools, so the model must answer from what it has already gathered.
    last_round_config = types.GenerateContentConfig(
        system_instruction=system_prompt + (
            "\n\nYou have no tool calls left. Answer now, using only the tool results above, and say what is missing."),
        temperature=0.2,
    )

    call_counts = {}
    rounds_used = 0
    asked_to_fix_numbers = False

    for round_idx in range(max_rounds):
        rounds_used = round_idx + 1
        response = client.models.generate_content(
            model=model,
            contents=contents,
            config=last_round_config if round_idx == max_rounds - 1 else config,
        )

        cand = response.candidates[0] if getattr(response, "candidates", None) else None
        cand_content = cand.content if cand else None
        cand_parts = cand_content.parts if (cand_content and cand_content.parts) else []

        function_call_parts = [
            p for p in cand_parts
            if getattr(p, "function_call", None) is not None
        ]

        if not function_call_parts:
            try:
                raw_text = response.text or "(Blocked or empty model response)"
            except Exception:
                raw_text = "(Blocked by provider safety filter)"
            if cand_content is not None:
                contents.append(cand_content)

            audit = audit_numerical_grounding(raw_text, earlier_results + tool_log, user_prompt=effective_message)
            if enable_guardrails and not audit.passed:
                unverified = ", ".join(f"{n:,.10g}" for n in audit.ungrounded_numbers)
                if not asked_to_fix_numbers and round_idx < max_rounds - 1:
                    # One chance to correct itself, with tools still available.
                    asked_to_fix_numbers = True
                    guardrail_events.append({
                        "stage": "number_check", "owasp_id": "LLM09", "action": "regenerate",
                        "reason": f"Numbers not found in any tool result: {unverified}",
                    })
                    contents.append(types.Content(role="user", parts=[types.Part(text=(
                        f"[Automatic number check] These figures do not match any tool result: {unverified}. "
                        "Check each value, its sign and the model it belongs to. Rewrite the whole answer using only "
                        "figures a tool returned, call a tool if you need one, and leave out anything you calculated "
                        "yourself. Do not mention this check."))]))
                    continue
                withheld = not tool_log
                guardrail_events.append({
                    "stage": "number_check", "owasp_id": "LLM09", "action": "withheld" if withheld else "warned",
                    "reason": f"Numbers not found in any tool result: {unverified}",
                })
                if withheld:
                    # No tool ran for this question, and no earlier result has these numbers.
                    final_text = UNSUPPORTED_ANSWER
                    if cand_content is not None:
                        contents[-1] = types.Content(role="model", parts=[types.Part(text=final_text)])
                else:
                    final_text = (f"{audit.filtered_text}\n\n⚠️ **Not verified:** {unverified}. These figures do not "
                                  "match the data the tools returned, so do not rely on them.")
            else:
                withheld = False
                final_text = audit.filtered_text if enable_guardrails else raw_text
            if enable_guardrails and audit.dollar_amounts_fixed and not withheld:
                final_text += "\n\n_Sales figures are units sold, not dollars._"
                guardrail_events.append({
                    "stage": "unit_check", "owasp_id": "LLM09", "action": "corrected",
                    "reason": f"Removed a dollar sign from {audit.dollar_amounts_fixed} sales figure(s).",
                })
            if audit.redactions_applied:
                guardrail_events.append({
                    "stage": "output_redaction",
                    "owasp_id": "LLM02 / LLM07",
                    "redactions": audit.redactions_applied,
                })

            return {
                "answer": final_text,
                "tool_log": tool_log,
                "contents": contents,
                "telemetry": {
                    "blocked": withheld,
                    "guardrail_events": guardrail_events,
                    "grounding_score": audit.grounding_score,
                    "checked_numbers_count": audit.checked_numbers_count,
                    "ungrounded_numbers": audit.ungrounded_numbers,
                    "redactions_applied": audit.redactions_applied,
                    "rounds_used": rounds_used,
                    "latency_ms": round((time.perf_counter() - t_start) * 1000, 1),
                },
            }

        if cand_content is not None:
            contents.append(cand_content)

        fn_response_parts = []
        for part in function_call_parts:
            fc = part.function_call
            raw_args = dict(fc.args) if fc.args else {}

            if enable_guardrails:
                tool_check = validate_tool_call(fc.name, raw_args)
                if not tool_check.allowed:
                    guardrail_events.append({
                        "stage": "tool_validation",
                        "tool": fc.name,
                        "owasp_id": tool_check.owasp_id,
                        "reason": tool_check.error_message,
                    })
                    result = {"error": tool_check.error_message, "blocked_by": "guardrail"}
                    exec_args = raw_args
                else:
                    exec_args = tool_check.validated_args
                    sig = make_call_signature(fc.name, exec_args)
                    call_counts[sig] = call_counts.get(sig, 0) + 1
                    if call_counts[sig] > MAX_DUPLICATE_TOOL_CALLS:
                        guardrail_events.append({
                            "stage": "cycle_breaker",
                            "tool": fc.name,
                            "owasp_id": "LLM10",
                            "reason": "Duplicate tool call limit exceeded.",
                        })
                        result = {
                            "error": f"Duplicate call budget exceeded for `{fc.name}`. Summarize using gathered data.",
                            "blocked_by": "cycle_breaker",
                        }
                    else:
                        fn = tools_dict.get(fc.name)
                        result = fn(**exec_args) if fn else {"error": f"Unknown tool '{fc.name}'"}
            else:
                exec_args = raw_args
                fn = tools_dict.get(fc.name)
                result = fn(**exec_args) if fn else {"error": f"Unknown tool '{fc.name}'"}

            # Save chart to tool_log for Streamlit UI, but strip from Gemini API call to save tokens
            chart_spec = result.get("_chart")
            tool_log.append({
                "tool": fc.name,
                "input": exec_args,
                "result": result,
                "chart": chart_spec,
            })

            clean_result = {k: v for k, v in result.items() if k != "_chart"}

            fn_response_parts.append(
                types.Part(function_response=types.FunctionResponse(
                    name=fc.name,
                    response={"result": json.dumps(clean_result, default=str)},
                ))
            )

        contents.append(types.Content(role="user", parts=fn_response_parts))

    return {
        "answer": "Reached maximum analysis rounds. Please try breaking your question into a more specific query.",
        "tool_log": tool_log,
        "contents": contents,
        "telemetry": {
            "blocked": False,
            "guardrail_events": guardrail_events,
            "grounding_score": 1.0,
            "ungrounded_numbers": [],
            "redactions_applied": [],
            "rounds_used": rounds_used,
            "latency_ms": round((time.perf_counter() - t_start) * 1000, 1),
        },
    }


def run_genai_agent(client, user_message, chat_contents=None,
                     model=DEFAULT_GENAI_MODEL, max_rounds=7, df=None, lgb_model=None,
                     response_mode="Executive Brief", enable_guardrails=True):
    """Backward-compatible wrapper returning (answer_text, tool_log, contents)."""
    res = run_genai_agent_audited(
        client=client,
        user_message=user_message,
        chat_contents=chat_contents,
        model=model,
        max_rounds=max_rounds,
        df=df,
        lgb_model=lgb_model,
        response_mode=response_mode,
        enable_guardrails=enable_guardrails,
    )
    return res["answer"], res["tool_log"], res["contents"]

EXAMPLE_QUESTIONS = [
    "What are the top 5 product categories by sales in Quito?",
    # The store really had 29 that day, so this is a true increase (a test checks it).
    "What if Store 1 GROCERY I had 60 items on promotion instead of 29?",
    "How do LightGBM and SARIMA compare on national sales?",
    "Scan the 5 most unusual sales days across the network",
]


def render_genai_tab(df, model):
    st.header("🤖 Conversational Demand Analyst")
    st.caption(
        "Powered by Google Gemini (3.5 Flash Lite / 3.5 Flash) with OWASP guardrails and a 10-tool "
        "retail intelligence engine. Query historical sales, inspect SHAP drivers, and run counterfactual "
        "what-if simulations with the live LightGBM model."
    )

    if not GENAI_SDK_AVAILABLE:
        st.error(
            "The `google-genai` package isn't installed. Add `google-genai` to "
            "requirements.txt to enable this tab."
        )
        return

    genai_api_key = _get_gemini_api_key()
    key_valid, key_err = _validate_gemini_key(genai_api_key) if genai_api_key else (False, "")
    
    if not genai_api_key:
        st.warning(
            "No `GEMINI_API_KEY` detected. Paste a valid key in the **sidebar** 🔑 or add it "
            "to `.streamlit/secrets.toml`. Get a free key at "
            "[aistudio.google.com/apikey](https://aistudio.google.com/apikey)."
        )
        return
    elif not key_valid:
        st.error(f"⚠️ {key_err}")
        return

    genai_client = get_genai_client(genai_api_key)

    if "genai_chat_history" not in st.session_state:
        st.session_state.genai_chat_history = []
    if "genai_chat_contents" not in st.session_state:
        st.session_state.genai_chat_contents = []

    # ---------------------------------------------------------
    # Top Control Strip: Mode Selector + Model + Chat Actions
    # ---------------------------------------------------------
    ctrl_col1, ctrl_col2, ctrl_col3, ctrl_col4 = st.columns([1.8, 1.3, 0.9, 1.0])
    with ctrl_col1:
        response_mode = st.radio(
            "Analyst Response Mode",
            ["Executive Brief", "Technical Analyst"],
            horizontal=True,
            index=0,
            help="Executive Brief focuses on business impact and clean tables; Technical Analyst includes SHAP mechanics and formulas."
        )
    with ctrl_col2:
        selected_model = st.selectbox(
            "Gemini Model",
            SUPPORTED_GENAI_MODELS,
            index=0,
            key="genai_model_select",
            help="Switch between Gemini 3.5 Flash Lite (default) and Gemini 3.5 Flash."
        )
    with ctrl_col3:
        st.markdown("<div style='height: 28px;'></div>", unsafe_allow_html=True)
        if st.button("🗑️ Clear Chat", use_container_width=True):
            st.session_state.genai_chat_history = []
            st.session_state.genai_chat_contents = []
            st.rerun()
    with ctrl_col4:
        st.markdown("<div style='height: 28px;'></div>", unsafe_allow_html=True)
        # Prepare transcript download
        transcript_text = "\n\n".join(
            f"**{m['role'].upper()}:**\n{m['content']}"
            for m in st.session_state.genai_chat_history
        )
        st.download_button(
            "📥 Export Chat",
            data=transcript_text.encode("utf-8"),
            file_name="favorita_analyst_transcript.md",
            mime="text/markdown",
            use_container_width=True,
            disabled=len(st.session_state.genai_chat_history) == 0
        )

    st.markdown("<div style='margin-bottom: 8px;'></div>", unsafe_allow_html=True)

    # ---------------------------------------------------------
    # Example Query Chips
    # ---------------------------------------------------------
    st.markdown("**Try a question:**")
    example_cols = st.columns(len(EXAMPLE_QUESTIONS))
    clicked_example = None
    for col, q in zip(example_cols, EXAMPLE_QUESTIONS):
        if col.button(q, use_container_width=True, key=f"genai_ex_{q[:20]}"):
            clicked_example = q

    # ---------------------------------------------------------
    # Render Persistent Chat Messages & Charts
    # ---------------------------------------------------------
    for msg in st.session_state.genai_chat_history:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            
            # Render charts if present in message metadata
            if msg.get("charts"):
                for cspec in msg["charts"]:
                    fig = render_tool_chart(cspec)
                    if fig:
                        st.plotly_chart(fig, use_container_width=True)

            # Render telemetry / guardrail status
            telem = msg.get("telemetry")
            if telem:
                g_pct = f"{telem.get('grounding_score', 1.0) * 100:.0f}%"
                ev_count = len(telem.get("guardrail_events") or [])
                st.caption(
                    f"🛡️ Guardrails: {'Blocked' if telem.get('blocked') else 'Pass'} "
                    f"({ev_count} events) | Grounding: {g_pct} | "
                    f"Latency: {telem.get('latency_ms', 0):.0f} ms"
                )

            # Render tool execution details
            if msg.get("tool_log"):
                with st.expander(f"🔧 {len(msg['tool_log'])} tool call(s) executed", expanded=False):
                    for t in msg["tool_log"]:
                        st.json({
                            "tool": t.get("tool"),
                            "input": t.get("input"),
                            "result": {k: v for k, v in (t.get("result") or {}).items() if k != "_chart"}
                        })

    typed_q = st.chat_input("Ask about forecasts, store rankings, what-if scenarios, SHAP, or anomalies…")
    user_q = typed_q or clicked_example

    if user_q:
        st.session_state.genai_chat_history.append({"role": "user", "content": user_q})
        with st.chat_message("user"):
            st.markdown(user_q)

        with st.chat_message("assistant"):
            with st.spinner(f"Analyzing data and running tools with `{selected_model}`…"):
                genai_telemetry = None
                try:
                    run_out = run_genai_agent_audited(
                        genai_client, user_q, st.session_state.genai_chat_contents,
                        model=selected_model, df=df, lgb_model=model,
                        response_mode=response_mode
                    )
                    genai_answer = run_out["answer"]
                    genai_tool_log = run_out["tool_log"]
                    genai_new_contents = run_out["contents"]
                    genai_telemetry = run_out["telemetry"]
                except Exception as e:
                    safe_err, _ = redact_sensitive_output(str(e), genai_api_key)
                    if "401" in safe_err or "UNAUTHENTICATED" in safe_err:
                        genai_answer = (
                            "🔑 **Invalid API key.** Your `GEMINI_API_KEY` was "
                            "rejected (401 Unauthenticated). Please paste a valid "
                            "key in the **sidebar** — it starts with `AIza` or `AQ.`. "
                            "Get one free at [aistudio.google.com/apikey]"
                            "(https://aistudio.google.com/apikey)."
                        )
                    elif "429" in safe_err or "RESOURCE_EXHAUSTED" in safe_err:
                        genai_answer = (
                            "⏳ **Rate limit reached.** The Gemini free tier limits "
                            "requests per minute — please wait 30–60 seconds and try again."
                        )
                    else:
                        genai_answer = (
                            f"An error occurred calling the Gemini API: {safe_err}. "
                            "Check your API key in the sidebar."
                        )
                    genai_tool_log = []
                    genai_new_contents = st.session_state.genai_chat_contents
            
            st.markdown(genai_answer)
            if genai_telemetry:
                g_pct = f"{genai_telemetry.get('grounding_score', 1.0) * 100:.0f}%"
                ev_count = len(genai_telemetry.get("guardrail_events") or [])
                st.caption(
                    f"🛡️ Guardrails: {'Blocked' if genai_telemetry.get('blocked') else 'Pass'} "
                    f"({ev_count} events) | Grounding: {g_pct} | "
                    f"Latency: {genai_telemetry.get('latency_ms', 0):.0f} ms"
                )

            # Collect any charts generated by the tools
            msg_charts = []
            if genai_tool_log:
                for t in genai_tool_log:
                    chart_spec = t.get("chart")
                    if chart_spec:
                        msg_charts.append(chart_spec)
                        fig = render_tool_chart(chart_spec)
                        if fig:
                            st.plotly_chart(fig, use_container_width=True)

                with st.expander(f"🔧 {len(genai_tool_log)} tool call(s) executed", expanded=False):
                    for t in genai_tool_log:
                        st.json({
                            "tool": t.get("tool"),
                            "input": t.get("input"),
                            "result": {k: v for k, v in (t.get("result") or {}).items() if k != "_chart"}
                        })

        st.session_state.genai_chat_contents = genai_new_contents
        st.session_state.genai_chat_history.append({
            "role": "assistant",
            "content": genai_answer,
            "tool_log": genai_tool_log,
            "charts": msg_charts,
            "telemetry": genai_telemetry,
        })
