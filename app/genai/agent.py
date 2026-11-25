import json
import os
import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from .tools import build_tools_dict, get_genai_declarations
from ..config import FAMILY_NAMES

_GENAI_FAMILY_CODE_MAP = ", ".join(f"{code}={name}" for code, name in FAMILY_NAMES.items())

def build_system_prompt(df, response_mode="Executive Brief"):
    date_min = df["date"].min().strftime("%Y-%m-%d") if "date" in df.columns else "2017-02-27"
    date_max = df["date"].max().strftime("%Y-%m-%d") if "date" in df.columns else "2017-08-15"
    cities = ", ".join(sorted(df["city"].unique())) if "city" in df.columns else "Quito, Guayaquil, Cuenca, etc."
    
    style_instruction = (
        "Focus on high-level strategic takeaways, revenue/inventory business impact, "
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
        f"- Loaded interactive evaluation window: {date_min} to {date_max} (42,768 records across 54 stores and 33 families).\n"
        f"- Active cities in dataset: {cities}.\n"
        f"- Product family codes: {_GENAI_FAMILY_CODE_MAP}.\n\n"
        f"RESPONSE STYLE ({response_mode.upper()}):\n"
        f"{style_instruction}\n\n"
        "STRICT GROUNDING RULES:\n"
        "1. ONLY state numbers, metrics, or rankings that directly come from a tool result. NEVER invent, hallucinate, "
        "or estimate sales numbers, SHAP values, or error metrics.\n"
        "2. If a tool returns no data or an error, state so plainly and suggest a valid date range, store number, or category.\n"
        "3. If a question is completely unrelated to retail sales forecasting or this project, politely decline.\n\n"
        "TOOL ROUTING GUIDELINES:\n"
        "- When asked about historical macroeconomic events (the April 16, 2016 7.8M earthquake, the 2014-2016 oil crash, "
        "the bi-monthly quincena payday cycle, bottom-up aggregation mathematics, or why LightGBM beats SARIMA by 49.3%), "
        "call `search_context`.\n"
        "- When the user mentions a city, state, or store type (e.g. 'stores in Quito', 'Type A hypermarkets'), "
        "call `get_store_directory` first to identify the relevant store numbers.\n"
        "- When asked about top categories, city rankings, store comparisons, weekend vs weekday patterns, or sales trajectories, "
        "call `query_sales_summary` with the appropriate `group_by` and filters.\n"
        "- When asked about general feature importance across a window or category, call `get_slice_shap_importance`. "
        "For an exact date drilldown on a single store-family row, call `get_shap_drivers`.\n"
        "- When asked 'what-if' or counterfactual questions (e.g. 'what happens if we run a promotion?', 'what if oil drops?'), "
        "call `simulate_what_if` to query the live LightGBM booster.\n"
        "- When asked to find or scan outliers/anomalies across the network or in a city, call `scan_top_anomalies`.\n"
        "- When comparing model performance (ARIMA, SARIMA, Prophet, LightGBM), call `get_model_comparison`."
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
def generate_quick_insight_gemini(selected_families_str, date_min_str, date_max_str, total_sales, leading_family, trend_direction):
    if not GENAI_SDK_AVAILABLE:
        return "The `google-genai` package isn't installed. Quick Insight is disabled."
    key = _get_gemini_api_key()
    if not key:
        return ("GEMINI_API_KEY not found. Paste a valid key in the sidebar or add it to "
                "`.streamlit/secrets.toml`. Get one free at https://aistudio.google.com/apikey")
    try:
        client = _google_genai.Client(api_key=key)
        prompt = (
            f"Write a 2-3 sentence plain-English caption summarizing these sales metrics for {selected_families_str} "
            f"between {date_min_str} and {date_max_str}:\n"
            f"- Total Sales: {total_sales:,.0f}\n"
            f"- Leading Family: {leading_family}\n"
            f"- Trend Direction: {trend_direction}\n"
            "Keep it professional, executive, and concise. Do not add filler text."
        )
        response = client.models.generate_content(
            model="gemini-2.5-flash",
            contents=prompt,
        )
        return response.text.strip()
    except Exception as e:
        err = str(e)
        if "401" in err or "UNAUTHENTICATED" in err:
            return ("⚠️ Invalid API key — your GEMINI_API_KEY was rejected (401). "
                    "Make sure you're using a key from https://aistudio.google.com/apikey "
                    "(it should start with `AIzaSy…`). Paste a valid key in the sidebar.")
        return f"Could not generate Quick Insight via Gemini API: {e}"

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

def run_genai_agent(client, user_message, chat_contents=None,
                     model="gemini-2.5-flash", max_rounds=7, df=None, lgb_model=None,
                     response_mode="Executive Brief"):
    tool_log = []
    types = _google_genai.types

    contents = list(chat_contents or [])
    contents.append(types.Content(role="user", parts=[types.Part(text=user_message)]))
    
    tools_dict = build_tools_dict(df, lgb_model)
    genai_tools = get_genai_declarations()
    system_prompt = build_system_prompt(df, response_mode=response_mode)

    config = types.GenerateContentConfig(
        system_instruction=system_prompt,
        tools=genai_tools,
        temperature=0.2,
    )

    for _ in range(max_rounds):
        response = client.models.generate_content(
            model=model,
            contents=contents,
            config=config,
        )

        function_call_parts = [
            p for p in (response.candidates[0].content.parts or [])
            if p.function_call is not None
        ]

        if not function_call_parts:
            answer_text = response.text or "(No response text)"
            contents.append(response.candidates[0].content)
            return answer_text, tool_log, contents

        contents.append(response.candidates[0].content)

        fn_response_parts = []
        for part in function_call_parts:
            fc = part.function_call
            fn = tools_dict.get(fc.name)
            args = dict(fc.args) if fc.args else {}
            result = fn(**args) if fn else {"error": f"Unknown tool '{fc.name}'"}
            
            # Save chart to tool_log for Streamlit UI, but strip from Gemini API call to save tokens
            chart_spec = result.get("_chart")
            tool_log.append({
                "tool": fc.name,
                "input": args,
                "result": result,
                "chart": chart_spec
            })

            clean_result = {k: v for k, v in result.items() if k != "_chart"}
            
            fn_response_parts.append(
                types.Part(function_response=types.FunctionResponse(
                    name=fc.name,
                    response={"result": json.dumps(clean_result, default=str)},
                ))
            )

        contents.append(types.Content(role="user", parts=fn_response_parts))

    return "Reached maximum analysis rounds. Please try breaking your question into a more specific query.", tool_log, contents

def render_genai_tab(df, model):
    st.header("🤖 Conversational Demand Analyst")
    st.caption(
        "Powered by Gemini 2.5 Flash and a 10-tool retail intelligence engine. "
        "Query historical sales, rank stores and categories, inspect SHAP drivers, "
        "and run counterfactual what-if simulations with the live LightGBM model."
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
    # Top Control Strip: Mode Selector + Chat Actions
    # ---------------------------------------------------------
    ctrl_col1, ctrl_col2, ctrl_col3 = st.columns([2, 1, 1])
    with ctrl_col1:
        response_mode = st.radio(
            "Analyst Response Mode",
            ["Executive Brief", "Technical Analyst"],
            horizontal=True,
            index=0,
            help="Executive Brief focuses on business impact and clean tables; Technical Analyst includes SHAP mechanics and formulas."
        )
    with ctrl_col2:
        st.markdown("<div style='height: 28px;'></div>", unsafe_allow_html=True)
        if st.button("🗑️ Clear Chat", use_container_width=True):
            st.session_state.genai_chat_history = []
            st.session_state.genai_chat_contents = []
            st.rerun()
    with ctrl_col3:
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
    example_questions = [
        "What are the top 5 product categories by sales in Quito?",
        "What happens to Store 1 Groceries if promo items increase to 15?",
        "Why is LightGBM superior to SARIMA on national sales?",
        "Scan the top 5 highest sales anomalies across the network",
    ]
    example_cols = st.columns(len(example_questions))
    clicked_example = None
    for col, q in zip(example_cols, example_questions):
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
            with st.spinner("Analyzing data and running tools with Gemini 2.5 Flash…"):
                try:
                    genai_answer, genai_tool_log, genai_new_contents = run_genai_agent(
                        genai_client, user_q, st.session_state.genai_chat_contents,
                        model="gemini-2.5-flash", df=df, lgb_model=model,
                        response_mode=response_mode
                    )
                except Exception as e:
                    err = str(e)
                    if "401" in err or "UNAUTHENTICATED" in err:
                        genai_answer = (
                            "🔑 **Invalid API key.** Your `GEMINI_API_KEY` was "
                            "rejected (401 Unauthenticated). Please paste a valid "
                            "key in the **sidebar** — it should start with `AIzaSy…`. "
                            "Get one free at [aistudio.google.com/apikey]"
                            "(https://aistudio.google.com/apikey)."
                        )
                    elif "429" in err or "RESOURCE_EXHAUSTED" in err:
                        genai_answer = (
                            "⏳ **Rate limit reached.** The Gemini free tier limits "
                            "requests per minute — please wait 30–60 seconds and try again."
                        )
                    else:
                        genai_answer = (
                            f"An error occurred calling the Gemini API: {e}. "
                            "Check your API key in the sidebar."
                        )
                    genai_tool_log = []
                    genai_new_contents = st.session_state.genai_chat_contents
            
            st.markdown(genai_answer)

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
        })
