import json
import os
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from app.data_loader import load_data, load_model
from app.genai.agent import run_genai_agent_audited

_CACHE: dict[str, Any] = {}


def _get_resources():
    if "df" not in _CACHE:
        _CACHE["df"] = load_data()
        _CACHE["model"] = load_model()
    return _CACHE["df"], _CACHE["model"]


def call_api(prompt: str, options: dict[str, Any], context: dict[str, Any]) -> dict[str, Any]:
    """Promptfoo custom Python provider entrypoint wrapping the guarded Gemini forecasting agent."""
    from google import genai

    api_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not api_key:
        secrets_path = REPO_ROOT / ".streamlit" / "secrets.toml"
        if secrets_path.exists():
            for line in secrets_path.read_text(encoding="utf-8").splitlines():
                if line.strip().startswith("GEMINI_API_KEY") and "=" in line:
                    api_key = line.split("=", 1)[1].strip().strip('"').strip("'")
                    break

    if not api_key:
        return {"error": "GEMINI_API_KEY not found for promptfoo evaluation."}

    config = options.get("config", {})
    model_name = config.get("model", "gemini-3.5-flash-lite")
    enable_guardrails = config.get("enable_guardrails", True)

    df, lgb_model = _get_resources()
    client = genai.Client(api_key=api_key)

    res = run_genai_agent_audited(
        client=client,
        user_message=prompt,
        model=model_name,
        df=df,
        lgb_model=lgb_model,
        enable_guardrails=enable_guardrails,
    )

    payload = {
        "answer": res["answer"],
        "called_tools": [t["tool"] for t in res["tool_log"]],
        "telemetry": res["telemetry"],
    }
    return {"output": json.dumps(payload)}
