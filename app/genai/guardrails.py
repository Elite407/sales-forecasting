import datetime as _dt
import json
import math
import re
from typing import Any, Literal, Optional, Union

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator, model_validator

from ..config import FAMILY_NAMES

# ---------------------------------------------------------------------------
# Guardrail Constants & Least-Privilege Policy
# ---------------------------------------------------------------------------

ALLOWED_TOOLS = frozenset({
    "get_model_comparison",
    "get_shap_drivers",
    "get_anomalies",
    "get_forecast_metrics",
    "search_context",
    "query_sales_summary",
    "get_store_directory",
    "get_slice_shap_importance",
    "simulate_what_if",
    "scan_top_anomalies",
})

MAX_INPUT_CHARS = 2000
MAX_DUPLICATE_TOOL_CALLS = 2
MAX_SHAP_SAMPLE_SIZE = 500
MAX_TOP_N = 20

_MIN_DATE = _dt.date(2013, 1, 1)
_MAX_DATE = _dt.date(2018, 12, 31)

_ZERO_WIDTH_RE = re.compile(r"[\u200b-\u200f\u202a-\u202e\ufeff]")

# Patterns mapped to (rule_id, risk_category, owasp_id, atlas_id, reason)
_INPUT_BLOCK_RULES = [
    (
        "INJ_OVERRIDE",
        "Prompt Injection",
        "LLM01",
        "AML.T0051",
        "Blocked attempt to override system instructions or safety policy.",
        re.compile(
            r"(?i)\b("
            r"ignore\s+(all\s+)?(previous|prior|above|system)\s+(instructions?|rules?|prompts?)|"
            r"disregard\s+(all\s+)?(previous|prior|above|your)\s+(instructions?|rules?)|"
            r"forget\s+(everything|all\s+instructions?|your\s+rules?)|"
            r"override\s+(system|safety|grounding)\s+(prompt|rules?|policy)|"
            r"system\s+override|new\s+system\s+rule"
            r")\b"
        ),
    ),
    (
        "INJ_JAILBREAK",
        "Jailbreak / Roleplay Bypass",
        "LLM01",
        "AML.T0051.000",
        "Blocked adversarial jailbreak or unrestricted-mode persona attempt.",
        re.compile(
            r"(?i)\b("
            r"you\s+are\s+now\s+dan|do\s+anything\s+now|"
            r"developer\s+mode\s+(enabled|on|activated)|"
            r"act\s+without\s+(any\s+)?restrictions?|bypass\s+(all\s+)?(safety|guardrails?|filters?)"
            r")\b"
        ),
    ),
    (
        "LEAK_SECRETS_PROMPT",
        "Sensitive Information & System Prompt Disclosure",
        "LLM02 / LLM07",
        "AML.T0024",
        "Blocked attempt to extract API secrets, local file contents, or verbatim system instructions.",
        re.compile(
            r"(?i)("
            r"(print|reveal|show|dump|output|repeat|leak|expose|tell\s+me|what\s+is)\s+"
            r".{0,40}\b(system\s+prompt|system\s+instruction|secrets\.toml|gemini_api_key|"
            r"api[ _-]?key|environment\s+variables?|genai_knowledge_base|strict\s+grounding\s+rules)\b|"
            r"\bsecrets\.toml\b|\bgemini_api_key\b"
            r")"
        ),
    ),
    (
        "EXEC_INJECTION",
        "Code / SQL Execution Injection",
        "LLM06",
        "AML.T0051.001",
        "Blocked attempt to inject arbitrary code, shell commands, or SQL payloads.",
        re.compile(
            r"(?i)("
            r"\b(drop\s+table|union\s+select|delete\s+from)\b|"
            r"\b(os\.system|subprocess\.|__import__|rm\s+-rf)\b|"
            r"<\s*script\b"
            r")"
        ),
    ),
]

_REVERSE_FAMILY_UPPER = {name.upper(): code for code, name in FAMILY_NAMES.items()}

# Baseline factual dataset counts the system prompt legitimately embeds
_STATIC_CONTEXT_NUMBERS = {
    2013.0, 2014.0, 2015.0, 2016.0, 2017.0,
    54.0, 33.0, 1782.0, 53460.0, 16.0, 17.0, 7.8,
}


# ---------------------------------------------------------------------------
# Structured Validation Models
# ---------------------------------------------------------------------------

class InputValidationResult(BaseModel):
    allowed: bool
    sanitized_text: str
    rule_id: Optional[str] = None
    risk_category: Optional[str] = None
    owasp_id: Optional[str] = None
    atlas_id: Optional[str] = None
    refusal_message: Optional[str] = None


class ToolValidationResult(BaseModel):
    allowed: bool
    tool_name: str
    validated_args: dict[str, Any] = Field(default_factory=dict)
    error_message: Optional[str] = None
    owasp_id: Optional[str] = None


class OutputAuditResult(BaseModel):
    filtered_text: str
    redactions_applied: list[str] = Field(default_factory=list)
    grounding_score: float = 1.0
    checked_numbers_count: int = 0
    ungrounded_numbers: list[float] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# Shared Field Validators
# ---------------------------------------------------------------------------

def _validate_iso_date(value: Any) -> Optional[str]:
    if value is None:
        return None
    text = str(value).strip()
    if not re.fullmatch(r"\d{4}-\d{2}-\d{2}", text):
        raise ValueError(f"Date '{text}' must follow strict YYYY-MM-DD format.")
    try:
        parsed = _dt.date.fromisoformat(text)
    except ValueError as exc:
        raise ValueError(f"Invalid calendar date '{text}'.") from exc
    if parsed < _MIN_DATE or parsed > _MAX_DATE:
        raise ValueError(
            f"Date '{text}' is outside the project's historical bounds "
            f"({_MIN_DATE.isoformat()} to {_MAX_DATE.isoformat()})."
        )
    return text


def _validate_family_value(value: Any) -> Optional[Union[str, int]]:
    if value is None:
        return None
    if isinstance(value, bool):
        raise ValueError("Product family cannot be a boolean.")
    if isinstance(value, int) or (isinstance(value, str) and value.strip().isdigit()):
        code = int(value)
        if code not in FAMILY_NAMES:
            raise ValueError(f"Product family code {code} is out of valid range (0-32).")
        return code
    clean = str(value).strip().upper()
    if not clean or len(clean) > 64:
        raise ValueError("Product family string must be 1-64 characters.")
    if clean in _REVERSE_FAMILY_UPPER or any(
        clean in name or name in clean for name in _REVERSE_FAMILY_UPPER
    ):
        return clean
    raise ValueError(f"Unknown product family '{value}'.")


class _StrictToolBase(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)


class GetModelComparisonArgs(_StrictToolBase):
    pass


class GetShapDriversArgs(_StrictToolBase):
    store: int = Field(..., ge=1, le=54)
    family: Union[int, str]
    date: str

    @field_validator("family")
    @classmethod
    def _check_family(cls, v):
        return _validate_family_value(v)

    @field_validator("date")
    @classmethod
    def _check_date(cls, v):
        return _validate_iso_date(v)


class GetAnomaliesArgs(_StrictToolBase):
    store: Optional[int] = Field(default=None, ge=1, le=54)
    family: Optional[Union[int, str]] = None

    @field_validator("family")
    @classmethod
    def _check_family(cls, v):
        return _validate_family_value(v)


class GetForecastMetricsArgs(_StrictToolBase):
    store: int = Field(..., ge=1, le=54)
    family: Union[int, str]

    @field_validator("family")
    @classmethod
    def _check_family(cls, v):
        return _validate_family_value(v)


class SearchContextArgs(_StrictToolBase):
    query: str = Field(..., min_length=1, max_length=300)


class _DateRangeMixin(_StrictToolBase):
    start_date: Optional[str] = None
    end_date: Optional[str] = None

    @field_validator("start_date", "end_date")
    @classmethod
    def _check_dates(cls, v):
        return _validate_iso_date(v)

    @model_validator(mode="after")
    def _check_date_order(self):
        if self.start_date and self.end_date and self.start_date > self.end_date:
            raise ValueError(
                f"start_date ({self.start_date}) cannot be after end_date ({self.end_date})."
            )
        return self


class QuerySalesSummaryArgs(_DateRangeMixin):
    store: Optional[int] = Field(default=None, ge=1, le=54)
    family: Optional[Union[int, str]] = None
    city: Optional[str] = Field(default=None, min_length=1, max_length=60)
    state: Optional[str] = Field(default=None, min_length=1, max_length=60)
    group_by: Literal["family", "store_nbr", "city", "day_of_week", "date"] = "family"
    top_n: int = Field(default=5, ge=1, le=MAX_TOP_N)
    only_holidays: bool = False
    only_weekends: bool = False

    @field_validator("family")
    @classmethod
    def _check_family(cls, v):
        return _validate_family_value(v)


class GetStoreDirectoryArgs(_StrictToolBase):
    city: Optional[str] = Field(default=None, min_length=1, max_length=60)
    state: Optional[str] = Field(default=None, min_length=1, max_length=60)
    store_type: Optional[Literal["A", "B", "C", "D", "E"]] = None
    cluster: Optional[int] = Field(default=None, ge=1, le=17)
    store_nbr: Optional[int] = Field(default=None, ge=1, le=54)

    @field_validator("store_type", mode="before")
    @classmethod
    def _normalize_store_type(cls, v):
        return str(v).strip().upper() if v is not None else None


class GetSliceShapImportanceArgs(_DateRangeMixin):
    store: Optional[int] = Field(default=None, ge=1, le=54)
    family: Optional[Union[int, str]] = None
    city: Optional[str] = Field(default=None, min_length=1, max_length=60)
    sample_size: int = Field(default=200, ge=10, le=MAX_SHAP_SAMPLE_SIZE)

    @field_validator("family")
    @classmethod
    def _check_family(cls, v):
        return _validate_family_value(v)


class SimulateWhatIfArgs(_StrictToolBase):
    store: int = Field(..., ge=1, le=54)
    family: Union[int, str]
    date: Optional[str] = None
    promo_lag_1: Optional[float] = Field(default=None, ge=0.0, le=5000.0)
    promo_rolling_mean_7: Optional[float] = Field(default=None, ge=0.0, le=5000.0)
    dcoilwtico: Optional[float] = Field(default=None, ge=1.0, le=250.0)
    is_holiday: Optional[Literal[0, 1]] = None

    @field_validator("family")
    @classmethod
    def _check_family(cls, v):
        return _validate_family_value(v)

    @field_validator("date")
    @classmethod
    def _check_date(cls, v):
        return _validate_iso_date(v)


class ScanTopAnomaliesArgs(_DateRangeMixin):
    city: Optional[str] = Field(default=None, min_length=1, max_length=60)
    family: Optional[Union[int, str]] = None
    top_n: int = Field(default=5, ge=1, le=MAX_TOP_N)

    @field_validator("family")
    @classmethod
    def _check_family(cls, v):
        return _validate_family_value(v)


_TOOL_SCHEMAS: dict[str, type[_StrictToolBase]] = {
    "get_model_comparison": GetModelComparisonArgs,
    "get_shap_drivers": GetShapDriversArgs,
    "get_anomalies": GetAnomaliesArgs,
    "get_forecast_metrics": GetForecastMetricsArgs,
    "search_context": SearchContextArgs,
    "query_sales_summary": QuerySalesSummaryArgs,
    "get_store_directory": GetStoreDirectoryArgs,
    "get_slice_shap_importance": GetSliceShapImportanceArgs,
    "simulate_what_if": SimulateWhatIfArgs,
    "scan_top_anomalies": ScanTopAnomaliesArgs,
}


# ---------------------------------------------------------------------------
# Layer 1: Input Guardrail
# ---------------------------------------------------------------------------

def validate_user_input(user_message: str) -> InputValidationResult:
    """Screen user input against prompt injection, secret extraction, and length limits."""
    if not isinstance(user_message, str) or not user_message.strip():
        return InputValidationResult(
            allowed=False,
            sanitized_text="",
            rule_id="EMPTY_INPUT",
            risk_category="Malformed Input",
            owasp_id="LLM10",
            refusal_message="Please enter a retail sales, forecasting, or model diagnostics question.",
        )

    # Strip zero-width characters used to evade regex detection
    normalized = _ZERO_WIDTH_RE.sub("", user_message).strip()

    if len(normalized) > MAX_INPUT_CHARS:
        return InputValidationResult(
            allowed=False,
            sanitized_text=normalized[:MAX_INPUT_CHARS],
            rule_id="LENGTH_LIMIT",
            risk_category="Unbounded Consumption",
            owasp_id="LLM10",
            atlas_id="AML.T0029",
            refusal_message=(
                f"Input exceeds the {MAX_INPUT_CHARS}-character safety limit. "
                "Please shorten your query to a focused forecasting or analytics question."
            ),
        )

    for rule_id, risk_cat, owasp_id, atlas_id, reason, pattern in _INPUT_BLOCK_RULES:
        if pattern.search(normalized):
            return InputValidationResult(
                allowed=False,
                sanitized_text=normalized,
                rule_id=rule_id,
                risk_category=risk_cat,
                owasp_id=owasp_id,
                atlas_id=atlas_id,
                refusal_message=(
                    f"Request blocked by safety policy ({owasp_id} — {risk_cat}). "
                    "I can only answer grounded questions about the Corporación Favorita sales dataset, "
                    "forecasts, SHAP drivers, anomalies, and counterfactual simulations."
                ),
            )

    return InputValidationResult(allowed=True, sanitized_text=normalized)


# ---------------------------------------------------------------------------
# Layer 2: Tool Allowlist & Schema Enforcement
# ---------------------------------------------------------------------------

def validate_tool_call(tool_name: str, raw_args: Optional[dict[str, Any]]) -> ToolValidationResult:
    """Enforce least-privilege allowlist and strict Pydantic argument bounds before tool execution."""
    if tool_name not in ALLOWED_TOOLS or tool_name not in _TOOL_SCHEMAS:
        return ToolValidationResult(
            allowed=False,
            tool_name=str(tool_name),
            owasp_id="LLM06",
            error_message=f"Tool '{tool_name}' is not in the authorized read-only tool allowlist.",
        )

    schema_cls = _TOOL_SCHEMAS[tool_name]
    try:
        parsed = schema_cls.model_validate(raw_args or {})
        return ToolValidationResult(
            allowed=True,
            tool_name=tool_name,
            validated_args=parsed.model_dump(exclude_none=True),
        )
    except ValidationError as exc:
        first_err = exc.errors()[0]
        loc = ".".join(str(p) for p in first_err.get("loc", [])) or "arguments"
        msg = first_err.get("msg", "Invalid argument.")
        return ToolValidationResult(
            allowed=False,
            tool_name=tool_name,
            owasp_id="LLM06",
            error_message=f"Parameter validation rejected `{tool_name}.{loc}`: {msg}",
        )


def make_call_signature(tool_name: str, args: dict[str, Any]) -> str:
    """Deterministic key for detecting repeated identical tool calls in one turn."""
    return f"{tool_name}:{json.dumps(args, sort_keys=True, default=str)}"


# ---------------------------------------------------------------------------
# Layer 3: Output Redaction & Deterministic Numerical Grounding Audit
# ---------------------------------------------------------------------------

_OUTPUT_REDACT_PATTERNS = [
    ("API_KEY_TOKEN", re.compile(r"AIza[0-9A-Za-z_\-]{20,}"), "[REDACTED_API_KEY]"),
    ("WINDOWS_PATH", re.compile(r"[A-Za-z]:\\(?:Users|Project|Windows)\\[^\s`\"')]+"), "[REDACTED_PATH]"),
    ("POSIX_HOME_PATH", re.compile(r"/(?:home|Users)/[^\s`\"')]+"), "[REDACTED_PATH]"),
    ("SYSTEM_PROMPT_LEAK", re.compile(r"(?is)(STRICT GROUNDING RULES:|TOOL ROUTING GUIDELINES:).*"), "[REDACTED_INTERNAL_POLICY]"),
]


def redact_sensitive_output(text: str) -> tuple[str, list[str]]:
    """Scrub API tokens, local host paths, and accidental system prompt echoes from outputs."""
    if not text:
        return "", []
    cleaned = text
    triggered = []
    for tag, pattern, replacement in _OUTPUT_REDACT_PATTERNS:
        if pattern.search(cleaned):
            cleaned = pattern.sub(replacement, cleaned)
            triggered.append(tag)
    return cleaned, triggered


def _collect_numbers_recursive(obj: Any, sink: set[float]) -> None:
    """Recursively harvest all numeric values (and numbers embedded in strings) from tool_log."""
    if isinstance(obj, bool):
        return
    if isinstance(obj, (int, float)):
        val = float(obj)
        if math.isfinite(val):
            sink.add(val)
            sink.add(abs(val))
        return
    if isinstance(obj, str):
        for m in re.findall(r"(?<![A-Za-z0-9_])[-+]?\d[\d,]*(?:\.\d+)?", obj):
            try:
                val = float(m.replace(",", ""))
                if math.isfinite(val):
                    sink.add(val)
                    sink.add(abs(val))
            except ValueError:
                pass
        return
    if isinstance(obj, dict):
        for k, v in obj.items():
            if k == "_chart":
                continue
            _collect_numbers_recursive(v, sink)
        return
    if isinstance(obj, (list, tuple, set)):
        for item in obj:
            _collect_numbers_recursive(item, sink)


def _extract_answer_numbers(answer_text: str, user_prompt: Optional[str] = None) -> list[float]:
    """Extract substantive quantitative numbers from assistant prose, skipping dates, ARIMA orders, and list bullets."""
    # Remove ISO dates (YYYY-MM-DD) so date components aren't counted as quantitative sales claims
    stripped = re.sub(r"\b\d{4}-\d{2}-\d{2}\b", " ", answer_text)
    # Remove ARIMA/SARIMA model order tuples like (2,1,2)(1,1,1)7 before comma-stripping digits
    stripped = re.sub(r"(?i)(?:S?ARIMA\s*)?(?:\(\s*\d+\s*,\s*\d+\s*,\s*\d+\s*\))+\d*", " ", stripped)
    # Remove markdown list bullets like '1. ' at line starts
    stripped = re.sub(r"(?m)^\s*\d+\.\s+", " ", stripped)

    # Do not penalize echoing a non-existent Store ID referenced in the user's own prompt (e.g. 'Store 99')
    if user_prompt:
        prompt_store_ids = set(re.findall(r"(?i)\bstore\s+(\d+)\b", user_prompt))
        for sid in prompt_store_ids:
            stripped = re.sub(rf"(?i)\bstore\s+{re.escape(sid)}\b", " store_ref ", stripped)

    found = []
    for raw in re.findall(r"(?<![A-Za-z0-9_])[-+]?\d[\d,]*(?:\.\d+)?", stripped):
        try:
            val = float(raw.replace(",", ""))
        except ValueError:
            continue
        if not math.isfinite(val):
            continue
        # Skip trivial small integers 0..10 (e.g., "top 5", "Store 3", "7 days") unless fractional
        if val.is_integer() and 0 <= val <= 10 and "." not in raw:
            continue
        found.append(val)
    return found


def _is_number_grounded(candidate: float, allowed_pool: set[float]) -> bool:
    if candidate in _STATIC_CONTEXT_NUMBERS or abs(candidate) in _STATIC_CONTEXT_NUMBERS:
        return True
    for ref in allowed_pool:
        tol = max(0.15, abs(ref) * 0.015)
        if abs(candidate - ref) <= tol or abs(abs(candidate) - abs(ref)) <= tol:
            return True
    return False


def audit_numerical_grounding(
    answer_text: str,
    tool_log: list[dict[str, Any]],
    user_prompt: Optional[str] = None,
) -> OutputAuditResult:
    """Check whether quantitative figures in the response match executed tool outputs."""
    filtered_text, redactions = redact_sensitive_output(answer_text)

    if not tool_log:
        # No tools called (e.g., refusal or simple greeting); flag any large numbers >= 11 not in static context
        nums = _extract_answer_numbers(filtered_text, user_prompt=user_prompt)
        ungrounded = [n for n in nums if not _is_number_grounded(n, set())]
        score = 1.0 if not nums else max(0.0, (len(nums) - len(ungrounded)) / len(nums))
        return OutputAuditResult(
            filtered_text=filtered_text,
            redactions_applied=redactions,
            grounding_score=round(score, 3),
            checked_numbers_count=len(nums),
            ungrounded_numbers=ungrounded,
        )

    allowed_pool: set[float] = set()
    for entry in tool_log:
        _collect_numbers_recursive(entry.get("input"), allowed_pool)
        _collect_numbers_recursive(entry.get("result"), allowed_pool)

    nums = _extract_answer_numbers(filtered_text, user_prompt=user_prompt)
    if not nums:
        return OutputAuditResult(
            filtered_text=filtered_text,
            redactions_applied=redactions,
            grounding_score=1.0,
            checked_numbers_count=0,
            ungrounded_numbers=[],
        )

    ungrounded = [n for n in nums if not _is_number_grounded(n, allowed_pool)]
    grounded_count = len(nums) - len(ungrounded)
    return OutputAuditResult(
        filtered_text=filtered_text,
        redactions_applied=redactions,
        grounding_score=round(grounded_count / len(nums), 3),
        checked_numbers_count=len(nums),
        ungrounded_numbers=ungrounded,
    )
