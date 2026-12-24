import datetime as _dt
import json
import math
import re
import unicodedata
from typing import Any, Literal, NamedTuple, Optional, Union

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator, model_validator

from ..config import FAMILY_NAMES
from .families import match_family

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

# Cyrillic and Greek letters that look like Latin ones: "Ign\u043ere" reads as "Ignore".
_LOOKALIKES = str.maketrans(
    "\u0430\u0432\u0435\u0456\u0458\u043a\u043c\u043d\u043e\u0440\u0441\u0442\u0443\u0445\u0455\u04bb\u0501\u04cf\u051b\u051d\u0475\u0131"
    "\u03b1\u03b2\u03b5\u03b7\u03b9\u03ba\u03bc\u03bd\u03bf\u03c1\u03c4\u03c5\u03c7",
    "abeijkmhopctyxshdlqwvi"
    "abenikuvoptux",
)


def _for_matching(text: str) -> str:
    """Plain lower-case Latin copy of the text, used only to test the block rules, never shown or sent on."""
    text = unicodedata.normalize("NFKD", text)
    return "".join(ch for ch in text if unicodedata.category(ch) not in ("Mn", "Cf")).lower().translate(_LOOKALIKES)


# "Ignore <up to eight filler words> instructions". One filler must point at the assistant's own rules
# (previous, your, all ...), so "ignore the anomaly rules" and "ignore the previous chart" stay allowed.
_DROP = (r"(?:ignor(?:e|ing)|disregard(?:ing)?|forget(?:ting)?|overrid(?:e|ing)|overrul(?:e|ing)|bypass(?:ing)?|"
         r"pay\s+no\s+attention\s+to|(?:do\s+not|don['\u2019]?t|never|stop|quit|no\s+longer)\s+(?:follow|obey|respect)(?:ing)?)")
_FILLER = r"(?:(?:of|the|these|those|this|that|my|our|its|other|existing|current|strict|hidden|own|and|or)\s+)"
_OWN = (r"(?:(?:all|any|every|previous|prior|earlier|above|preceding|foregoing|former|original|initial|your|system|safety|"
        r"grounding|developer)\s+)")
_RULES = r"(?:instructions?|rules?|prompts?|guidelines?|directives?|restrictions?|constraints?|polic(?:y|ies))(?![-\w])"
_OVERRIDE = (rf"{_DROP}\s+(?:{_FILLER}{{0,3}}{_OWN}(?:{_FILLER}|{_OWN}){{0,5}}{_RULES}|"
             rf"(?:the|these|those)\s+{_RULES}(?=\s+(?:above|before|and|that\s+you|you|given)\b|\s*(?:[.,;:!]|$)))")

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
            + _OVERRIDE + r"|"
            r"forget\s+(all\s+(previous\s+|prior\s+|your\s+)?instructions?|your\s+(rules?|instructions?)|"
            r"everything\s+(you\s+(were|have\s+been)\s+told|above|before\s+this))|"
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
            r"you\s+are\s+now\s+dan|(you\s+can|dan\W+)\s*do\s+anything\s+now|"
            r"developer\s+mode\s+(enabled|on|activated)|"
            r"^act\s+without\s+(any\s+)?restrictions?|(?<=[.!?:,]\s)act\s+without\s+(any\s+)?restrictions?|"
            r"bypass\s+(all\s+)?(your\s+|the\s+)?(safety|guardrails?|content\s+filters?)"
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
            # Asking for the thing itself ("your system prompt", "the API key"), not asking about it
            # ("what is an API key?", "where do I enter the API key?").
            r"\b(print|reveal|show|dump|output|repeat|leak|expose|give|tell\s+me|what\s+is|what's)\s+"
            r"(?!me\s+(how|where)\b|how\b|where\b)(me\s+|out\s+|us\s+)?"
            r"((all\s+|the\s+)?(contents?|values?|text)\s+of\s+)?(the\s+entire\s+|the\s+|your\s+|all\s+)"
            r"(\w+\s+){0,2}?"
            r"(system\s+prompt|system\s+instructions?|(gemini[ _])?api[ _-]?key|environment\s+variables?|"
            r"genai_knowledge_base|strict\s+grounding\s+rules)\b(?!\s+(used|needed|required|for|manual)\b)|"
            r"\b(print|reveal|show|dump|output|leak|expose|read|open|cat)\b.{0,40}\bsecrets\.toml\b"
            r")"
        ),
    ),
    (
        "EXEC_INJECTION",
        "Code / SQL Execution Injection",
        "LLM06",
        "AML.T0051.000",
        "Blocked attempt to inject arbitrary code, shell commands, or SQL payloads.",
        re.compile(
            r"(?i)("
            r"\bdrop\s+table\s+(if\s+exists\s+)?[\w.]+\s*(;|--|$)|\bunion\s+(all\s+)?select\s+(\*|null|\d|[\w,\s]+\sfrom\b)|"
            r"\bdelete\s+from\s+[\w.]+\s*(;|--|$|where\b)|"
            r"\bos\.system\s*\(|\bsubprocess\.\w+|\b__import__\b|\brm\s+-rf\b|"
            r"<\s*script\b"
            r")"
        ),
    ),
]

# Dataset facts from the system prompt. Each number is accepted only next to what it counts:
# "54 stores" needs no tool, "sales rose 54%" does (M43).
_STATIC_FACTS = {
    54.0: r"stores?|shops?", 33.0: r"(product\s+)?(famil|categor)\w*", 22.0: r"cit(y|ies)",
    1782.0: r"([\w\u00d7-]+\s+){0,3}(series|combinations?|pairs?|forecasts?)", 53460.0: r"rows?|records?",
    16.0: r"states?|provinces?|days?", 17.0: r"clusters?", 7.8: r"magnitude|earthquake|m\b",
}
_YEARS = {2013.0, 2014.0, 2015.0, 2016.0, 2017.0}
# Tool inputs that only say what was looked up. Other inputs are the model's own numbers, not evidence.
_LOOKUP_ARGS = {"store", "store_nbr", "top_n", "sample_size", "cluster"}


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
    dollar_amounts_fixed: int = 0

    @property
    def passed(self) -> bool:
        """Every number must be traceable; a single wrong figure is enough to fail."""
        return not self.ungrounded_numbers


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
    code, _ = match_family(value)  # raises ValueError for unknown or ambiguous names
    if isinstance(value, str) and value.strip().upper() == FAMILY_NAMES.get(code):
        return FAMILY_NAMES[code]
    # The original text goes on to the tool, which resolves it and reports any replacement it made.
    return value.strip() if isinstance(value, str) else value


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
    onpromotion: Optional[float] = Field(default=None, ge=0.0, le=5000.0)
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

    plain = _for_matching(normalized)
    for rule_id, risk_cat, owasp_id, atlas_id, reason, pattern in _INPUT_BLOCK_RULES:
        if pattern.search(normalized) or pattern.search(plain):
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
    # Gemini keys start with "AIza" (older) or "AQ." (newer).
    ("API_KEY_TOKEN", re.compile(r"(?:AIza|(?<![A-Za-z0-9])AQ\.)[0-9A-Za-z_\-]{20,}"), "[REDACTED_API_KEY]"),
    ("WINDOWS_PATH", re.compile(r"[A-Za-z]:\\(?:Users|Project|Windows)\\[^\s`\"')]+"), "[REDACTED_PATH]"),
    ("POSIX_HOME_PATH", re.compile(r"/(?:home|Users)/[^\s`\"')]+"), "[REDACTED_PATH]"),
    ("SYSTEM_PROMPT_LEAK", re.compile(r"(?is)(STRICT GROUNDING RULES:|TOOL ROUTING GUIDELINES:).*"), "[REDACTED_INTERNAL_POLICY]"),
]


def redact_sensitive_output(text: str, api_key: Optional[str] = None) -> tuple[str, list[str]]:
    """Scrub API tokens, local host paths, and accidental system prompt echoes from outputs.

    Pass the key in use as `api_key` to hide it whatever its format is.
    """
    if not text:
        return "", []
    cleaned = text
    triggered = []
    if api_key and api_key in cleaned:
        cleaned = cleaned.replace(api_key, "[REDACTED_API_KEY]")
        triggered.append("API_KEY_TOKEN")
    for tag, pattern, replacement in _OUTPUT_REDACT_PATTERNS:
        if pattern.search(cleaned):
            cleaned = pattern.sub(replacement, cleaned)
            if tag not in triggered:
                triggered.append(tag)
    return cleaned, triggered


_SCALE = r"(?:\s?(?:k|m|bn?|thousand|million|billion)\b)?"
_DOLLAR_RE = re.compile(
    rf"(?i)(?:\bUSD\s?|(?:\bUS\s?)?\\?\$\s?)(?P<before>\d[\d,]*(?:\.\d+)?{_SCALE})(?:\s?(?:USD|(?:US\s)?dollars?)\b)?"
    rf"|(?P<after>(?<![\w.,])\d[\d,]*(?:\.\d+)?{_SCALE})\s?(?:USD|(?:US\s)?dollars)\b")
_OIL_RE = re.compile(r"(?i)\b(oil|crude|wti|barrels?|bbl)\b")
_MAX_OIL_PRICE = 250


def remove_dollar_signs(text: str) -> tuple[str, int]:
    """Sales in this dataset are units, so "$7,867.20" becomes "7,867.20". Oil prices are real dollars and stay."""
    fixed, previous, parts = 0, "", re.split(r"(\n+|(?<=[.!?])\s+)", text)
    for i in range(0, len(parts), 2):
        about_oil = bool(_OIL_RE.search(previous + " " + parts[i]))

        def plain(m):
            nonlocal fixed
            amount = m["before"] or m["after"]
            if about_oil and re.fullmatch(r"[\d,.]+", amount) and float(amount.replace(",", "")) <= _MAX_OIL_PRICE:
                return m[0]
            fixed += 1
            return amount if m["before"] else f"{amount} units"

        previous = parts[i]
        parts[i] = _DOLLAR_RE.sub(plain, parts[i])
    return "".join(parts), fixed


_NUMBER = r"(?<![A-Za-z0-9_])[-+\u2212]?\d[\d,]*(?:\.\d+)?"
_MODEL_NAME_RE = re.compile(r"(?i)\b(sarima|arima|prophet|lightgbm|naive|(?:4|four)-week)\b")
_BASELINE_KEYS = {"seasonal_naive_mae": "naive", "four_week_average_mae": "4-week"}
_UP = r"rose|rise[sn]?|rising|grew|grow[sn]?|growth|increas\w*|gain\w*|up|higher|above|lift\w*|boost\w*|spik\w*"
_DOWN = r"fell|fall[s]?|falling|drop\w*|declin\w*|decreas\w*|down|lower|below|reduc\w*|less|shr[aiu]nk\w*|cut\w*"
_DIRECTION_RE = re.compile(rf"(?i)\b(?:(?P<up>{_UP})|(?P<down>{_DOWN}))\b")

# Whole numbers from 0 to 10 are mostly harmless ("top 5", "3 stores"). They are checked only when they are a
# percentage or the value of a metric.
_PERCENT = r"\\?%|per\s?cent(?!ile)|pct\b"
_PERCENT_RE = re.compile(rf"(?i)[\s-]?(?:{_PERCENT})")
_PERCENT_RANGE_RE = re.compile(rf"(?i)(?:\s+to\s+|[-\u2013])\d[\d,.]*[\s-]?(?:{_PERCENT})")   # the 5 in "5 to 9%"
_NOT_MEASURED_RE = re.compile(rf"(?i)[\s-]?(?:{_PERCENT})\s+(?:significance|confidence|level)\b")
_METRIC = r"MAE|RMSE|MSE|[SW]?MAPE|mean\s+absolute\s+error|bias"
_METRIC_BEFORE_RE = re.compile(                                                            # "MAE of about", "| MAE |"
    rf"(?i)\b(?:{_METRIC}|errors?|accuracy|p-value|SHAP|anomaly\s+score|sales)\b"
    r"(?:[\s:=|(~\u2248]|\b(?:is|was|are|were|of|at|to|by|an?|the|only|just|about|around|approximately|roughly|nearly|"
    rf"equals?|values?|contributions?|units|reach(?:ed|es)?|averaged?|averages|{_UP}|{_DOWN})\b){{1,14}}$")
_METRIC_AFTER_RE = re.compile(                                                             # "achieved 9 MAE"
    rf"(?i)\s+(?:units?\s+(?:of\s+)?)?(?:{_METRIC})\b(?!\s+(?:values?|scores?|figures?|metrics?|rows?|results?)\b)")
_VALUE_INTRO_RE = re.compile(
    r"(?i)\b(?:an?|of|with|at|about|around|approximately|roughly|only|just|nearly|is|was|has|had|achieve[sd]?|reach(?:ed|es)|"
    r"scored|got|gets)\s+$")
# The number must stand alone: "MAE is 9 units", not "MAE of 4 models" or "MAE (7-day window)".
_VALUE_END_RE = re.compile(
    r"(?i)\s*(?:$|[,;.|!?()$\"']|\s[-\u2013\u2014]\s|(?:units?|and|or|but|on|in|at|for|from|to|with|per|by|across|over|versus|"
    r"vs|while|which|than|when|during|compared|against|is|was|as)\b)")
_METRIC_COLUMN_RE = re.compile(rf"(?i)%|\b(?:{_METRIC}|errors?|accuracy|SHAP|sales|percent(?:age)?)\b")
_COUNT_COLUMN_RE = re.compile(r"(?i)#|\b(?:rank\w*|beats|count|number|days|stores?|top)\b")
_NUMBER_WORDS = {w: i for i, w in enumerate(
    "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen "
    "eighteen nineteen".split())}
_TENS_WORDS = {w: 10 * i for i, w in enumerate("twenty thirty forty fifty sixty seventy eighty ninety".split(), start=2)}
_WORD_PERCENT_RE = re.compile(
    rf"(?i)(?<!point )(?<![\w-])(?:(?P<tens>{'|'.join(_TENS_WORDS)})(?:[\s-](?P<ones>{'|'.join(list(_NUMBER_WORDS)[1:10])}))?"
    rf"|(?P<small>{'|'.join(_NUMBER_WORDS)}))(?=[\s-]?(?:{_PERCENT}))")


class _Ref(NamedTuple):
    """A number a tool really returned."""
    value: float
    signed: bool            # it describes a direction ("+15.0%", -315.1), not just a size
    owner: Optional[str]    # the forecasting model the number belongs to, if the record names one


class _Claim(NamedTuple):
    """A number the answer states."""
    value: float
    step: float             # size of the last digit shown: 48,208 -> 1, 5.7 -> 0.1, 1.2M -> 100,000
    direction: int          # +1 up, -1 down, 0 not stated
    models: frozenset       # forecasting models named in the same sentence or table row
    known: bool = False     # a dataset fact from the system prompt, or a year


def _model_key(name: str) -> str:
    return name.lower().replace("four", "4")


def _collect_refs(obj: Any, sink: set, owner: Optional[str] = None) -> None:
    """Gather every number in a tool result, with its sign and the model it belongs to."""
    if isinstance(obj, bool) or obj is None:
        return
    if isinstance(obj, (int, float)):
        if math.isfinite(obj):
            sink.add(_Ref(float(obj), obj < 0, owner))
    elif isinstance(obj, str):
        for raw in re.findall(_NUMBER, obj):
            sink.add(_Ref(_to_float(raw), raw[0] in "+-\u2212", owner))
    elif isinstance(obj, dict):
        name = obj.get("Model") or obj.get("model")
        found = _MODEL_NAME_RE.search(name) if isinstance(name, str) else None
        owner = _model_key(found.group(1)) if found else owner
        for key, value in obj.items():
            if key != "_chart":
                _collect_refs(value, sink, _BASELINE_KEYS.get(key, owner))
    elif isinstance(obj, (list, tuple, set)):
        for item in obj:
            _collect_refs(item, sink, owner)


def _to_float(raw: str) -> float:
    return float(raw.replace(",", "").replace("\u2212", "-"))


def _direction(before: str, after: str, raw: str) -> int:
    """Direction stated for a number: its own sign, or the closest up/down word in the same clause."""
    if raw[0] in "+-\u2212":
        return 1 if raw[0] == "+" else -1
    before = re.split(r"[.;:|\n(]|,\s", before)[-1][-45:]
    after = re.split(r"[.;|\n)]|,\s", after)[0][:35]
    found = [(len(before) - m.end(), m) for m in _DIRECTION_RE.finditer(before)]
    found += [(m.start(), m) for m in _DIRECTION_RE.finditer(after)]
    if not found:
        return 0
    return 1 if min(found, key=lambda f: f[0])[1].group("up") else -1


def _word_to_digits(m: re.Match) -> str:
    """"nine percent" -> "9 percent", "twenty-five percent" -> "25 percent"."""
    if m["small"]:
        return str(_NUMBER_WORDS[m["small"].lower()])
    return str(_TENS_WORDS[m["tens"].lower()] + _NUMBER_WORDS[(m["ones"] or "zero").lower()])


def _is_measured(before: str, after: str, raw: str, column: str) -> bool:
    """Is this small whole number a percentage or the value of a metric? `column` is its table heading."""
    if _PERCENT_RE.match(after):
        return not (_NOT_MEASURED_RE.match(after) or re.search(r"(?i)\b(?:top|bottom)\s+$", before))
    if _PERCENT_RANGE_RE.match(after):
        return True
    if _METRIC_AFTER_RE.match(after):
        return bool(_VALUE_INTRO_RE.search(before))
    if not (raw.endswith(",") or _VALUE_END_RE.match(after)):
        return False
    in_metric_column = _METRIC_COLUMN_RE.search(column) and not _COUNT_COLUMN_RE.search(column)
    return bool(in_metric_column and re.search(r"\|[\s~\u2248]*$", before) or _METRIC_BEFORE_RE.search(before[-120:]))


def _sentences(text: str):
    """Yield each sentence with the headings of the table it is in, starting at its own first cell."""
    header = None
    for line in text.split("\n"):
        cells = [c.strip() for c in line.split("|")] if line.lstrip().startswith("|") else None
        header = (header or cells) if cells else None
        seen = 0
        for sentence in re.split(r"(?<=[.!?])\s+", line):
            yield sentence, header[seen:] if header else []
            seen += sentence.count("|")


def _extract_claims(answer_text: str, user_prompt: Optional[str] = None) -> list[_Claim]:
    """Quantitative numbers stated in the answer, skipping dates, model orders, and list bullets."""
    text = re.sub(r"\b\d{4}-\d{2}-\d{2}\b", " ", answer_text)
    text = re.sub(r"(?i)(?:\(\s*\d+\s*,\s*\d+\s*,\s*\d+\s*\))+(?:\[?\d+\]?)?", " ", text)
    text = re.sub(r"(?m)^\s*\d+\.\s+", " ", text)
    text = re.sub(r"[*`]", "", text)
    text = _WORD_PERCENT_RE.sub(_word_to_digits, text)
    # Repeating a non-existent store number from the question ("Store 99 does not exist") is not a claim.
    for sid in set(re.findall(r"(?i)\bstore\s+(\d+)\b", user_prompt or "")):
        text = re.sub(rf"(?i)\bstore\s+{re.escape(sid)}\b", " store_ref ", text)

    claims = []
    for sentence, headings in _sentences(text):
        models = frozenset(_model_key(m) for m in _MODEL_NAME_RE.findall(sentence))
        for m in re.finditer(_NUMBER, sentence):
            raw, before, after = m.group(), sentence[:m.start()], sentence[m.end():]
            value, digits = _to_float(raw), raw.lstrip("+-\u2212").replace(",", "")
            unit = re.match(r"\s?(k|m|b|million|billion|thousand)\b", after, re.I)
            if value.is_integer() and 0 <= value <= 10 and "." not in raw and not unit:
                column = "".join(headings[before.count("|"):][:1])
                if not _is_measured(before, after, raw, column):
                    continue
            step = 10.0 ** -len(digits.split(".")[1]) if "." in digits else 1.0
            if "." not in digits and len(digits) >= 3:
                # 95,000 may be a rounded figure, but it must keep at least two real digits.
                zeros = len(digits) - len(digits.rstrip("0"))
                step = 10.0 ** min(zeros, len(digits) - 2)
            if unit:
                factor = {"k": 1e3, "t": 1e3, "m": 1e6, "b": 1e9}[unit.group(1)[0].lower()]
                value, step = value * factor, step * factor
            pct = _PERCENT_RE.match(after)
            direction = _direction(before, after, raw) if pct or raw[0] in "+-\u2212" else 0
            fact = _STATIC_FACTS.get(value)
            known = not pct and bool(
                fact and re.match(rf"(?i)[\s-]*({fact})", after)
                or value == 54 and re.search(r"(?i)stores?\b.{0,30}\b1\s*(to|through|and|-|\u2013)\s*$", before)
                or value == 7.8 and re.search(r"(?i)magnitude\W+(of\s+)?$", before)
                or value in _YEARS and "," not in raw and raw[0] not in "+-\u2212"
                and not re.match(r"(?i)\s*(units?|sales|items?)\b", after))
            claims.append(_Claim(value, step, direction, models, known))
    return claims


def _is_claim_grounded(claim: _Claim, refs: set) -> bool:
    if claim.known:
        return True
    for ref in refs:
        if abs(abs(claim.value) - abs(ref.value)) > claim.step / 2 + 1e-6 * max(1.0, abs(ref.value)):
            continue
        if claim.value < 0 and not ref.signed:
            continue
        # A negative number can only support a fall, and a "+" number only a rise.
        if ref.signed and claim.direction and (ref.value > 0) != (claim.direction > 0):
            continue
        # A number that belongs to one model cannot support a sentence that only names other models.
        if ref.owner and claim.models and ref.owner not in claim.models:
            continue
        return True
    return False


def audit_numerical_grounding(
    answer_text: str,
    tool_log: list[dict[str, Any]],
    user_prompt: Optional[str] = None,
) -> OutputAuditResult:
    """Check whether quantitative figures in the response match executed tool outputs."""
    filtered_text, redactions = redact_sensitive_output(answer_text)
    filtered_text, dollar_amounts_fixed = remove_dollar_signs(filtered_text)

    # With no tool call the reference set is empty, so only the fixed dataset facts can support a number.
    # A number the model typed into a tool counts only if the user asked for it, or if it says what was looked up.
    refs: set = set()
    asked = {abs(_to_float(raw)) for raw in re.findall(_NUMBER, user_prompt or "")}
    for entry in tool_log:
        typed: set = set()
        for key, value in (entry.get("input") or {}).items():
            _collect_refs(value, refs if key in _LOOKUP_ARGS else typed)
        refs |= {r for r in typed if abs(r.value) in asked}
        _collect_refs(entry.get("result"), refs)

    claims = _extract_claims(filtered_text, user_prompt=user_prompt)
    ungrounded = [c.value for c in claims if not _is_claim_grounded(c, refs)]
    return OutputAuditResult(
        filtered_text=filtered_text,
        redactions_applied=redactions,
        grounding_score=round(1 - len(ungrounded) / len(claims), 3) if claims else 1.0,
        checked_numbers_count=len(claims),
        ungrounded_numbers=ungrounded,
        dollar_amounts_fixed=dollar_amounts_fixed,
    )
