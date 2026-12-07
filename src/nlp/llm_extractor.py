"""LLM-based extract_fields(text) -> dict, using the Claude API.

Design:
- The labeling rules are read from docs/data_contract.md at runtime, so the
  prompt and the hand labels follow one written source.
- The model returns structured JSON (output_config.format). The API allows at
  most 16 nullable ("union") fields per request and this schema has more, so
  the model marks unknown values with "unknown" or -1, and to_fields()
  converts them to None.
- Money comes back as amount + period; normalize.to_monthly() does the
  arithmetic, exactly as in the regex extractor.
- net_monthly_income is derived by the rules module and is never extracted.
- Responses are cached on disk (.cache/llm_extractions.json) so repeated
  evaluation runs and demos do not call the API again for the same text.

Requires the ANTHROPIC_API_KEY environment variable. The key is never read
or stored by this module; the anthropic client picks it up itself.
"""

import hashlib
import json
from pathlib import Path

from src.data.schema import FEATURES
from src.nlp.normalize import to_monthly

MODEL = "claude-haiku-5-5"
MAX_TOKENS = 4000

REPO_ROOT = Path(__file__).resolve().parents[2]
CONTRACT = REPO_ROOT / "docs" / "data_contract.md"
CACHE_FILE = REPO_ROOT / ".cache" / "llm_extractions.json"

PERIODS = ["month", "year", "week", "biweekly", "hour"]
TRISTATE = {"type": "string", "enum": ["yes", "no", "unknown"]}
YES_NO_FIELDS = [
    "has_elderly_member", "has_disabled_member", "has_pregnant_member",
    "has_child_under_5", "receives_snap", "receives_medicaid", "receives_tanf",
    "receives_lachip", "receives_lamoms", "has_medicare",
    "has_other_health_insurance", "is_louisiana_resident",
]


def _obj(properties):
    """A JSON-schema object with every property required, as the API expects."""
    return {
        "type": "object",
        "properties": properties,
        "required": list(properties),
        "additionalProperties": False,
    }


INCOME_ITEM = _obj({
    "amount": {"type": "number", "description": "The amount as stated, before any conversion."},
    "period": {"type": "string", "enum": PERIODS},
    "hours_per_week": {
        "type": "number",
        "description": "Hours per week if the period is 'hour' and hours are stated; otherwise -1.",
    },
})

SCHEMA = _obj({
    "household_size": {"type": "integer", "description": "-1 if not determinable."},
    "applicant_age": {"type": "integer", "description": "The speaker's age; -1 if not stated."},
    "earned_income": {
        "type": "array", "items": INCOME_ITEM,
        "description": "One item per stated wage amount (each earner separately). Excludes take-home pay.",
    },
    "earned_income_has_unknown_amount": {
        "type": "boolean",
        "description": "True if someone in the household works but no usable amount is stated.",
    },
    "no_earned_income": {
        "type": "boolean",
        "description": "True only if the text states that no one in the household earns wages.",
    },
    "unearned_income": {
        "type": "array", "items": INCOME_ITEM,
        "description": "One item per stated non-wage amount: unemployment, child support, VA, SSI, SSDI, Social Security, pension.",
    },
    "unearned_source_without_amount": {
        "type": "boolean",
        "description": "True if a non-wage income source is mentioned as received but with no amount.",
    },
    "no_income_at_all": {
        "type": "boolean",
        "description": "True only if the text states the household has no income of any kind.",
    },
    "rent_amount": {
        "type": "number",
        "description": "Rent or mortgage the household pays (their share if a share is stated); 0 if explicitly none; -1 if not stated.",
    },
    "rent_period": {"type": "string", "enum": PERIODS},
    "rent_includes_utilities": {"type": "boolean"},
    "utilities": {
        "type": "array", "items": INCOME_ITEM,
        "description": "One item per stated utility amount (electric, water, gas, or a total). Use hours_per_week = -1.",
    },
    **{name: TRISTATE for name in YES_NO_FIELDS},
    "has_other_health_insurance": {
        **TRISTATE,
        "description": "Private or employer insurance. Medicare, Medicaid, LaCHIP and LaMOMS have their own fields and do not count here.",
    },
})

OUTPUT_GUIDE = """
How to fill the output:
- When unsure whether the text supports a value, choose "unknown" (or -1).
  A missing value is shown to the user as an empty field to fill in; a wrong
  value looks like a fact. So an omission is always better than a guess.
- Use "unknown" (or -1 for numbers, or an empty list) for anything the text does
  not state. Never guess. Use "no" only for an explicit negative, or where the
  rules above say a value can be false.
- Report money exactly as stated, with its period. Do not convert it; the
  application does the arithmetic (rules 1 and 13 describe the conversion it
  applies to your numbers). "28k a year" is amount 28000, period "year".
  "$550 every two weeks" is period "biweekly".
- Take-home or after-tax pay goes nowhere.
- household_size counts the people living together, including the speaker,
  only when the text presents the whole household. Pets and people who live
  elsewhere do not count. An unborn child does not count.
- applicant_age is the speaker's own age, not a family member's.
"""


def _rules_text():
    """The 'Extraction and labeling rules' section of the data contract."""
    text = CONTRACT.read_text(encoding="utf-8")
    start = text.index("## Extraction and labeling rules")
    end = text.find("\n## ", start + 1)
    return text[start:end if end != -1 else None].strip()


def system_prompt():
    return (
        "You extract household information for a Louisiana benefits screening tool "
        "(SNAP, WIC, Medicaid) from a person's free-text description of their situation.\n\n"
        "Follow these labeling rules exactly:\n\n"
        f"{_rules_text()}\n{OUTPUT_GUIDE}"
    )


# ---------------------------------------------------------------- conversion

def _sum_monthly(items):
    """Sum of to_monthly() over items; None if any item cannot be converted."""
    values = []
    for item in items:
        hours = item.get("hours_per_week")
        hours = None if hours is None or hours < 0 else hours
        value = to_monthly(item["amount"], item["period"], hours)
        if value is None:
            return None
        values.append(value)
    return sum(values)


def to_fields(raw):
    """Turn the model's structured output into the FEATURES dict."""
    out = dict.fromkeys(FEATURES)

    out["household_size"] = raw["household_size"] if raw["household_size"] > 0 else None
    out["applicant_age"] = raw["applicant_age"] if raw["applicant_age"] > 0 else None

    for name in YES_NO_FIELDS:
        out[name] = {"yes": True, "no": False}.get(str(raw[name]).lower())

    # Earned income (rules 4, 10, 13)
    earned_items = raw["earned_income"]
    earned_sum = _sum_monthly(earned_items) if earned_items else None
    earned_unknown = raw["earned_income_has_unknown_amount"] or (earned_items and earned_sum is None)
    if earned_unknown:
        out["earned_monthly_income"] = None
    elif earned_items:
        out["earned_monthly_income"] = earned_sum
    elif raw["no_earned_income"] or raw["no_income_at_all"]:
        out["earned_monthly_income"] = 0

    # Gross income (rule 2): only if every source has an amount
    unearned_items = raw["unearned_income"]
    unearned_sum = _sum_monthly(unearned_items) if unearned_items else 0
    if raw["no_income_at_all"] and not earned_items and not unearned_items:
        out["gross_monthly_income"] = 0
    elif earned_unknown or raw["unearned_source_without_amount"] or unearned_sum is None:
        out["gross_monthly_income"] = None
    elif earned_items or unearned_items:
        out["gross_monthly_income"] = (earned_sum or 0) + unearned_sum

    # Rent (rules 4, 11) and utilities (rule 5)
    if raw["rent_amount"] >= 0:
        out["rent_monthly"] = to_monthly(raw["rent_amount"], raw["rent_period"])
    if not raw["rent_includes_utilities"] and raw["utilities"]:
        out["utilities_monthly"] = _sum_monthly(raw["utilities"])

    # net_monthly_income stays None: the rules module derives it.
    return out


# ---------------------------------------------------------------- API + cache

_client = None


def _get_client():
    global _client
    if _client is None:
        import anthropic  # imported here so the rest of the module works without it
        _client = anthropic.Anthropic()
    return _client


def _cache_key(text, prompt):
    payload = json.dumps([MODEL, prompt, SCHEMA, text], sort_keys=True)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _load_cache():
    try:
        return json.loads(CACHE_FILE.read_text(encoding="utf-8"))
    except (FileNotFoundError, json.JSONDecodeError):
        return {}


def _save_cache(cache):
    CACHE_FILE.parent.mkdir(exist_ok=True)
    CACHE_FILE.write_text(json.dumps(cache, indent=1), encoding="utf-8")


def call_model(text, client=None):
    """Send one description to the model and return its raw structured output."""
    prompt = system_prompt()
    key = _cache_key(text, prompt)
    cache = _load_cache()
    if key in cache:
        return cache[key]

    client = client or _get_client()
    response = client.messages.create(
        model=MODEL,
        max_tokens=MAX_TOKENS,
        system=prompt,
        messages=[{"role": "user", "content": f"Description:\n{text}"}],
        output_config={"format": {"type": "json_schema", "schema": SCHEMA}},
    )
    if response.stop_reason in ("refusal", "max_tokens"):
        raise RuntimeError(f"LLM extraction stopped early: {response.stop_reason}")
    body = next(block.text for block in response.content if block.type == "text")
    raw = json.loads(body)

    cache[key] = raw
    _save_cache(cache)
    return raw


def extract_fields(text, client=None):
    """Return all FEATURES keys; None for anything not stated."""
    if not text or not text.strip():
        return dict.fromkeys(FEATURES)
    return to_fields(call_model(text, client))


if __name__ == "__main__":
    # Quick check from the command line:
    #   python -m src.nlp.llm_extractor "I'm 24, single mom, I make $1,800 a month."
    import sys

    sample = " ".join(sys.argv[1:]) or "I'm 24 and pregnant. I make $1,800 a month and live in Baton Rouge."
    print(f"Text: {sample}\n")
    for field, value in extract_fields(sample).items():
        if value is not None:
            print(f"  {field:<28} {value}")