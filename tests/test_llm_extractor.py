"""Offline tests for src/nlp/llm_extractor.py.

No API key or network needed: a fake client returns a fixed model response,
so these tests check the conversion from the model's output to FEATURES.
"""

import json
from types import SimpleNamespace

import pytest

from src.data.schema import FEATURES
from src.nlp import llm_extractor as llm


def blank_raw(**overrides):
    """A model response that states nothing."""
    raw = {
        "household_size": -1, "applicant_age": -1,
        "earned_income": [], "earned_income_has_unknown_amount": False,
        "no_earned_income": False, "unearned_income": [],
        "unearned_source_without_amount": False, "no_income_at_all": False,
        "rent_amount": -1, "rent_period": "month", "rent_includes_utilities": False,
        "utilities": [],
        **{name: "unknown" for name in llm.YES_NO_FIELDS},
    }
    raw.update(overrides)
    return raw


def item(amount, period="month", hours=-1):
    return {"amount": amount, "period": period, "hours_per_week": hours}


class FakeClient:
    """Stands in for anthropic.Anthropic(); records calls."""

    def __init__(self, raw):
        self.raw = raw
        self.calls = 0
        self.messages = self

    def create(self, **kwargs):
        self.calls += 1
        block = SimpleNamespace(type="text", text=json.dumps(self.raw))
        return SimpleNamespace(content=[block], stop_reason="end_turn")


@pytest.fixture(autouse=True)
def temp_cache(tmp_path, monkeypatch):
    monkeypatch.setattr(llm, "CACHE_FILE", tmp_path / "cache.json")


def test_blank_response_gives_all_none():
    out = llm.to_fields(blank_raw())
    assert set(out) == set(FEATURES)
    assert all(v is None for v in out.values())


def test_money_is_converted_by_normalize():
    out = llm.to_fields(blank_raw(earned_income=[item(13.75, "hour", 40)]))
    assert out["earned_monthly_income"] == 2382  # c06
    assert out["gross_monthly_income"] == 2382


def test_hourly_without_hours_makes_income_unknown():
    out = llm.to_fields(blank_raw(earned_income=[item(25, "hour"), item(18, "hour", 20)]))
    assert out["earned_monthly_income"] is None  # c07, rule 13
    assert out["gross_monthly_income"] is None


def test_unearned_only():
    out = llm.to_fields(blank_raw(no_earned_income=True, unearned_income=[item(800), item(900)]))
    assert out["earned_monthly_income"] == 0  # c08
    assert out["gross_monthly_income"] == 1700


def test_source_without_amount_blocks_gross():
    out = llm.to_fields(blank_raw(
        earned_income=[item(550, "biweekly")], unearned_source_without_amount=True
    ))
    assert out["earned_monthly_income"] == 1191  # c09
    assert out["gross_monthly_income"] is None  # rule 2


def test_no_income_at_all():
    out = llm.to_fields(blank_raw(no_income_at_all=True))
    assert out["earned_monthly_income"] == 0  # c11
    assert out["gross_monthly_income"] == 0


def test_rent_including_utilities():
    out = llm.to_fields(blank_raw(
        rent_amount=1200, rent_includes_utilities=True, utilities=[item(100)]
    ))
    assert out["rent_monthly"] == 1200  # c22, rule 5
    assert out["utilities_monthly"] is None


def test_explicit_zero_rent_and_utility_sum():
    out = llm.to_fields(blank_raw(rent_amount=0, utilities=[item(150), item(50), item(70)]))
    assert out["rent_monthly"] == 0
    assert out["utilities_monthly"] == 270  # c23


def test_yes_no_unknown():
    out = llm.to_fields(blank_raw(receives_snap="yes", has_disabled_member="no"))
    assert out["receives_snap"] is True
    assert out["has_disabled_member"] is False
    assert out["receives_tanf"] is None


def test_net_income_is_never_extracted():
    out = llm.to_fields(blank_raw(earned_income=[item(2000)]))
    assert out["net_monthly_income"] is None


def test_extract_fields_uses_client_and_cache():
    client = FakeClient(blank_raw(applicant_age=24, household_size=2))
    first = llm.extract_fields("I'm 24, me and my kid.", client=client)
    second = llm.extract_fields("I'm 24, me and my kid.", client=client)
    assert first["applicant_age"] == 24 and first["household_size"] == 2
    assert first == second
    assert client.calls == 1  # the second call came from the cache


def test_empty_text_skips_the_api():
    client = FakeClient(blank_raw())
    assert all(v is None for v in llm.extract_fields("   ", client=client).values())
    assert client.calls == 0


def test_system_prompt_contains_the_rules():
    prompt = llm.system_prompt()
    assert "Extraction and labeling rules" in prompt
    assert "4.33" in prompt  # rule 13 is included