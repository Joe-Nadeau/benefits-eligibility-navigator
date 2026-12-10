"""End-to-end pipeline tests: text -> extractor -> predictor.

Uses the regex extractor so no API key or network is needed.
"""

import json
from pathlib import Path

import pytest

from src import pipeline
from src.data.schema import FEATURES

CASES = Path(__file__).parent / "data"


def all_case_texts():
    texts = []
    for name in ("extraction_cases.json", "heldout_cases.json"):
        texts += [case["text"] for case in json.loads((CASES / name).read_text(encoding="utf-8"))]
    return texts


@pytest.mark.parametrize("text", all_case_texts())
def test_every_case_runs_end_to_end(text):
    result = pipeline.screen(text, extractor="regex")
    assert set(result["fields"]) == set(FEATURES)
    assert set(result["programs"]) == {"snap", "medicaid", "wic"}
    for outcome in result["programs"].values():
        if outcome["status"] == "predicted":
            assert 0.0 <= outcome["probability"] <= 1.0
            assert isinstance(outcome["eligible"], bool)
        else:
            assert outcome["missing"]


def test_complete_description_is_predicted():
    text = (
        "I'm 30. It's me, my husband and our two kids, ages 2 and 6. "
        "I make $1,900 a month. Rent is $850 a month."
    )
    programs = pipeline.screen(text, extractor="regex")["programs"]
    assert all(p["status"] == "predicted" for p in programs.values())


def test_missing_required_fields_are_not_predicted():
    programs = pipeline.screen("hi can you help me", extractor="regex")["programs"]
    assert programs["snap"] == {
        "status": "needs_input",
        "missing": ["household_size", "gross_monthly_income"],
    }
    assert "applicant_age" in programs["medicaid"]["missing"]


def test_llm_failure_falls_back_to_regex(monkeypatch):
    import src.nlp.llm_extractor as llm

    def broken(text, client=None):
        raise RuntimeError("no API key")

    monkeypatch.setattr(llm, "extract_fields", broken)
    result = pipeline.screen("I'm 30 and I make $1,900 a month.", extractor="llm")
    assert result["extractor"] == "regex (fallback)"
    assert result["fields"]["applicant_age"] == 30

def test_single_kid_counts_toward_household_size():
    from src.nlp.regex_extractor import extract_fields
    text = ("I'm a 27 y/o single mom living in Baton Rouge. I have one kid (4 years old). "
            "I make about 2000 a month and our rent is 1200.")
    assert extract_fields(text)["household_size"] == 2