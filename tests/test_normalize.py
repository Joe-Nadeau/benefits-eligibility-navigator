"""Tests for src/nlp/normalize.py.

Expected values come from the hand-labeled cases in
tests/data/extraction_cases.json, so passing tests mean the conversion
matches the labels.
"""

import pytest

from src.nlp.normalize import to_monthly


@pytest.mark.parametrize(
    "amount, period, hours, expected",
    [
        (1875, "month", None, 1875),    # c01
        (28000, "year", None, 2333),    # c05
        (13.75, "hour", 40, 2382),      # c06
        (550, "biweekly", None, 1191),  # c09
        (65000, "year", None, 5417),    # c21
        (45000, "year", None, 3750),    # c20
        (500, "week", None, 2165),
    ],
)
def test_conversions(amount, period, hours, expected):
    assert to_monthly(amount, period, hours) == expected


def test_hourly_without_hours_is_none():
    # Rule 13: "full time" alone is not enough (c07).
    assert to_monthly(25, "hour") is None


def test_unknown_period_is_none():
    assert to_monthly(100, "fortnight") is None


def test_missing_amount_is_none():
    assert to_monthly(None, "month") is None


def test_zero_is_kept():
    # Rule 4: an explicit zero is a value, not a missing one.
    assert to_monthly(0, "month") == 0