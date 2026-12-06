"""Convert a stated amount of money to a monthly figure.

Both extractors (regex and LLM) find an amount plus a pay period in the text
and call to_monthly() to do the arithmetic, so the conversion rule lives in
one place (labeling rules 1 and 13 in docs/data_contract.md).
"""

WEEKS_PER_MONTH = 4.33

# Allowed period names. Extractors must produce exactly one of these.
#   "month"    amount per month
#   "year"     amount per year
#   "week"     amount per week
#   "biweekly" amount every two weeks
#   "hour"     amount per hour (needs hours_per_week)
PERIODS = {"month", "year", "week", "biweekly", "hour"}


def to_monthly(amount, period, hours_per_week=None):
    """Return the monthly amount, rounded to the nearest dollar, or None.

    Returns None when the amount is missing, the period is unknown, or the
    period is "hour" and the hours per week were not stated (rule 13:
    "full time" alone is not enough).
    """
    if amount is None or period not in PERIODS:
        return None

    if period == "month":
        monthly = amount
    elif period == "year":
        monthly = amount / 12
    elif period == "week":
        monthly = amount * WEEKS_PER_MONTH
    elif period == "biweekly":
        monthly = amount / 2 * WEEKS_PER_MONTH
    else:  # "hour"
        if hours_per_week is None:
            return None
        monthly = amount * hours_per_week * WEEKS_PER_MONTH

    # int(x + 0.5) rounds .5 up, like the hand-labeled values.
    # Python's round() would round 2381.5 to the even number 2382 here,
    # but 2380.5 to 2380, which is not how the labels were computed.
    return int(monthly + 0.5)