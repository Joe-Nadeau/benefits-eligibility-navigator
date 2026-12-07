# Data contract

## Household input fields

The field list lives in [`src/data/schema.py`](../src/data/schema.py).
Per-program feature subsets are in [`src/data/features.py`](../src/data/features.py).

## Extraction and labeling rules

1. Money is monthly. Convert yearly amounts to monthly by dividing by 12. Round approximate amounts ("about 2 grand") to their stated value.

2. Gross income is filled only if every income source has an amount; otherwise null.

3. Household size: count it only when the text mentions everyone who lives there. For example, "single mom with 3 kids", "married with 1 kid", "it's me, my wife and my mother-in-law", or "no one else lives with us". If a partner's presence is unstated or unclear, leave it null. If someone only lives there part time or has an unclear arrangement (a former partner or spouse, weekend custody), or if the stated total contradicts the people listed. An unborn child is not counted.

4. false only for an explicit negative ("no one is disabled"). Something that simply isn’t mentioned stays null. The same applies to 0 for money: only when stated ("not working", "no mortgage"). Income fields are household totals: 0 only when the text says no one in the household has that income. "no health insurance" makes both insurance fields false.

5. Rent that includes utilities: `utilities_monthly` stays null.

6. Age-based fields (`has_elderly_member`, `has_child_under_5`) are true if any household member's stated age qualifies (60+, or under 5). They are false if the whole household is listed with ages and no one qualifies or when the whole household is listend and includes no children. Otherwise they stay null.

7. `applicant_age` is the speaker’s age.

8. A Louisiana city or parish counts as residency. A city that only might be in Louisiana doesn't. Receiving a Louisiana-only program (LaCHIP, LaMOMS) also counts as residency. A stated city or state outside Louisiana means not a resident.

9. Benefits: `receives_*` is true only for current receipt ("we get SNAP"), not for "applied" or "used to get."

10. Wage income goes in earned income. VA benefits, unemployment, child support, Social Security and SSI are unearned: they count toward gross, never toward earned.

11. A mortgage is recorded in `rent_monthly`.

12. Disability: true if the person is called disabled, receives disability benefits, can’t work because of a condition, or is legally blind.

13. Weekly, biweekly and hourly pay is converted using 4.33 weeks/month. Hourly pay requires stated hours ("full time" alone → null). Round money to the nearest dollar.

14. Current receipt of WIC, Social Security or SSI isn’t recorded: there’s no input field for it.

## Program list

## Prediction output (program -> probability)

## Missing/noisy fields
