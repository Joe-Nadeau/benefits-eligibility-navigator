"""Rule-based (regex) baseline for extract_fields(text) -> dict.

Follows the labeling rules in docs/data_contract.md. Anything the rules
cannot settle from the wording stays None. Money is found as an amount plus
a pay period and converted by normalize.to_monthly().

This is a baseline on purpose: it handles common phrasings and fails on
paraphrase, typos and anything that needs judgment. That gap is what the
LLM extractor is compared against.
"""

import re

from src.data.schema import FEATURES
from src.nlp.normalize import to_monthly

# ---------------------------------------------------------------- word lists

LA_PLACES = {
    # Cities and towns (roughly 8,000+ residents)
    "new orleans", "baton rouge", "shreveport", "lafayette", "lake charles",
    "kenner", "bossier city", "monroe", "alexandria", "houma", "metairie",
    "marrero", "new iberia", "laplace", "slidell", "ruston",
    "sulphur", "hammond", "bayou cane", "shenandoah", "natchitoches",
    "gretna", "chalmette", "opelousas", "estelle", "zachary", "thibodaux",
    "pineville", "crowley", "baker", "minden", "harvey", "mandeville",
    "covington", "denham springs", "gonzales", "abbeville", "eunice",
    "bogalusa", "jennings", "morgan city", "youngsville", "broussard",
    "west monroe", "carencro", "bastrop", "deridder", "plaquemine",
    "leesville", "westwego", "river ridge", "terrytown",
    "breaux bridge", "ville platte", "tallulah", "donaldsonville",
    "st. martinville", "port allen", "rayne", "springhill",
    # Parishes (the word "parish" also counts on its own). Names that are
    # also common words or first names (Grant, Allen, Jefferson...) are left
    # out; "Grant Parish" still counts through the word "parish".
    "acadia", "ascension", "assumption", "avoyelles", "beauregard",
    "bienville", "bossier", "caddo", "calcasieu", 
    "catahoula", "claiborne", "concordia", "de soto", "east baton rouge",
    "east carroll", "east feliciana", "evangeline", "iberia",
    "iberville", "jackson parish", "jefferson davis", "la salle", "lafourche",
    "lincoln parish", "livingston", "madison parish", "morehouse",
    "orleans parish", "ouachita", "plaquemines", "pointe coupee", "rapides",
    "red river", "richland", "sabine", "st. bernard", "st. charles",
    "st. helena", "st. james", "st. john the baptist", "st. landry",
    "st. martin", "st. mary", "st. tammany", "tangipahoa", "tensas",
    "terrebonne", "union parish", "vermilion", "washington parish",
    "west baton rouge", "west carroll", "west feliciana", 
}

# Neighbouring states and their larger cities near Louisiana.
OUT_OF_STATE = {
    "texas", "mississippi", "arkansas", "alabama", "florida", "georgia",
    "houston", "dallas", "austin", "san antonio", "beaumont", "port arthur",
    "tyler", "texarkana", "jackson, ms", "biloxi", "gulfport", "hattiesburg",
    "natchez", "vicksburg", "little rock", "el dorado", "mobile",
}

UNEARNED_WORDS = r"unemployment|child support|\bva\b|veterans|\bssi\b|\bssdi\b|social security|pension|alimony|disability check"
ZERO_INCOME = r"no income|no money coming in|don'?t have any money coming in|not making any money"
NOT_WORKING = r"not working|unemployed|lost (?:my|his|her) job|out of work"
WORK_NO_AMOUNT = r"\bworks? (?:full|part)[ -]time|\bworking (?:full|part)[ -]time|working parent|\bhas a job"

MONEY_WORDS = r"\brent|alimony|child support|mortgage|utilit|\bmake\b|\bmakes\b|\bearn|income|bring in|brings in|salary|\bpaid\b|\bbill"

NUM_WORDS = {
    "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7,
    "eight": 8, "nine": 9, "ten": 10, "eleven": 11, "twelve": 12, "thirteen": 13,
    "fourteen": 14, "fifteen": 15, "sixteen": 16, "seventeen": 17,
    "eighteen": 18, "nineteen": 19, "twenty": 20, "thirty": 30, "forty": 40,
    "fifty": 50, "sixty": 60, "seventy": 70, "eighty": 80, "ninety": 90,
}
NUM_WORD_RE = "|".join(sorted(NUM_WORDS, key=len, reverse=True))
COUNT = rf"\b(\d+|{NUM_WORD_RE}|a couple of)"  # \b: "none of us" is not "one of us"


def _count(token):
    token = token.strip().lower()
    if token == "a couple of":
        return 2
    return int(token) if token.isdigit() else NUM_WORDS.get(token)


# ---------------------------------------------------------------- money

# "$1,875" "1850" "13.75" "28k" "2 grand" "two grand" "sixteen hundred"
AMOUNT = (
    rf"(?P<words>(?:{NUM_WORD_RE})(?:[ -](?:{NUM_WORD_RE}))?)\s+(?P<wmult>hundred|thousand|grand)"
    r"|\$?\s?(?P<num>\d{1,3}(?:,\d{3})+|\d+(?:\.\d+)?)\s?(?P<mult>k\b|grand\b|thousand\b)?"
)
PERIOD = (
    r"\s*(?:(?:an?|per|/|each|every)\s*)?"
    r"(?P<period>two weeks|other week|biweekly|month|mo\b|year|yr\b|annually|monthly|week|wk\b|hour|hr\b|hrs?\b)"
)
PERIOD_MAP = {
    "month": "month", "mo": "month", "monthly": "month",
    "year": "year", "yr": "year", "annually": "year",
    "week": "week", "wk": "week",
    "two weeks": "biweekly", "other week": "biweekly", "biweekly": "biweekly",
    "hour": "hour", "hr": "hour", "hrs": "hour",
}
HOURS = r"(\d+)\s*(?:hrs?|hours)\s*(?:a|per|/|each)?\s*(?:week|wk)"


def _parse_amount(m):
    if m.group("words"):
        parts = re.split(r"[ -]", m.group("words").lower())
        value = sum(NUM_WORDS[p] for p in parts)
        mult = {"hundred": 100, "thousand": 1000, "grand": 1000}[m.group("wmult").lower()]
        return value * mult
    value = float(m.group("num").replace(",", ""))
    if m.group("mult"):
        value *= 1000
    return value


def _money_mentions(clause):
    """Yield (amount, period) for each amount of money in a clause."""
    for m in re.finditer(AMOUNT, clause, re.I):
        is_money = (
            "$" in m.group(0) or m.group("mult") or m.group("words")
            or re.match(PERIOD, clause[m.end():], re.I)
            # a bare number next to a money word: "rent's 700"
            or (_parse_amount(m) >= 100 and re.search(MONEY_WORDS, clause, re.I))
        )
        if not is_money:
            continue  # a bare number such as an age or a count
        if re.match(r"\s*(?:-|\s)?(?:years?|yrs?)[ -]?old|\s*y/o", clause[m.end():], re.I):
            continue  # "45 year old" is an age, not $45 a year
        pm = re.match(PERIOD, clause[m.end():], re.I)
        period = PERIOD_MAP[pm.group("period").lower()] if pm else "month"
        yield _parse_amount(m), period


def _clauses(text):
    """Split text into clauses so each amount meets its own keywords."""
    return [c for c in re.split(r"\.(?!\d)|[;!?\n]|,\s|\band\b|\bbut\b", text) if c.strip()]


def _sentences(text):
    # "\.(?!\d)": a decimal point as in "$13.75" does not end a sentence
    return [s for s in re.split(r"\.(?!\d)|[;!?\n]", text) if s.strip()]


def _money_fields(text):
    t = text.lower()
    out = {"earned": None, "gross": None, "rent": None, "utilities": None}

    earned, unearned, utilities = [], [], []
    earned_unknown = False

    for clause in _clauses(t):
        if re.search(r"take home|after tax|take-home", clause):
            continue  # rule 2: take-home pay fills neither income field
        mentions = list(_money_mentions(clause))
        if not mentions:
            continue
        hours_m = re.search(HOURS, t)
        hours = int(hours_m.group(1)) if hours_m else None

        for amount, period in mentions:
            if re.search(r"\brent\b|mortgage", clause):
                if re.search(r"\bhalf\b|\bshare\b|split", clause):
                    continue  # a shared housing cost needs judgment
                out["rent"] = to_monthly(amount, period)
            elif re.search(r"utilit|electric|water|\bgas\b|light bill|power bill", clause):
                utilities.append(to_monthly(amount, period))
            elif re.search(UNEARNED_WORDS, clause):
                unearned.append(to_monthly(amount, period))
            elif re.search(r"\bmake\b|\bmakes\b|\bearn|income|\bpaid\b|salary|wage|\bwork|brings? in", clause):
                if period == "hour":
                    # hours must be stated in the same clause (rule 13)
                    hm = re.search(HOURS, clause)
                    clause_hours = int(hm.group(1)) if hm else None
                    if clause_hours is None and hours is not None and len(re.findall(r"/\s*hr|an hour|per hour|/hour", t)) == 1:
                        clause_hours = hours
                    value = to_monthly(amount, "hour", clause_hours)
                else:
                    value = to_monthly(amount, period)
                if value is None:
                    earned_unknown = True
                else:
                    earned.append(value)

    # Rule 4: explicit zero rent
    if out["rent"] is None and re.search(
        r"(?:don'?t|do not) (?:have a mortgage|pay (?:any )?rent)|no (?:rent|mortgage)\b", t
    ):
        out["rent"] = 0

    # Rule 5: rent that includes utilities leaves utilities None
    if utilities and not re.search(r"including utilities|utilities included", t):
        out["utilities"] = sum(utilities)

    # Earned income
    worker_without_amount = any(
        re.search(WORK_NO_AMOUNT, s) and not list(_money_mentions(s)) for s in _sentences(t)
    )
    if earned_unknown or worker_without_amount:
        out["earned"] = None
    elif earned:
        out["earned"] = sum(earned)
    elif re.search(ZERO_INCOME, t) or re.search(NOT_WORKING, t):
        out["earned"] = 0

    # Gross income (rule 2): only if every income source has an amount
    unearned_without_amount = any(
        re.search(UNEARNED_WORDS, c) and not list(_money_mentions(c))
        and not re.search(r"don'?t (?:get|receive)|no child support", c)
        for c in _clauses(t)
    )
    if re.search(ZERO_INCOME, t) and not earned and not unearned:
        out["gross"] = 0
    elif earned_unknown or worker_without_amount or unearned_without_amount:
        out["gross"] = None
    elif earned or unearned:
        out["gross"] = sum(earned) + sum(unearned)
    return out


# ---------------------------------------------------------------- people

RELATIVE = (
    r"mom|mother|momma|mama|dad|father|grand\w*|son|daughter|kid|kids|child|children|"
    r"baby|husband|wife|brother|sister|aunt|uncle|boyfriend|girlfriend|partner|he|she|"
    r"in-law|ages|ex"
)
AGE_PHRASE = r"(\d{1,3})\s*(?:-|\s)?(?:years?[ -]old|year[ -]old|y/o|yo\b|yrs? old)"
NOT_IN_HOUSE = r"(?:doesn'?t|don'?t|does not|do not) live with|own place|lives? (?:alone|on (?:his|her) own)|on the weekends|every other weekend"


def _applicant_age(t):
    candidates = []
    for m in re.finditer(AGE_PHRASE, t):
        candidates.append((m.start(), int(m.group(1))))
    for m in re.finditer(r"\b(?:i'?m|i am)\s+(?:a\s+)?(\d{1,3})\b", t):
        candidates.append((m.start(), int(m.group(1))))
    for m in re.finditer(r"(?:^|[.!?]\s*)(\d{1,3})\s+years old", t):
        candidates.append((m.start(1), int(m.group(1))))
    for start, age in sorted(candidates):
        before = t[max(0, start - 25):start]
        after = t[start:start + 40]
        if re.search(rf"\b(?:{RELATIVE})\b", before) and not re.search(r"\b(?:i'?m|i am|me)\b", before):
            continue  # someone else's age
        if re.search(r"^\d+\s*(?:years?[ -]old|y/o)\s+(?:child|son|daughter|kid|baby)", after):
            continue
        if 14 <= age <= 110:
            return age
    return None


def _member_ages(t):
    """Ages of household members other than the speaker."""
    ages = []
    # "ages 4 and 8", "ages 1, 3, 5", "kids are 5 and 8", "(ages 2 and 6)"
    for m in re.finditer(r"(?:ages|are)\s+((?:\d{1,2}\s*(?:,|and|&)?\s*)+)", t):
        ages += [int(a) for a in re.findall(r"\d{1,2}", m.group(1))]
    # "3 year old child", "my 90 year old mother", "6 year old son"
    for m in re.finditer(rf"{AGE_PHRASE}\s+(\w+(?:-in-law)?)", t):
        word = m.group(2)
        clause = t[m.start():m.start() + 80]
        if re.search(rf"^(?:{RELATIVE})", word) and not re.search(NOT_IN_HOUSE, clause):
            ages.append(int(m.group(1)))
    # "my other kid is 2", "he's 75", "who is 67", "my mother (65 y/o)"
    for m in re.finditer(
        r"(?:kid|child|son|daughter|baby|he|she|who|grandma|grandpa|grandmother|grandfather|"
        r"mom|mother|dad|father|husband|wife)(?:'s| is)\s+(\d{1,3})\b", t
    ):
        clause = t[m.start():m.start() + 60]
        if not re.search(NOT_IN_HOUSE, clause):
            ages.append(int(m.group(1)))
    for m in re.finditer(rf"(?:{RELATIVE})\w*\s*\((\d{{1,3}})\s*(?:y/o|years? old)\)", t):
        ages.append(int(m.group(1)))
    # "4and6 years", "6 months"
    for m in re.finditer(r"(\d{1,2})\s*and\s*(\d{1,2})\s*years", t):
        ages += [int(m.group(1)), int(m.group(2))]
    if re.search(
        r"\b\d{1,2}\s*months?(?:[ -]old)?\b|\bnewborn\b|\binfant\b|"
        r"\b(?:the|my|our) baby\b(?! (?:is )?on the way)|\bbaby (?:boy|girl)\b", t
    ):
        ages.append(0)
    return ages


def _household_size(t):
    m = re.search(rf"house\s?hold of {COUNT}|family of {COUNT}|{COUNT} (?:of us|people|ppl|in (?:my|our) household)", t)
    stated = None
    if m:
        stated = _count(next(g for g in m.groups() if g))
    # Rule 3: a stated total that contradicts the listed people stays None
    adults = re.search(rf"{COUNT} adults?", t)
    kids = re.search(rf"{COUNT} (?:kids|children)", t)
    if stated and adults and kids:
        listed = _count(adults.group(1)) + _count(kids.group(1))
        return stated if listed == stated else None
    if stated:
        return stated

    if re.search(r"live (?:alone|by myself|on my own)|\bjust me\b", t):
        return 1

    # Count a listed household only when the listing is unambiguous.
    if re.search(r"boyfriend|girlfriend|\bex-|weekends|roommate", t):
        return None
    single = re.search(r"\bsingle (?:mom|dad|mother|father|parent)|\bwidow(?:er)?\b", t)
    partner = re.search(r"\bmy (?:husband|wife)\b|\bmarried\b|(?:husband|wife) and i\b|\bmy spouse\b", t)
    lives_with = re.search(
        r"(?<!don't )(?<!doesn't )(?<!not )\blive[sd]? with\b|it'?s me,|\bliving with\b", t
    )
    no_kids = re.search(r"\bno (?:other )?kids\b|(?:don'?t|do not) have (?:any )?kids|no children", t)
    if not (single or partner or lives_with):
        return None

    size = 1
    if partner and not single:
        size += 1
    n_kids = None
    km = re.search(rf"(?:father|mother|mom|dad|parent) of {COUNT}|{COUNT} (?:kids?|child(?:ren)?)|(?:have|got) {COUNT} kids?", t)
    if km:
        n_kids = _count(next(g for g in km.groups() if g))
    elif re.search(r"\bother kid\b|\bour \d+ year old child\b", t):
        n_kids = 1
    if n_kids:
        size += n_kids
    relative = (
        r"(?:father|mother|mom|dad|grandparent|grandmother|grandfather|"
        r"mother-in-law|father-in-law|daughter|son)\b(?!\s+of\b)"
    )
    others = len(re.findall(
        rf"(?:with|me,|and) (?:my |our |one )?(?:elderly |adult |\d+ year old )?{relative}"
        r"(?!\s+(?:is|who has|has a))",
        t,
    ))
    # "my adult daughter (20 y/o) lives with me"
    others += len(re.findall(
        rf"\bmy (?:adult |elderly )?{relative}[^.]{{0,30}}\blives with (?:me|us)\b", t
    ))
    size += others
    if not n_kids and not others and not (partner and no_kids):
        return None  # e.g. "single mom" or "married" with no count of children
    return size


# ---------------------------------------------------------------- the extractor

def extract_fields(text):
    """Return all FEATURES keys; None for anything not stated."""
    out = dict.fromkeys(FEATURES)
    t = " ".join(text.lower().replace("’", "'").split())

    money = _money_fields(t)
    out["earned_monthly_income"] = money["earned"]
    out["gross_monthly_income"] = money["gross"]
    out["rent_monthly"] = money["rent"]
    out["utilities_monthly"] = money["utilities"]
    # net_monthly_income is derived by the rules module, never extracted.

    age = _applicant_age(t)
    out["applicant_age"] = age
    out["household_size"] = _household_size(t)

    members = _member_ages(t)
    household_ages = members + ([age] if age is not None else [])
    alone = re.search(r"live (?:alone|by myself|on my own)|\bjust me\b|no one else lives", t)

    # Rule 6: age-based fields
    if any(a >= 60 for a in household_ages):
        out["has_elderly_member"] = True
    elif alone and household_ages:
        out["has_elderly_member"] = False

    kid_ages = [a for a in members if a < 18]
    if re.search(r"\bno (?:other )?kids\b|(?:don'?t|do not) have (?:any )?kids|no children", t):
        out["has_child_under_5"] = False
    if any(a < 5 for a in kid_ages):
        out["has_child_under_5"] = True
    elif (kid_ages and all(a >= 5 for a in kid_ages)) or re.search(r"\bteen(?:age)?\b", t):
        out["has_child_under_5"] = False
    elif alone and out["has_child_under_5"] is None and age is not None:
        out["has_child_under_5"] = False

    # Pregnancy
    if re.search(r"\bnot pregnant\b", t):
        out["has_pregnant_member"] = False
    elif re.search(r"pregnan|on the way|expecting", t):
        out["has_pregnant_member"] = True

    # Rule 12: disability (check negations first)
    if re.search(
        r"(?:not|no one is|nobody (?:here )?is|none of us (?:are|is)) disabled|"
        r"(?:no|any|don'?t have any|neither of us have any) disabilit",
        t,
    ):
        out["has_disabled_member"] = False
    elif re.search(r"disabled|disability|legally blind|\bblind\b|can(?:'t| no longer|not) work|\bssi\b|\bssdi\b", t):
        out["has_disabled_member"] = True

    # Rule 9: current benefits only
    def receives(pattern):
        m = re.search(pattern, t)
        if not m:
            return None
        before = t[max(0, m.start() - 30):m.start()]
        if re.search(r"applied|used to|were on|was on|waiting", before):
            return None
        return True

    out["receives_snap"] = receives(r"\bsnap\b|food stamps|\bebt\b")
    out["receives_medicaid"] = receives(r"medicaid")
    out["receives_tanf"] = receives(r"\btanf\b")
    out["receives_lachip"] = receives(r"la ?chip")
    out["receives_lamoms"] = receives(r"la ?moms")

    if re.search(r"medicare", t):
        out["has_medicare"] = True
    if re.search(r"(?:no|none of us have|(?:don'?t|do not) have (?:any )?)(?: health)? insurance", t):
        out["has_other_health_insurance"] = False
    elif re.search(r"insurance (?:through|from) (?:my |his |her )?(?:job|work|employer)|private insurance", t):
        out["has_other_health_insurance"] = True

    # Rule 8: Louisiana residency
    if (
        "louisiana" in t or re.search(r"\bparish\b", t)
        or any(re.search(rf"\b{re.escape(p)}\b", t) for p in LA_PLACES)
        or out["receives_lachip"] or out["receives_lamoms"]
    ):
        out["is_louisiana_resident"] = True
    elif any(re.search(rf"\b{re.escape(p)}\b", t) for p in OUT_OF_STATE):
        out["is_louisiana_resident"] = False

    return out
