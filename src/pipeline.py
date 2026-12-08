"""End-to-end screening: free text -> extracted fields -> eligibility predictions.

    python -m src.pipeline "I'm a single mom with 2 kids, I make $1,800 a month..."
    python -m src.pipeline --extractor regex "..."   # offline, no API key needed

A program is only predicted when the fields it cannot do without were
extracted. Otherwise the result lists what is missing, so the app can ask the
user instead of the model guessing from defaults.
"""

from scripts.predictor import predict_medicaid, predict_snap, predict_wic

# Fields each program cannot be predicted without.
REQUIRED = {
    "snap": ["household_size", "gross_monthly_income"],
    "medicaid": ["household_size", "gross_monthly_income", "applicant_age"],
    "wic": ["household_size", "gross_monthly_income"],
}
PREDICTORS = {"snap": predict_snap, "medicaid": predict_medicaid, "wic": predict_wic}


def extract(text, extractor="llm"):
    """Return (fields, name of the extractor actually used).

    If the LLM extractor fails (no API key, network or API error), the regex
    extractor is used instead, so the app keeps working offline.
    """
    from src.nlp.regex_extractor import extract_fields as regex_extract

    if extractor == "regex":
        return regex_extract(text), "regex"
    try:
        from src.nlp.llm_extractor import extract_fields as llm_extract
        return llm_extract(text), "llm"
    except Exception as error:  # noqa: BLE001 - any LLM failure falls back
        print(f"[pipeline] LLM extractor failed ({type(error).__name__}); using regex.")
        return regex_extract(text), "regex (fallback)"


def screen(text, extractor="llm"):
    """Run the whole pipeline on one description."""
    fields, used = extract(text, extractor)
    programs = {}
    for program, needed in REQUIRED.items():
        missing = [name for name in needed if fields.get(name) is None]
        if missing:
            programs[program] = {"status": "needs_input", "missing": missing}
        else:
            programs[program] = {"status": "predicted", **PREDICTORS[program](fields)}
    return {"extractor": used, "fields": fields, "programs": programs}


def _print_result(text, result):
    print(f"\nText: {text}")
    print(f"Extractor: {result['extractor']}\n")
    print("Extracted fields:")
    for name, value in result["fields"].items():
        if value is not None:
            print(f"  {name:<28} {value}")
    print("\nPrograms:")
    for program, outcome in result["programs"].items():
        if outcome["status"] == "predicted":
            verdict = "likely eligible" if outcome["eligible"] else "likely not eligible"
            print(f"  {program.upper():<9} {verdict:<20} ({outcome['probability']:.0%})")
        else:
            print(f"  {program.upper():<9} need: {', '.join(outcome['missing'])}")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Screen a free-text household description.")
    parser.add_argument("text", nargs="*", help="The description (quote it).")
    parser.add_argument("--extractor", choices=["llm", "regex"], default="llm")
    args = parser.parse_args()

    text = " ".join(args.text) or (
        "I'm 32. It's me, my husband and our two kids, ages 2 and 6. We live in Baton Rouge. "
        "I make $1,900 a month and my husband is unemployed. Rent is $850 a month."
    )
    _print_result(text, screen(text, args.extractor))