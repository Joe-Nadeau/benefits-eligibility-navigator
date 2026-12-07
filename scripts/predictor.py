import sys
import joblib
import pandas as pd
from pathlib import Path
from sklearn.preprocessing import FunctionTransformer

# Add project root to Python's module search path
ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

from src.rules import derive_net_monthly_income

MODELS_DIR = ROOT_DIR / "src" / "models"

MODELS = {
    "medicaid": joblib.load(MODELS_DIR / "medicaid_model.joblib"),
    "snap": joblib.load(MODELS_DIR / "snap_model.joblib"),
    "wic": joblib.load(MODELS_DIR / "wic_model.joblib"),
}


def predict_medicaid(household):
    features = [
        "household_size",
        "gross_monthly_income",
        "applicant_age",
        "has_medicare",
        "has_other_health_insurance",
        "has_pregnant_member",
        "has_disabled_member",
    ]

    row = pd.DataFrame([household])[features]

    probability = MODELS["medicaid"].predict_proba(row)[0, 1]

    return {
        "eligible": bool(probability >= 0.5),
        "probability": round(float(probability), 3),
    }


def predict_snap(household):
    features = [
        "household_size",
        "gross_monthly_income",
        "net_monthly_income",
        "has_elderly_member",
        "has_disabled_member",
    ]

    row = pd.DataFrame([household])
    row["net_monthly_income"] = derive_net_monthly_income(row)
    row = row[features]

    probability = MODELS["snap"].predict_proba(row)[0, 1]

    return {
        "eligible": bool(probability >= 0.5),
        "probability": round(float(probability), 3),
    }


def predict_wic(household):
    features = [
        "household_size",
        "gross_monthly_income",
        "receives_snap",
        "receives_medicaid",
        "receives_tanf",
        "receives_lachip",
        "receives_lamoms",
        "has_pregnant_member",
        "has_child_under_5",
        "is_louisiana_resident",
    ]

    row = pd.DataFrame([household])[features]

    probability = MODELS["wic"].predict_proba(row)[0, 1]

    return {
        "eligible": bool(probability >= 0.5),
        "probability": round(float(probability), 3),
    }


def predict_all(household):
    return {
        "medicaid": predict_medicaid(household),
        "snap": predict_snap(household),
        "wic": predict_wic(household),
    }


if __name__ == "__main__":
    example = {
        "household_size": 3,
        "gross_monthly_income": 2400,
        "earned_monthly_income": 2400,
        "rent_monthly": 800,
        "utilities_monthly": 180,
        "applicant_age": 35,

        "has_medicare": False,
        "has_other_health_insurance": False,
        "has_pregnant_member": False,
        "has_disabled_member": False,
        "has_elderly_member": False,

        "receives_snap": True,
        "receives_medicaid": False,
        "receives_tanf": False,
        "receives_lachip": False,
        "receives_lamoms": False,
        "has_child_under_5": True,
        "is_louisiana_resident": True,
    }

    predictions = predict_all(example)

    for program, result in predictions.items():
        print(
            f"{program.upper():10s} "
            f"Eligible: {result['eligible']} "
            f"Probability: {result['probability']:.1%}"
        )
