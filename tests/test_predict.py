from scripts.predictor import predict_all

# USAGE: python -m tests.test_predict
household = {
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
result = predict_all(household)
print(result)