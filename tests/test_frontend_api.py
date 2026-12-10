"""Local integration checks: browser contract -> pipeline and manual SNAP endpoint."""
from fastapi.testclient import TestClient
from src.api.main import app

client = TestClient(app)
SAMPLE = (
    "I am 30 years old and live alone in Baton Rouge. "
    "I earn $1200 per month from work. My rent is $600 per month. "
    "No one is disabled."
)
FORM_FIELDS = [
    "household_size", "gross_monthly_income", "earned_monthly_income",
    "rent_monthly", "has_elderly_member", "has_disabled_member",
]


def test_free_text_to_manual_form():
    response = client.post("/api/screen", json={"text": SAMPLE, "extractor": "regex"})
    assert response.status_code == 200
    data = response.json()
    assert data["extractor"] == "regex"
    assert set(data["programs"]) == {"snap", "medicaid", "wic"}
    assert data["fields"]["household_size"] == 1
    assert data["fields"]["gross_monthly_income"] == 1200
    assert data["fields"]["has_disabled_member"] is False
    payload = {key: data["fields"][key] for key in FORM_FIELDS}
    result = client.post("/api/estimate/snap", json=payload)
    assert result.status_code == 200
    assert result.json()["net_monthly_income"] == "514.50"


def test_missing_information_and_validation():
    result = client.post("/api/screen", json={"text": "Can you help me?"})
    assert result.status_code == 200
    assert result.json()["programs"]["snap"]["status"] == "needs_input"
    assert result.json()["fields"]["household_size"] is None
    assert client.post("/api/screen", json={"text": "  "}).status_code == 422
    assert client.post("/api/screen", json={"text": SAMPLE, "extractor": "bad"}).status_code == 422


def test_manual_regression():
    result = client.post("/api/estimate/snap", json={
        "household_size": 5, "gross_monthly_income": "874.54",
        "earned_monthly_income": "0", "rent_monthly": "1444",
        "has_elderly_member": True, "has_disabled_member": True,
    })
    assert result.status_code == 200
    assert result.json()["net_monthly_income"] == "0.00"
    assert client.get("/").status_code == 200
