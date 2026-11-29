import math
from fastapi.testclient import TestClient
from app.main import app

client = TestClient(app)
VALID = {"cows": 150, "buffaloes": 70, "fodder_price_rs": 25, "temp_c": 30,
         "vet_visits": 3, "feed_kg": 1200, "breed_mix": "mixed", "village_cluster": "Cluster B"}


def test_health():
    assert client.get("/health").json() == {"status": "ok"}


def test_predict_real_champion():
    response = client.post("/predict", json=VALID)
    assert response.status_code == 200
    assert math.isfinite(response.json()["prediction"])


def test_schema_enforces_client_limits_and_boundaries():
    assert client.post("/predict", json={**VALID, "cows": 351}).status_code == 422
    assert client.post("/predict", json={**VALID, "fodder_price_rs": 4.99}).status_code == 422
    assert client.post("/predict", json={**VALID, "cows": 350, "fodder_price_rs": 5}).status_code == 200


def test_rejects_extra_or_missing_fields():
    assert client.post("/predict", json={**VALID, "extra": 1}).status_code == 422
    assert client.post("/predict", json={k: v for k, v in VALID.items() if k != "cows"}).status_code == 422
