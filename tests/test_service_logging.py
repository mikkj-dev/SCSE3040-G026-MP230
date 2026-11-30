import io
import json
import logging

from fastapi.testclient import TestClient

from app.main import JsonFormatter, app, logger

client = TestClient(app)
VALID = {"cows": 150, "buffaloes": 70, "fodder_price_rs": 25, "temp_c": 30,
         "vet_visits": 3, "feed_kg": 1200, "breed_mix": "mixed", "village_cluster": "Cluster B"}


def test_formatter_outputs_valid_json_with_timestamp():
    record = logging.LogRecord("t", logging.INFO, __file__, 1, "hello", None, None)
    record.latency_ms = 1.5
    line = JsonFormatter().format(record)
    data = json.loads(line)
    assert data["event"] == "hello"
    assert data["level"] == "INFO"
    assert data["latency_ms"] == 1.5
    assert "timestamp" in data


def test_prediction_logs_one_json_line_without_request_values():
    stream = io.StringIO()
    handler = logging.StreamHandler(stream)
    handler.setFormatter(JsonFormatter())
    logger.addHandler(handler)
    try:
        response = client.post("/predict", json=VALID)
    finally:
        logger.removeHandler(handler)
    assert response.status_code == 200
    lines = [line for line in stream.getvalue().splitlines() if line.strip()]
    assert len(lines) == 1
    data = json.loads(lines[0])
    assert data["event"] == "prediction_completed"
    assert data["prediction"] == round(response.json()["prediction"], 2)
    assert data["latency_ms"] >= 0
    for field in VALID:
        assert field not in data


def test_rejected_request_is_not_logged_as_prediction():
    stream = io.StringIO()
    handler = logging.StreamHandler(stream)
    handler.setFormatter(JsonFormatter())
    logger.addHandler(handler)
    try:
        response = client.post("/predict", json={**VALID, "cows": 351})
    finally:
        logger.removeHandler(handler)
    assert response.status_code == 422
    assert stream.getvalue() == ""
