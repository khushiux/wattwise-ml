"""API unit and validation tests for optional FastAPI service."""

from __future__ import annotations

from fastapi.testclient import TestClient

from wattwise.api import app


def test_api_health_clients_forecast_and_anomaly_endpoints() -> None:
    """Verify FastAPI endpoints work against cached cohort & artifacts and validate errors."""
    client = TestClient(app)

    resp_health = client.get("/health")
    assert resp_health.status_code == 200
    body = resp_health.json()
    assert body["status"] == "ok"
    assert body["cached_clients_count"] >= 1
    assert body["model_artifacts_count"] >= 1

    resp_clients = client.get("/clients")
    assert resp_clients.status_code == 200
    clients = resp_clients.json()
    assert "MT_309" in clients

    resp_fc = client.post(
        "/forecast",
        json={"client_id": "MT_309", "horizon_steps": 8, "model_choice": "auto"},
    )
    assert resp_fc.status_code == 200
    fc_body = resp_fc.json()
    assert fc_body["forecast_mode"] == "recursive_multistep"
    assert len(fc_body["predictions"]) == 8

    resp_anom = client.post(
        "/anomaly/score",
        json={"client_id": "MT_309", "detector": "residual_mad", "limit": 5},
    )
    assert resp_anom.status_code == 200
    anom_body = resp_anom.json()
    assert anom_body["scored_intervals"] > 0
    assert "statistical unusualness" in anom_body["note"].lower()

    # Invalid client -> 404
    resp_missing = client.post(
        "/forecast",
        json={"client_id": "MT_DOES_NOT_EXIST", "horizon_steps": 4},
    )
    assert resp_missing.status_code == 404

    # Invalid horizon -> 422 Pydantic validation
    resp_bad_horizon = client.post(
        "/forecast",
        json={"client_id": "MT_309", "horizon_steps": 500},
    )
    assert resp_bad_horizon.status_code == 422
