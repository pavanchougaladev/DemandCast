import pytest
from fastapi.testclient import TestClient

from backend.app.main import app


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as test_client:
        yield test_client


def _first_sku_store(client):
    catalog = client.get("/catalog").json()
    return catalog["skus"][0], catalog["stores"][0]


def test_health_catalog_and_metrics(client):
    health = client.get("/health")
    assert health.status_code == 200
    assert health.json()["status"] == "ok"
    assert health.json()["rows"] > 0

    catalog = client.get("/catalog").json()
    assert catalog["skus"] and catalog["stores"] and catalog["categories"]

    metrics = client.get("/metrics").json()
    assert metrics["rows"] > 0
    assert metrics["sku_count"] > 0
    assert "baseline_evaluation" in metrics


def test_history_summary_and_trend(client):
    sku, store = _first_sku_store(client)
    history = client.get(f"/history/{sku}",
                         params={"store_id": store, "days": 30})
    assert history.status_code == 200
    assert history.json()["count"] > 0

    summary = client.get("/summary")
    assert summary.status_code == 200
    assert summary.json()["count"] > 0

    trend = client.get("/trend", params={"days": 60})
    assert trend.status_code == 200
    assert trend.json()["count"] > 0


def test_forecast_returns_attribution_and_bounds(client):
    sku, store = _first_sku_store(client)
    response = client.post("/forecast", json={
        "sku_id": sku, "store_id": store, "horizons": [28, 7],
        "text": "Viral social post drives a demand surge"})
    assert response.status_code == 200
    body = response.json()
    assert [item["horizon_days"] for item in body["forecasts"]] == [7, 28]
    assert -12 <= body["market_signals"]["applied_multiplier_pct"] <= 12
    assert body["market_signals"]["source"] != "none"
    assert "inventory_recommendation" in body


def test_forecast_validation_errors(client):
    sku, store = _first_sku_store(client)
    unknown = client.post("/forecast", json={
        "sku_id": "UNKNOWN", "store_id": store})
    assert unknown.status_code == 404

    bad_horizon = client.post("/forecast", json={
        "sku_id": sku, "store_id": store, "horizons": [1]})
    assert bad_horizon.status_code == 422


def test_dataset_validation_reports_missing_columns():
    import pandas as pd

    from backend.app.main import _validate_dataset

    with pytest.raises(RuntimeError, match="missing required columns"):
        _validate_dataset(pd.DataFrame({"date": ["2026-01-01"]}))


def test_intelligence_analyze_and_graph(client):
    signal = client.post("/intelligence/analyze", json={
        "text": "Major port strike causes shipment delays"})
    assert signal.status_code == 200
    assert signal.json()["event_type"] == "supply_disruption"

    sku, _ = _first_sku_store(client)
    graph = client.get(f"/graph/{sku}")
    assert graph.status_code == 200
    assert graph.json()["sku_id"] == sku


def test_dataset_and_pipeline_manifests(client):
    dataset = client.get("/dataset")
    assert dataset.status_code == 200
    body = dataset.json()
    assert body["rows"] > 0
    assert body["source"]
    assert "derived_fields" in body

    pipeline = client.get("/pipeline")
    assert pipeline.status_code == 200
    assert isinstance(pipeline.json(), dict)


def test_explain_returns_feature_attribution(client):
    sku, store = _first_sku_store(client)
    response = client.post("/explain", json={
        "sku_id": sku, "store_id": store, "horizon": 28, "top_k": 6,
        "sample_size": 60})
    assert response.status_code == 200
    body = response.json()
    assert body["sku_id"] == sku
    assert body["horizon_used"] in (7, 14, 28, 56)
    assert body["features"]
    assert 0 <= body["features"][0]["importance_pct"] <= 100
    assert body["method"] in ("permutation_importance", "shap_tree")

    unknown = client.post("/explain", json={"sku_id": "UNKNOWN"})
    assert unknown.status_code == 404


def test_resilience_network_simulate_and_what_if(client):
    network = client.get("/resilience/network")
    assert network.status_code == 200
    payload = network.json()
    assert payload["nodes"] and payload["edges"]

    simulation = client.post("/resilience/simulate", json={
        "scenario": {"delay_days": 4, "demand_shock_pct": 15,
                     "delay_probability": 0.6},
        "runs": 40, "seed": 7})
    assert simulation.status_code == 200
    body = simulation.json()
    assert 0 <= body["scenario"]["service_level"] <= 1
    assert body["scenario"]["p95_lead_time"] >= body["baseline"]["lead_time"]
    assert body["node_risk"]
    assert body["assumptions"]

    grid = client.post("/resilience/what-if", json={
        "delays": [0, 5], "demand_shocks": [0, 20], "runs": 10})
    assert grid.status_code == 200
    assert len(grid.json()["rows"]) == 4
    assert grid.json()["best"]

    invalid = client.post("/resilience/simulate", json={
        "network": {"nodes": [], "edges": []}})
    assert invalid.status_code == 422
