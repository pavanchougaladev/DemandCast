import os
import pytest
from fastapi.testclient import TestClient

ART = os.path.join(os.path.dirname(os.path.dirname(__file__)), "artifacts")
pytestmark = pytest.mark.skipif(not os.path.exists(os.path.join(ART, "bundle.pt")),
                                reason="run scripts/run_pipeline.py first")


@pytest.fixture(scope="module")
def client():
    os.environ["DEMANDCAST_ARTIFACTS"] = ART
    from demandcast.api import app
    with TestClient(app) as c:
        yield c


def test_health(client):
    r = client.get("/health").json()
    assert r["status"] == "ok" and r["skus"] == 12 and r["horizon"] == 14


def test_forecast_and_validation(client):
    r = client.post("/forecast", json={"sku": 3}).json()
    assert len(r["dates"]) == 14 and len(r["sales"]["p50"]) == 14
    assert all(a <= b <= c for a, b, c in zip(r["sales"]["p10"], r["sales"]["p50"], r["sales"]["p90"]))
    assert r["inventory_plan"]["action"] in ("OK", "REORDER NOW")
    assert client.post("/forecast", json={"sku": 3, "as_of_index": 5}).status_code == 400
    assert client.post("/forecast", json={"sku": 999}).status_code == 400


def test_explain_anomalies_drift(client):
    e = client.get("/explain").json()
    assert "promotions" in e["permutation_importance"]["delta_wmape"]
    assert isinstance(client.get("/anomalies").json(), list)
    d = client.get("/drift?window=28").json()
    assert {x["feature"] for x in d} >= {"sales", "web_trend"}
