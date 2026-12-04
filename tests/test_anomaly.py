import numpy as np
import pandas as pd

from backend.app.agents.anomaly_agent import SupplyAnomalyAgent


def _series():
    rng = np.random.default_rng(7)
    days = 90
    sales = 20 + rng.normal(0, 1.5, days)
    inventory = 100 + rng.normal(0, 2, days)
    sales[65] = 95
    inventory[75] = 0
    return pd.DataFrame({
        "date": pd.date_range("2025-01-01", periods=days),
        "store_id": "S1", "sku_id": "A",
        "price": 10.0, "promotion": 0, "holiday": 0, "web_trend": 50.0,
        "competitor_price": 10.5, "sales": sales, "inventory": inventory,
        "lead_time_days": 4,
    })


def test_spike_and_stockout_are_detected():
    frame = _series()
    agent = SupplyAnomalyAgent().fit(frame)
    found = agent.scan(frame)
    assert not found.empty
    spike_date = frame.date.iloc[65]
    assert (found.date == spike_date).any()
    assert found[found.date == spike_date].reason.str.contains("demand_spike").any()
    assert (found.date == frame.date.iloc[75]).any()


def test_disruption_risk_shape_and_bounds():
    frame = _series()
    agent = SupplyAnomalyAgent().fit(frame)
    risk = agent.disruption_risk(frame, sku_id="A", store_id="S1")
    assert 0 <= risk["score"] <= 100
    assert risk["level"] in {"low", "medium", "high", "critical"}
    assert isinstance(risk["drivers"], list)
