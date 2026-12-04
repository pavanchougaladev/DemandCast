import numpy as np
import pandas as pd
import pytest


def test_tft_forward_and_backward():
    torch = pytest.importorskip("torch")
    from backend.app.models.multitask_tft import (
        DemandCastMultiTaskTemporalModel, MultiTaskQuantileLoss)
    from backend.app.models.sequence_data import TEMPORAL_CARDINALITIES

    model = DemandCastMultiTaskTemporalModel(
        14, hidden=32, heads=4, horizons=4, quantiles=3,
        temporal_cardinalities=TEMPORAL_CARDINALITIES,
        static_cardinalities={"sku_id": 10, "store_id": 2, "category": 4})
    x = torch.randn(2, 28, 14)
    temporal = torch.zeros(2, 28, 4, dtype=torch.long)
    static = torch.zeros(2, 3, dtype=torch.long)
    output = model(x, static=static, temporal=temporal)
    assert output["demand_quantiles"].shape == (2, 4, 3)
    assert output["inventory_quantiles"].shape == (2, 4, 3)
    assert output["temporal_attention"].shape == (2, 28)
    assert output["variable_attention"].shape[0] == 2

    loss, parts = MultiTaskQuantileLoss()(output, torch.randn(2, 4, 2))
    loss.backward()
    assert torch.isfinite(loss)
    assert set(parts) == {"demand_pinball", "inventory_pinball"}


def test_sequence_builder_shapes():
    from backend.app.models.sequence_data import build_sequences

    days = 80
    rows = []
    for sku in ("A", "B"):
        for index, date in enumerate(pd.date_range("2025-01-01", periods=days)):
            rows.append({
                "date": date, "store_id": "S1", "sku_id": sku,
                "category": "food", "price": 10, "promotion": index % 7 == 0,
                "holiday": 0, "web_trend": 50, "competitor_price": 11,
                "sales": 10 + index % 5, "inventory": 100, "lead_time_days": 3})
    frame = pd.DataFrame(rows)
    bundle = build_sequences(frame, lookback=14, horizons=(7, 14))
    assert bundle.x.shape[1:] == (14, 14)
    assert bundle.temporal.shape[1:] == (14, 4)
    assert bundle.static.shape[1] == 3
    assert bundle.y.shape[1:] == (2, 2)
    assert np.isfinite(bundle.x).all()
