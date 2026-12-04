import numpy as np
import pandas as pd

from backend.app.agents.product_graph import ProductRelationshipAgent


def _panel(days=90):
    rng = np.random.default_rng(3)
    rows = []
    base = np.cumsum(rng.normal(0, 0.5, days))
    for index, date in enumerate(pd.date_range("2025-01-01", periods=days)):
        rows.append((date, "S1", "A", "food", 30 + base[index] + rng.normal(0, 1),
                     100, 10))
        rows.append((date, "S1", "B", "food", 25 + 0.8 * base[index] + rng.normal(0, 1),
                     90, 10))
        rows.append((date, "S1", "C", "home", 40 + rng.normal(0, 4),
                     120, 10))
    return pd.DataFrame(rows, columns=[
        "date", "store_id", "sku_id", "category", "sales", "inventory",
        "lead_time_days"])


def test_graph_edges_and_bounded_adjustment():
    frame = _panel()
    graph = ProductRelationshipAgent(threshold=0.1).fit(frame)
    assert set(graph.skus) == {"A", "B", "C"}
    assert any({edge["source"], edge["target"]} == {"A", "B"}
               for edge in graph.edges)
    assert graph.adjacency.shape == (3, 3)
    # Edges are sparse: only self loops plus accepted relationships.
    assert np.count_nonzero(graph.adjacency) <= 3 * (graph.top_k + 1)

    recent = {"A": 40, "B": 38, "C": 10}
    value, adjustment = graph.adjust_signal("A", 100, recent)
    assert value >= 0
    assert abs(adjustment) <= 0.10

    propagated = graph.propagate(np.array([1.0, 0.5, -1.0]))
    assert propagated.shape == (3,)


def test_graph_roundtrip(tmp_path):
    graph = ProductRelationshipAgent(threshold=0.1).fit(_panel())
    path = tmp_path / "graph.json"
    graph.save(path)
    loaded = ProductRelationshipAgent.load(path)
    assert loaded.skus == graph.skus
    assert len(loaded.edges) == len(graph.edges)
    assert loaded.adjacency.shape == graph.adjacency.shape
