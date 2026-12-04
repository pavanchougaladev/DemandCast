"""Inter-product demand graph with multi-signal edges and message passing.

Edges combine three complementary signals:

* co-movement correlation of daily log-demand changes,
* partial correlation (precision matrix) to reduce spurious transitive edges,
* product-category affinity as a weak prior.

The graph exposes normalized-adjacency propagation (a NumPy message-passing
fallback) and is consumed by the optional torch GAT in
``backend.app.models.gnn``. Correlation is not causation: edge weights are
advisory and downstream adjustments are explicitly bounded.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd


class ProductRelationshipAgent:
    def __init__(self, threshold: float = 0.25, top_k: int = 5,
                 correlation_weight: float = 0.6,
                 partial_weight: float = 0.25,
                 category_weight: float = 0.15):
        self.threshold = threshold
        self.top_k = top_k
        self.correlation_weight = correlation_weight
        self.partial_weight = partial_weight
        self.category_weight = category_weight
        self.edges: list[dict] = []
        self.skus: list[str] = []
        self.sku_index: dict[str, int] = {}
        self.adjacency = np.zeros((0, 0), dtype=np.float32)
        self.raw_adjacency = np.zeros((0, 0), dtype=np.float32)
        self.communities: dict[str, int] = {}
        self.category_by_sku: dict[str, str] = {}

    # ------------------------------------------------------------------ fit
    def fit(self, df: pd.DataFrame) -> "ProductRelationshipAgent":
        if df is None or len(df) == 0:
            return self
        frame = df.copy()
        frame["date"] = pd.to_datetime(frame["date"])
        frame["sku_id"] = frame["sku_id"].astype(str)
        frame["store_id"] = frame["store_id"].astype(str)
        pivot = frame.pivot_table(index="date", columns="sku_id",
                                  values="sales", aggfunc="sum").fillna(0)
        pivot = pivot.sort_index()
        self.skus = [str(s) for s in pivot.columns]
        self.sku_index = {sku: index for index, sku in enumerate(self.skus)}
        n = len(self.skus)
        if n == 0:
            return self

        self.category_by_sku = (
            frame.groupby("sku_id")["category"].agg(lambda s: str(s.mode().iloc[0]))
            if "category" in frame.columns else pd.Series(dtype=str)).to_dict()

        # Log-demand changes emphasise co-movement over common trend.
        transformed = np.log1p(pivot.to_numpy(dtype=np.float64))
        changes = np.diff(transformed, axis=0)
        if changes.shape[0] < 5:
            changes = transformed
        corr = np.nan_to_num(np.corrcoef(changes, rowvar=False), nan=0.0)
        partial = np.zeros_like(corr)
        if n >= 4 and changes.shape[0] > n + 2:
            try:
                covariance = np.cov(changes, rowvar=False)
                precision = np.linalg.pinv(
                    covariance + np.eye(n) * 1e-6 * max(np.trace(covariance) / n, 1e-6))
                scale = np.sqrt(np.outer(np.diag(precision), np.diag(precision)))
                partial = np.nan_to_num(-precision / np.maximum(scale, 1e-9), nan=0.0)
                np.fill_diagonal(partial, 0.0)
            except Exception:
                partial = np.zeros_like(corr)

        category_affinity = np.zeros((n, n), dtype=np.float64)
        for i, sku_i in enumerate(self.skus):
            for j in range(i + 1, n):
                if self.category_by_sku.get(sku_i) == self.category_by_sku.get(self.skus[j]):
                    category_affinity[i, j] = category_affinity[j, i] = 1.0

        combined = (self.correlation_weight * corr
                    + self.partial_weight * partial
                    + self.category_weight * category_affinity)
        np.fill_diagonal(combined, 0.0)

        edges: list[dict] = []
        kept = set()
        for i, sku in enumerate(self.skus):
            order = np.argsort(combined[i])[::-1][:self.top_k]
            for j in order:
                score = float(combined[i, j])
                if j == i or score < self.threshold:
                    continue
                key = (min(i, j), max(i, j))
                if key in kept:
                    continue
                kept.add(key)
                relation = []
                if corr[i, j] >= self.threshold * 0.8:
                    relation.append("co_movement")
                if partial[i, j] >= self.threshold * 0.6:
                    relation.append("partial_correlation")
                if category_affinity[i, j] > 0:
                    relation.append("same_category")
                edges.append({
                    "source": sku,
                    "target": self.skus[j],
                    "weight": round(score, 4),
                    "correlation": round(float(corr[i, j]), 4),
                    "partial_correlation": round(float(partial[i, j]), 4),
                    "same_category": bool(category_affinity[i, j]),
                    "relation": relation or ["co_movement"],
                })
        self.edges = sorted(edges, key=lambda e: e["weight"], reverse=True)
        raw = np.zeros((n, n), dtype=np.float32)
        for edge in self.edges:
            i = self.sku_index[edge["source"]]
            j = self.sku_index[edge["target"]]
            raw[i, j] = raw[j, i] = float(edge["weight"])
        self.raw_adjacency = raw
        self.adjacency = self._normalize_adjacency(raw)
        self.communities = self._detect_communities()
        return self

    @staticmethod
    def _normalize_adjacency(matrix: np.ndarray) -> np.ndarray:
        n = matrix.shape[0]
        if n == 0:
            return matrix.astype(np.float32)
        weights = np.maximum(matrix, 0.0)
        weights = np.maximum(weights, weights.T)
        weights = weights + np.eye(n, dtype=np.float64)  # self loops
        degree = weights.sum(axis=1)
        inv_sqrt = 1.0 / np.sqrt(np.maximum(degree, 1e-9))
        return (inv_sqrt[:, None] * weights * inv_sqrt[None, :]).astype(np.float32)

    def _detect_communities(self) -> dict[str, int]:
        if not self.skus:
            return {}
        try:
            import networkx as nx
            graph = nx.Graph()
            graph.add_nodes_from(self.skus)
            for edge in self.edges:
                graph.add_edge(edge["source"], edge["target"],
                               weight=edge["weight"])
            groups = nx.community.greedy_modularity_communities(
                graph, weight="weight")
            mapping = {}
            for group_id, group in enumerate(groups):
                for sku in group:
                    mapping[str(sku)] = group_id
            return mapping
        except Exception:
            # Connected components fallback without networkx.
            parent = {sku: sku for sku in self.skus}

            def find(x):
                while parent[x] != x:
                    parent[x] = parent[parent[x]]
                    x = parent[x]
                return x

            for edge in self.edges:
                a, b = find(edge["source"]), find(edge["target"])
                if a != b:
                    parent[b] = a
            roots = {}
            return {sku: roots.setdefault(find(sku), len(roots))
                    for sku in self.skus}

    # -------------------------------------------------------------- queries
    def related(self, sku_id):
        rows = [edge for edge in self.edges
                if edge["source"] == sku_id or edge["target"] == sku_id]
        return sorted(rows, key=lambda x: x["weight"], reverse=True)[:self.top_k]

    def neighbors(self, sku_id):
        output = []
        for edge in self.related(sku_id):
            other = edge["target"] if edge["source"] == sku_id else edge["source"]
            output.append({"sku_id": other, "weight": edge["weight"],
                           "relation": edge["relation"]})
        return output

    def community(self, sku_id):
        return self.communities.get(sku_id)

    def propagate(self, values: np.ndarray, steps: int = 2,
                  alpha: float = 0.6) -> np.ndarray:
        """Two-step message passing over the normalized adjacency.

        ``values`` must align with ``self.skus``. The result mixes the node's
        own signal with its neighbours' signals: ``(1-alpha)*base +
        alpha*neighbour_mean`` at each step.
        """
        base = np.asarray(values, dtype=np.float32)
        if self.adjacency.size == 0 or base.size != len(self.skus):
            return base
        current = base.copy()
        for _ in range(max(1, int(steps))):
            current = (1 - alpha) * base + alpha * (self.adjacency @ current)
        return current

    def adjust_signal(self, sku_id, base_forecast, recent_sales):
        """Bounded cross-SKU adjustment for one point forecast.

        Recent demand is standardised cross-sectionally before propagation so
        SKUs with different volume scales are comparable. The final multiplier
        is capped at +/-10% and labelled advisory.
        """
        base_forecast = float(base_forecast)
        if sku_id not in self.sku_index or not recent_sales:
            return base_forecast, 0.0
        levels = np.full(len(self.skus), np.nan, dtype=np.float32)
        for sku, value in recent_sales.items():
            if sku in self.sku_index:
                levels[self.sku_index[sku]] = max(0.0, float(value))
        mask = np.isfinite(levels)
        if mask.sum() < 2:
            return base_forecast, 0.0
        logs = np.log1p(levels)
        mean = float(np.nanmean(logs[mask]))
        scale = float(np.nanstd(logs[mask])) + 1e-6
        z = np.nan_to_num((logs - mean) / scale, nan=0.0)
        propagated = self.propagate(z, steps=2, alpha=0.55)
        own = float(z[self.sku_index[sku_id]])
        neighbor_signal = float(propagated[self.sku_index[sku_id]]) - own
        adjustment = float(np.clip(0.05 * neighbor_signal, -0.10, 0.10))
        return float(max(0.0, base_forecast * (1.0 + adjustment))), adjustment

    # ------------------------------------------------------------- metadata
    def to_dict(self) -> dict:
        return {
            "skus": self.skus,
            "edges": self.edges,
            "communities": self.communities,
            "category_by_sku": self.category_by_sku,
            "threshold": self.threshold,
            "top_k": self.top_k,
        }

    def save(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), indent=2))

    @classmethod
    def load(cls, path) -> "ProductRelationshipAgent":
        data = json.loads(Path(path).read_text())
        agent = cls(threshold=data.get("threshold", 0.25),
                    top_k=data.get("top_k", 5))
        agent.skus = [str(s) for s in data.get("skus", [])]
        agent.sku_index = {sku: i for i, sku in enumerate(agent.skus)}
        agent.edges = data.get("edges", [])
        agent.communities = {str(k): int(v)
                             for k, v in data.get("communities", {}).items()}
        agent.category_by_sku = data.get("category_by_sku", {})
        n = len(agent.skus)
        raw = np.zeros((n, n), dtype=np.float32)
        for edge in agent.edges:
            i = agent.sku_index.get(edge["source"])
            j = agent.sku_index.get(edge["target"])
            if i is not None and j is not None:
                raw[i, j] = raw[j, i] = float(edge["weight"])
        agent.raw_adjacency = raw
        agent.adjacency = agent._normalize_adjacency(raw)
        return agent
