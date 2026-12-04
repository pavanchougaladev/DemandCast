"""Inference wrapper for the optional graph attention demand model."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from ..models.gnn import GraphDemandModel, torch
from ..models.graph_data import (GraphStandardizer, latest_node_features)


class GraphDemandForecaster:
    """Loads ``product_gnn.pt`` and forecasts demand through the SKU graph."""

    def __init__(self, checkpoint):
        self.model = None
        self.meta = None
        self.device = "cpu"
        self.reason = "checkpoint not found"
        self.standardizer = None
        self._cache_key = None
        self._cache = {}
        path = Path(checkpoint)
        if torch is None:
            self.reason = "torch not installed"
            return
        if not path.exists():
            return
        try:
            meta = torch.load(path, map_location="cpu", weights_only=False)
            self.meta = meta
            architecture = meta["architecture"]
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
            self.model = GraphDemandModel(
                len(meta["feature_names"]),
                hidden=architecture["hidden"],
                heads=architecture["heads"],
                horizons=len(meta["horizons"]),
                dropout=architecture["dropout"],
            )
            state = {key: value for key, value in meta["state_dict"].items()
                     if not key.endswith("last_attention")}
            self.model.load_state_dict(state)
            self.model.to(self.device).eval()
            self.standardizer = GraphStandardizer.from_dict(meta["standardizer"])
            self.reason = None
        except Exception as exc:
            self.model = None
            self.meta = None
            self.reason = f"could not load checkpoint: {type(exc).__name__}"

    @property
    def available(self):
        return self.model is not None

    def _forecast_all(self, df):
        if not self.available:
            return {}
        key = (len(df), str(df["date"].min()), str(df["date"].max()))
        if key == self._cache_key:
            return self._cache
        features, as_of = latest_node_features(
            df, self.meta["skus"], self.meta["window"])
        if features is None:
            return {}
        normalized = self.standardizer.transform_x(features[None])
        x = torch.tensor(normalized, dtype=torch.float32, device=self.device)
        adjacency = torch.tensor(
            np.asarray(self.meta["adjacency"], dtype=np.float32),
            dtype=torch.float32, device=self.device)
        with torch.no_grad():
            prediction = self.model(x, adjacency)[0].cpu().numpy()
        prediction = np.maximum(0.0, self.standardizer.inverse_y(prediction))
        output = {}
        for node, sku in enumerate(self.meta["skus"]):
            output[sku] = {
                int(horizon): float(prediction[node, index])
                for index, horizon in enumerate(self.meta["horizons"])}
        self._cache_key = key
        self._cache = {"as_of": str(as_of.date()), "forecasts": output,
                       "model_metrics": self.meta.get("metrics", {})}
        return self._cache

    def forecast(self, sku_id, df):
        payload = self._forecast_all(df)
        if not payload:
            return None
        values = payload["forecasts"].get(sku_id)
        if not values:
            return None
        return {"as_of": payload["as_of"],
                "horizons": [{"horizon_days": horizon, "demand_units": round(value, 2)}
                             for horizon, value in sorted(values.items())]}

    def neighbor_attention(self, sku_id, top_k=5):
        """Latest-layer attention from one SKU to its neighbours."""
        if not self.available or sku_id not in self.meta["skus"]:
            return []
        skus = self.meta["skus"]
        index = skus.index(sku_id)
        try:
            weights = self.model.layers[-1].last_attention.cpu().numpy()[index]
        except Exception:
            return []
        output = []
        for other_index in np.argsort(weights)[::-1]:
            if int(other_index) == index:
                continue
            output.append({"sku_id": skus[int(other_index)],
                           "attention": round(float(weights[other_index]), 4)})
            if len(output) >= top_k:
                break
        return output
