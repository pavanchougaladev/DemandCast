"""Inference wrapper for the optional TFT-MTL checkpoint."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from ..models.multitask_tft import DemandCastMultiTaskTemporalModel, torch
from ..models.sequence_data import (CONTINUOUS_FEATURES,
                                    build_inference_sequence)

FEATURES = list(CONTINUOUS_FEATURES)


class TemporalPredictor:
    """Loads ``multitask_temporal.pt`` and produces probabilistic forecasts.

    The wrapper never raises when torch or the checkpoint is unavailable; the
    rest of the application simply reports ``temporal_model_available=False``.
    """

    def __init__(self, checkpoint):
        self.model = None
        self.meta = None
        self.device = "cpu"
        self.reason = "checkpoint not found"
        path = Path(checkpoint)
        if torch is None:
            self.reason = "torch not installed"
            return
        if not path.exists():
            return
        try:
            self.meta = torch.load(path, map_location="cpu", weights_only=False)
            if "architecture" not in self.meta:
                self.reason = ("legacy checkpoint (retrain with "
                               "scripts/train_temporal.py)")
                return
            architecture = self.meta["architecture"]
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
            self.model = DemandCastMultiTaskTemporalModel(
                len(self.meta["features"]),
                hidden=architecture["hidden"],
                heads=architecture["heads"],
                horizons=len(self.meta["horizons"]),
                quantiles=len(self.meta.get("quantiles", [0.1, 0.5, 0.9])),
                dropout=architecture["dropout"],
                lstm_layers=architecture["lstm_layers"],
                segment_len=architecture["segment_len"],
                temporal_cardinalities=self.meta.get("temporal_cardinalities"),
                static_cardinalities=self.meta.get("static_cardinalities"),
            )
            self.model.load_state_dict(self.meta["state_dict"])
            self.model.to(self.device).eval()
            self.reason = None
        except Exception as exc:  # checkpoint may be from an older architecture
            self.model = None
            self.meta = None
            self.reason = f"could not load checkpoint: {type(exc).__name__}"

    @property
    def available(self):
        return self.model is not None

    def predict(self, history):
        if not self.available:
            return None
        try:
            window = build_inference_sequence(history, self.meta)
        except Exception:
            return None
        if window is None:
            return None
        x = torch.tensor(window["x"], dtype=torch.float32, device=self.device)
        temporal = torch.tensor(window["temporal"], dtype=torch.int64,
                                device=self.device)
        static = torch.tensor(window["static"], dtype=torch.int64,
                              device=self.device)
        with torch.no_grad():
            prediction = self.model(x, static=static, temporal=temporal)

        y_mean = np.asarray(self.meta["standardizer"]["y_mean"], dtype=np.float32)
        y_std = np.asarray(self.meta["standardizer"]["y_std"], dtype=np.float32)
        demand = prediction["demand_quantiles"][0].cpu().numpy() * y_std[0] + y_mean[0]
        stock = prediction["inventory_quantiles"][0].cpu().numpy() * y_std[1] + y_mean[1]

        results = []
        for index, horizon in enumerate(self.meta["horizons"]):
            demand_row = np.maximum(0, demand[index])
            stock_row = np.maximum(0, stock[index])
            results.append({
                "horizon_days": int(horizon),
                "demand_p10": round(float(demand_row[0]), 2),
                "demand_p50": round(float(demand_row[1]), 2),
                "demand_p90": round(float(demand_row[2]), 2),
                "inventory_p10": round(float(stock_row[0]), 2),
                "inventory_p50": round(float(stock_row[1]), 2),
                "inventory_p90": round(float(stock_row[2]), 2),
            })
        return results

    def explain(self, history):
        """Return human-readable attention explanations for one window."""
        if not self.available:
            return None
        try:
            window = build_inference_sequence(history, self.meta)
        except Exception:
            return None
        if window is None:
            return None
        x = torch.tensor(window["x"], dtype=torch.float32, device=self.device)
        temporal = torch.tensor(window["temporal"], dtype=torch.int64,
                                device=self.device)
        static = torch.tensor(window["static"], dtype=torch.int64,
                              device=self.device)
        with torch.no_grad():
            prediction = self.model(x, static=static, temporal=temporal)
        weights = prediction["temporal_attention"][0].cpu().numpy()
        variable = prediction["variable_attention"][0].mean(dim=0).cpu().numpy()
        n_continuous = len(self.meta["features"])
        feature_weights = variable[:n_continuous]
        order = np.argsort(feature_weights)[::-1][:6]
        top_features = [
            {"feature": self.meta["features"][i],
             "weight": round(float(feature_weights[i]), 4)} for i in order]
        dates = [str(pd_date.date()) for pd_date in window["dates"]]
        time_order = np.argsort(weights)[::-1][:7]
        top_dates = [{"date": dates[i], "weight": round(float(weights[i]), 4)}
                     for i in time_order]
        embedding_weights = variable[n_continuous:]
        temporal_importance = []
        temporal_fields = self.meta.get("temporal_fields", [])
        if temporal_fields and embedding_weights.size % len(temporal_fields) == 0:
            per_field = embedding_weights.reshape(len(temporal_fields), -1).sum(axis=1)
            total = float(per_field.sum()) or 1.0
            temporal_importance = [
                {"feature": name, "weight": round(float(value / total), 4)}
                for name, value in zip(temporal_fields, per_field)]
        return {"top_features": top_features, "top_dates": top_dates,
                "temporal_embedding_features": temporal_fields,
                "temporal_embedding_importance": temporal_importance}
