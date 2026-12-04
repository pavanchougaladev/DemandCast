from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error
from .features import prepare_history, model_matrix

HORIZONS = (7, 14, 28, 56)

class DirectMultiHorizonForecaster:
    """Direct horizon models: each model predicts the demand at t+h."""
    def __init__(self):
        self.models = {}
        self.inventory_models = {}
        self.feature_columns = None

    def fit(self, raw: pd.DataFrame):
        df = prepare_history(raw)
        for h in HORIZONS:
            df[f"target_{h}"] = df.groupby(["store_id", "sku_id"])["sales"].shift(-h)
            df[f"stock_target_{h}"] = df.groupby(["store_id", "sku_id"])["inventory"].shift(-h)
        valid = df.dropna(subset=["lag_28"])
        if valid.empty:
            raise ValueError(
                "Not enough history to fit the baseline forecaster; generate "
                "more than 28 days per store/SKU.")
        x = model_matrix(valid)
        self.feature_columns = list(x.columns)
        for h in HORIZONS:
            subset = valid.dropna(subset=[f"target_{h}"])
            if len(subset) < 30:
                continue
            xx = model_matrix(subset)
            model = HistGradientBoostingRegressor(max_iter=120, learning_rate=0.07,
                                                    max_leaf_nodes=20, l2_regularization=1.0,
                                                    random_state=42)
            model.fit(xx, subset[f"target_{h}"].clip(lower=0))
            self.models[h] = model
            inv = HistGradientBoostingRegressor(max_iter=100, learning_rate=0.06,
                                                max_leaf_nodes=18, random_state=42)
            inv.fit(xx, subset[f"stock_target_{h}"].clip(lower=0))
            self.inventory_models[h] = inv
        return self

    def predict(self, feature_row: pd.DataFrame, horizons=(7, 14, 28)):
        if not self.models:
            raise ValueError(
                "Forecaster has no trained horizon models; generate more history "
                "and rerun python scripts/train.py.")
        x = model_matrix(feature_row)
        out = {}
        for h in horizons:
            h = int(h)
            if h not in self.models:
                # Conservative fallback when a requested horizon was not trained.
                nearest = min(self.models, key=lambda k: abs(k-h))
                model_h = nearest
            else:
                model_h = h
            demand = float(max(0, self.models[model_h].predict(x)[0]))
            stock = float(max(0, self.inventory_models[model_h].predict(x)[0])) if model_h in self.inventory_models else None
            out[h] = {"demand": demand, "inventory": stock, "model_horizon": model_h}
        return out

    def save(self, path):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, path)

    @classmethod
    def load(cls, path):
        return joblib.load(path)

def latest_feature_row(raw, sku_id, store_id):
    df = prepare_history(raw)
    sub = df[(df.sku_id == sku_id) & (df.store_id == store_id)].sort_values("date")
    if sub.empty:
        raise ValueError(f"No history found for SKU={sku_id}, store={store_id}")
    return sub.tail(1)
