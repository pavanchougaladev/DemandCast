"""Panel construction for the inter-product graph attention model."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

NODE_FEATURES = (
    "sales_mean", "sales_std", "sales_trend", "inventory_mean",
    "stock_cover_days", "price_mean", "price_gap", "promotion_rate",
    "holiday_rate", "web_trend_mean", "lead_time_days",
)

METRICS = {
    "sales": ("sales", "sum"),
    "inventory": ("inventory", "sum"),
    "price": ("price", "mean"),
    "competitor_price": ("competitor_price", "mean"),
    "promotion": ("promotion", "mean"),
    "holiday": ("holiday", "mean"),
    "web_trend": ("web_trend", "mean"),
    "lead_time_days": ("lead_time_days", "mean"),
}


def aggregate_panel(df: pd.DataFrame) -> tuple[dict[str, np.ndarray], pd.DatetimeIndex, list[str]]:
    """Aggregate store/SKU rows into a date x SKU metric panel."""
    frame = df.copy()
    frame["date"] = pd.to_datetime(frame["date"])
    if "competitor_price" not in frame:
        frame["competitor_price"] = frame["price"]
    grouped = frame.groupby(["date", "sku_id"], as_index=False).agg(
        **{name: (column, function) for name, (column, function) in METRICS.items()})
    dates = pd.DatetimeIndex(sorted(grouped["date"].unique()))
    skus = sorted(grouped["sku_id"].astype(str).unique())
    matrices = {}
    for name in METRICS:
        pivot = grouped.pivot(index="date", columns="sku_id", values=name)
        pivot.columns = [str(c) for c in pivot.columns]
        pivot = pivot.reindex(index=dates, columns=skus)
        if name in ("sales", "inventory", "promotion", "holiday", "web_trend"):
            pivot = pivot.fillna(0.0)
        else:
            pivot = pivot.ffill().bfill().fillna(0.0)
        matrices[name] = pivot.to_numpy(dtype=np.float32)
    return matrices, dates, skus


def node_features_at(matrices: dict[str, np.ndarray], index: int,
                     window: int = 28) -> np.ndarray:
    start = max(0, index - window + 1)
    sales = matrices["sales"][start:index + 1]
    inventory = matrices["inventory"][start:index + 1]
    price = matrices["price"][start:index + 1]
    competitor = matrices["competitor_price"][start:index + 1]
    promotion = matrices["promotion"][start:index + 1]
    holiday = matrices["holiday"][start:index + 1]
    web = matrices["web_trend"][start:index + 1]
    lead = matrices["lead_time_days"][start:index + 1]

    recent = sales[-7:].mean(axis=0)
    previous = (sales[-14:-7].mean(axis=0) if sales.shape[0] >= 14
                else sales[:max(1, sales.shape[0] // 2)].mean(axis=0))
    trend = recent / (previous + 1.0) - 1.0
    stock_cover = inventory.mean(axis=0) / (recent + 1.0)
    features = np.stack([
        recent,
        sales.std(axis=0),
        trend,
        inventory.mean(axis=0),
        stock_cover,
        price.mean(axis=0),
        (competitor.mean(axis=0) - price.mean(axis=0))
        / (np.abs(price.mean(axis=0)) + 1.0),
        promotion.mean(axis=0),
        holiday.mean(axis=0),
        web.mean(axis=0),
        lead[-1],
    ], axis=-1)
    return np.nan_to_num(features, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)


@dataclass
class GraphPanel:
    x: np.ndarray            # [samples, nodes, features]
    y: np.ndarray            # [samples, nodes, horizons]
    dates: np.ndarray
    skus: list[str]
    feature_names: list[str]
    horizons: list[int]
    window: int

    def __len__(self):
        return len(self.x)


def build_graph_panel(df: pd.DataFrame, window: int = 28,
                      horizons=(7, 14, 28, 56),
                      stride: int = 7) -> GraphPanel:
    """Create fixed-node graph samples at weekly anchor dates."""
    matrices, dates, skus = aggregate_panel(df)
    horizons = [int(h) for h in horizons]
    max_horizon = max(horizons)
    samples_x, samples_y, anchors = [], [], []
    for index in range(window - 1, len(dates) - max_horizon, stride):
        features = node_features_at(matrices, index, window)
        targets = np.stack([
            matrices["sales"][index + horizon] for horizon in horizons], axis=-1)
        samples_x.append(features)
        samples_y.append(targets)
        anchors.append(dates[index])
    if not samples_x:
        raise ValueError("Not enough history to build graph samples.")
    return GraphPanel(
        x=np.asarray(samples_x, dtype=np.float32),
        y=np.asarray(samples_y, dtype=np.float32),
        dates=np.asarray(pd.to_datetime(anchors).values),
        skus=skus,
        feature_names=list(NODE_FEATURES),
        horizons=horizons,
        window=int(window),
    )


class GraphStandardizer:
    """Feature-wise x normalisation and per-SKU target normalisation."""

    def __init__(self, x_mean=None, x_std=None, y_mean=None, y_std=None):
        self.x_mean = x_mean
        self.x_std = x_std
        self.y_mean = y_mean
        self.y_std = y_std

    def fit(self, x: np.ndarray, y: np.ndarray) -> "GraphStandardizer":
        self.x_mean = x.mean(axis=(0, 1)).astype(np.float32)
        self.x_std = (x.std(axis=(0, 1)) + 1e-5).astype(np.float32)
        self.y_mean = y.mean(axis=0).astype(np.float32)          # [nodes, horizons]
        self.y_std = (y.std(axis=0) + 1e-5).astype(np.float32)
        return self

    def transform_x(self, x):
        return (x - self.x_mean) / self.x_std

    def transform_y(self, y):
        return (y - self.y_mean) / self.y_std

    def inverse_y(self, y):
        return y * self.y_std + self.y_mean

    def to_dict(self):
        return {"x_mean": self.x_mean.tolist(), "x_std": self.x_std.tolist(),
                "y_mean": self.y_mean.tolist(), "y_std": self.y_std.tolist()}

    @classmethod
    def from_dict(cls, data):
        return cls(
            x_mean=np.asarray(data["x_mean"], dtype=np.float32),
            x_std=np.asarray(data["x_std"], dtype=np.float32),
            y_mean=np.asarray(data["y_mean"], dtype=np.float32),
            y_std=np.asarray(data["y_std"], dtype=np.float32),
        )


def latest_node_features(df: pd.DataFrame, skus: list[str],
                         window: int = 28):
    """Build the most recent node-feature matrix aligned to ``skus``."""
    matrices, dates, panel_skus = aggregate_panel(df)
    if not panel_skus:
        return None, None
    features = node_features_at(matrices, len(dates) - 1, window)
    aligned = np.zeros((len(skus), features.shape[1]), dtype=np.float32)
    lookup = {sku: i for i, sku in enumerate(panel_skus)}
    for row, sku in enumerate(skus):
        if sku in lookup:
            aligned[row] = features[lookup[sku]]
    return aligned, dates[-1]
