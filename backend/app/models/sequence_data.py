"""Shared sequence construction for the TFT-MTL model.

Keeping feature engineering, vocabulary encoding and window building in one
place guarantees that training and inference see exactly the same tensors.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np
import pandas as pd

TEMPORAL_FIELDS = ("dow", "dom", "month", "woy")
TEMPORAL_CARDINALITIES = {"dow": 7, "dom": 32, "month": 13, "woy": 54}
STATIC_FIELDS = ("sku_id", "store_id", "category")

# Continuous, time-varying covariates. Calendar fields are handled separately
# by learned embeddings so they are *not* duplicated here.
CONTINUOUS_FEATURES = (
    "sales", "log_sales", "inventory", "stock_cover_days",
    "price", "price_gap", "promotion", "holiday", "web_trend",
    "lead_time_days", "sales_roll_mean_7", "sales_roll_std_7",
    "sales_roll_mean_28", "sales_trend",
)
TARGETS = ("sales", "inventory")


def prepare_tft_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Add the engineered covariates expected by the neural models."""
    frame = df.copy()
    frame["date"] = pd.to_datetime(frame["date"])
    frame = frame.sort_values(["store_id", "sku_id", "date"]).reset_index(drop=True)
    for column in ("sales", "inventory", "price", "promotion", "holiday",
                   "web_trend", "competitor_price", "lead_time_days"):
        if column not in frame:
            frame[column] = 0.0
        frame[column] = pd.to_numeric(frame[column], errors="coerce").fillna(0.0)
    frame["sales"] = frame["sales"].clip(lower=0)
    frame["inventory"] = frame["inventory"].clip(lower=0)
    frame["log_sales"] = np.log1p(frame["sales"])

    group = frame.groupby(["store_id", "sku_id"], sort=False)["sales"]
    frame["sales_roll_mean_7"] = group.transform(
        lambda s: s.rolling(7, min_periods=1).mean())
    frame["sales_roll_std_7"] = group.transform(
        lambda s: s.rolling(7, min_periods=2).std()).fillna(0.0)
    frame["sales_roll_mean_28"] = group.transform(
        lambda s: s.rolling(28, min_periods=1).mean())
    frame["sales_trend"] = (
        frame["sales_roll_mean_7"] / frame["sales_roll_mean_28"].replace(0, np.nan)
        - 1.0).replace([np.inf, -np.inf], np.nan).fillna(0.0).clip(-2, 2)
    frame["stock_cover_days"] = (
        frame["inventory"] / (frame["sales_roll_mean_7"] + 1.0)
    ).replace([np.inf, -np.inf], np.nan).fillna(0.0).clip(0, 365)
    frame["price_gap"] = (
        (frame["competitor_price"] - frame["price"])
        / (frame["price"].abs() + 1.0)
    ).replace([np.inf, -np.inf], np.nan).fillna(0.0).clip(-5, 5)

    dates = frame["date"].dt
    dow = getattr(dates, "day_of_week", None)
    if dow is None:  # pandas < 2.2
        dow = dates.dayofweek
    frame["dow"] = dow.astype(int)
    frame["dom"] = dates.day.astype(int).clip(1, 31)
    frame["month"] = dates.month.astype(int).clip(1, 12)
    frame["woy"] = dates.isocalendar().week.astype(int).clip(1, 53)
    return frame


def build_static_vocab(df: pd.DataFrame) -> dict[str, dict[str, int]]:
    vocab = {}
    for field in STATIC_FIELDS:
        values = sorted(df[field].astype(str).unique().tolist())
        vocab[field] = {value: index for index, value in enumerate(values)}
    return vocab


def static_cardinalities(vocab: dict[str, dict[str, int]]) -> dict[str, int]:
    return {field: max(1, len(mapping)) for field, mapping in vocab.items()}


def encode_static_rows(frame: pd.DataFrame,
                       vocab: dict[str, dict[str, int]]) -> np.ndarray:
    codes = np.zeros((len(frame), len(STATIC_FIELDS)), dtype=np.int64)
    for column, field in enumerate(STATIC_FIELDS):
        mapping = vocab.get(field, {})
        codes[:, column] = frame[field].astype(str).map(mapping).fillna(0).astype(int)
    return codes


def temporal_indices(frame: pd.DataFrame) -> np.ndarray:
    indices = np.zeros((len(frame), len(TEMPORAL_FIELDS)), dtype=np.int64)
    for column, field in enumerate(TEMPORAL_FIELDS):
        values = frame[field].to_numpy(dtype=np.int64)
        cardinality = TEMPORAL_CARDINALITIES[field]
        indices[:, column] = np.clip(values, 0, cardinality - 1)
    return indices


@dataclass
class SequenceBundle:
    x: np.ndarray                 # [N, lookback, features]
    temporal: np.ndarray          # [N, lookback, n_temporal]
    static: np.ndarray            # [N, n_static]
    y: np.ndarray                 # [N, horizons, 2]
    anchors: np.ndarray           # datetime64[ns]
    sku_ids: np.ndarray
    store_ids: np.ndarray
    feature_names: list[str]
    horizons: list[int]
    lookback: int

    def __len__(self) -> int:
        return len(self.x)


def build_sequences(df: pd.DataFrame,
                    lookback: int = 28,
                    horizons: Iterable[int] = (7, 14, 28, 56),
                    vocabulary: dict[str, dict[str, int]] | None = None,
                    max_sequences: int | None = None) -> SequenceBundle:
    """Build supervised windows from a prepared panel.

    The panel must contain one row per (store, sku, date). Windows never cross
    store/SKU boundaries, and the anchor row is the last *observed* day.
    """
    horizons = [int(h) for h in horizons]
    max_horizon = max(horizons)
    frame = prepare_tft_frame(df) if "log_sales" not in df.columns else df.copy()
    frame = frame.sort_values(["store_id", "sku_id", "date"]).reset_index(drop=True)
    vocab = vocabulary or build_static_vocab(frame)

    chunks_x, chunks_t, chunks_s, chunks_y = [], [], [], []
    anchors, sku_ids, store_ids = [], [], []
    for (store_id, sku_id), group in frame.groupby(["store_id", "sku_id"],
                                                   sort=False):
        group = group.sort_values("date").reset_index(drop=True)
        x_values = group[list(CONTINUOUS_FEATURES)].to_numpy(dtype=np.float32)
        t_values = temporal_indices(group)
        y_values = group[list(TARGETS)].to_numpy(dtype=np.float32)
        static_row = encode_static_rows(group.iloc[[0]], vocab)[0]
        last_anchor = len(group) - max_horizon - 1
        if last_anchor < lookback - 1:
            continue
        for anchor in range(lookback - 1, last_anchor + 1):
            chunks_x.append(x_values[anchor - lookback + 1:anchor + 1])
            chunks_t.append(t_values[anchor - lookback + 1:anchor + 1])
            chunks_s.append(static_row)
            chunks_y.append(np.stack([
                y_values[anchor + horizon] for horizon in horizons]))
            anchors.append(group["date"].iloc[anchor])
            sku_ids.append(sku_id)
            store_ids.append(store_id)
            if max_sequences is not None and len(chunks_x) >= max_sequences:
                break
        if max_sequences is not None and len(chunks_x) >= max_sequences:
            break

    if not chunks_x:
        raise ValueError("Not enough history to build TFT sequences; "
                         "increase the date range or reduce lookback.")
    return SequenceBundle(
        x=np.asarray(chunks_x, dtype=np.float32),
        temporal=np.asarray(chunks_t, dtype=np.int64),
        static=np.asarray(chunks_s, dtype=np.int64),
        y=np.asarray(chunks_y, dtype=np.float32),
        anchors=np.asarray(pd.to_datetime(anchors).values),
        sku_ids=np.asarray(sku_ids),
        store_ids=np.asarray(store_ids),
        feature_names=list(CONTINUOUS_FEATURES),
        horizons=horizons,
        lookback=int(lookback),
    )


class SequenceStandardizer:
    """Per-feature and per-target standardisation fitted on the train split."""

    def __init__(self, x_mean=None, x_std=None, y_mean=None, y_std=None):
        self.x_mean = x_mean
        self.x_std = x_std
        self.y_mean = y_mean
        self.y_std = y_std

    def fit(self, x: np.ndarray, y: np.ndarray) -> "SequenceStandardizer":
        self.x_mean = x.mean(axis=(0, 1)).astype(np.float32)
        self.x_std = (x.std(axis=(0, 1)) + 1e-5).astype(np.float32)
        self.y_mean = y.mean(axis=(0, 1)).astype(np.float32)
        self.y_std = (y.std(axis=(0, 1)) + 1e-5).astype(np.float32)
        return self

    def transform_x(self, x: np.ndarray) -> np.ndarray:
        return (x - self.x_mean) / self.x_std

    def transform_y(self, y: np.ndarray) -> np.ndarray:
        return (y - self.y_mean) / self.y_std

    def inverse_y(self, y: np.ndarray) -> np.ndarray:
        return y * self.y_std + self.y_mean

    def inverse_task(self, y: np.ndarray, task_index: int) -> np.ndarray:
        """Inverse-normalise one task (0=sales, 1=inventory)."""
        return y * self.y_std[task_index] + self.y_mean[task_index]

    def to_dict(self) -> dict:
        return {"x_mean": self.x_mean.tolist(), "x_std": self.x_std.tolist(),
                "y_mean": self.y_mean.tolist(), "y_std": self.y_std.tolist()}

    @classmethod
    def from_dict(cls, data: dict) -> "SequenceStandardizer":
        return cls(
            x_mean=np.asarray(data["x_mean"], dtype=np.float32),
            x_std=np.asarray(data["x_std"], dtype=np.float32),
            y_mean=np.asarray(data["y_mean"], dtype=np.float32),
            y_std=np.asarray(data["y_std"], dtype=np.float32),
        )


def build_inference_sequence(history: pd.DataFrame, meta: dict) -> dict | None:
    """Build one normalized window for online inference.

    ``history`` is the store/SKU time series. ``meta`` is the checkpoint
    metadata written by ``scripts/train_temporal.py``.
    """
    lookback = int(meta["lookback"])
    if history is None or len(history) < lookback:
        return None
    frame = prepare_tft_frame(history).sort_values("date").tail(lookback)
    x = frame[list(meta["features"])].to_numpy(dtype=np.float32)
    temporal = temporal_indices(frame)
    static = encode_static_rows(frame.iloc[[-1]], meta["static_vocab"])
    standardizer = SequenceStandardizer.from_dict(meta["standardizer"])
    return {
        "x": standardizer.transform_x(x)[None],
        "temporal": temporal[None],
        "static": static,
        "dates": frame["date"].reset_index(drop=True),
    }
