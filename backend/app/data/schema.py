"""Canonical dataset schema, validation and manifest writing.

Every external dataset is normalised to the same long-format contract so the
forecasting, anomaly, graph and resilience code never has to know where the
data came from.  The manifest is deliberately explicit about derived fields:
external datasets usually have no inventory, competitor price or web trend.
"""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

CANONICAL_COLUMNS = [
    "date",
    "store_id",
    "sku_id",
    "category",
    "price",
    "promotion",
    "holiday",
    "web_trend",
    "competitor_price",
    "sales",
    "inventory",
    "lead_time_days",
]

KEY_COLUMNS = ["date", "store_id", "sku_id"]
STRING_COLUMNS = ["store_id", "sku_id", "category"]
NUMERIC_COLUMNS = [
    "price",
    "promotion",
    "holiday",
    "web_trend",
    "competitor_price",
    "sales",
    "inventory",
    "lead_time_days",
]

# Fields that the source dataset does not provide and the adapter derives.
DERIVED_FIELD_NOTES = {
    "inventory": ("Simulated order-up-to inventory from observed sales and the "
                  "derived lead time; not the retailer's real stock position."),
    "lead_time_days": ("Deterministic proxy derived from store/category keys; "
                       "replace with real supplier lead times when available."),
    "competitor_price": ("Mirrors the observed price when no competitor feed is "
                         "available."),
    "web_trend": ("Zero when no search/web signal exists in the source."),
    "promotion": ("Source promotion flag where available, otherwise zero."),
    "holiday": ("Calendar event flag where available, otherwise zero."),
    "price": ("Observed price where available, otherwise a documented proxy."),
}


class DatasetValidationError(ValueError):
    """Raised when a table does not satisfy the canonical schema."""


def _coerce(data: pd.DataFrame) -> pd.DataFrame:
    frame = data.copy()

    missing = [column for column in CANONICAL_COLUMNS
               if column not in frame.columns]
    if missing:
        raise DatasetValidationError(
            "Dataset is missing required columns: " + ", ".join(missing))

    if frame.empty:
        raise DatasetValidationError("Dataset is empty.")

    for column in KEY_COLUMNS:
        if frame[column].isna().any():
            raise DatasetValidationError(
                f"Dataset contains null values in {column!r}.")

    frame["date"] = pd.to_datetime(frame["date"], errors="coerce")
    if frame["date"].isna().any():
        raise DatasetValidationError("Dataset contains unparseable dates.")

    for column in STRING_COLUMNS:
        frame[column] = frame[column].astype(str).str.strip()

    for column in NUMERIC_COLUMNS:
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    required_numeric = ["sales", "inventory", "lead_time_days", "price"]
    invalid = [column for column in required_numeric
               if frame[column].isna().any()]
    if invalid:
        raise DatasetValidationError(
            "Dataset has non-numeric values in: " + ", ".join(invalid))

    frame["promotion"] = frame["promotion"].fillna(0.0)
    frame["holiday"] = frame["holiday"].fillna(0.0)
    frame["web_trend"] = frame["web_trend"].fillna(0.0)
    frame["competitor_price"] = frame["competitor_price"].fillna(frame["price"])
    frame["lead_time_days"] = (
        frame["lead_time_days"].fillna(7).clip(lower=1, upper=180).astype(int))

    frame = frame.sort_values(["store_id", "sku_id", "date"]).reset_index(
        drop=True)
    return frame[CANONICAL_COLUMNS]


def validate_dataset(data: pd.DataFrame) -> pd.DataFrame:
    """Return a validated, typed copy of a canonical dataset."""
    return _coerce(data)


def read_dataset(path: str | Path) -> pd.DataFrame:
    """Read and validate a canonical CSV."""
    frame = pd.read_csv(path)
    return validate_dataset(frame)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_dataset(data: pd.DataFrame, out_path: str | Path,
                  manifest: dict | None = None) -> dict:
    """Write a canonical CSV plus ``<name>.manifest.json``.

    Returns the manifest that was written.
    """
    frame = validate_dataset(data)
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(out, index=False)

    details = dict(manifest or {})
    details.update({
        "dataset_path": str(out),
        "rows": int(len(frame)),
        "date_start": str(frame["date"].min().date()),
        "date_end": str(frame["date"].max().date()),
        "stores": int(frame["store_id"].nunique()),
        "skus": int(frame["sku_id"].nunique()),
        "categories": int(frame["category"].nunique()),
        "columns": CANONICAL_COLUMNS,
        "sha256": _sha256(out),
        "prepared_at": datetime.now(timezone.utc).isoformat(),
    })
    details.setdefault("derived_fields", [])

    manifest_path = out.with_suffix(".manifest.json")
    manifest_path.write_text(json.dumps(details, indent=2), encoding="utf-8")
    return details
