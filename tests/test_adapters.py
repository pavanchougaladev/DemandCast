"""Adapter tests using tiny synthetic fixtures shaped like the real files."""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from backend.app.data.adapters import (prepare_favorita, prepare_m5,
                                       prepare_uci_online_retail,
                                       prepare_uci_series)
from backend.app.data.schema import (DatasetValidationError, read_dataset,
                                     validate_dataset)


def _manifest(out_path: Path) -> dict:
    return json.loads(
        out_path.with_suffix(".manifest.json").read_text(encoding="utf-8"))


def _write_m5(raw: Path, days: int = 21) -> None:
    raw.mkdir(parents=True, exist_ok=True)
    dates = pd.date_range("2015-01-01", periods=days, freq="D")
    calendar = pd.DataFrame({
        "date": dates.strftime("%Y-%m-%d"),
        "wm_yr_wk": [11000 + index // 7 for index in range(days)],
        "d": [f"d_{index + 1}" for index in range(days)],
        "event_name_1": ["SuperBowl" if index == 3 else None
                         for index in range(days)],
        "event_type_1": ["Sporting" if index == 3 else
                         ("Holiday" if index == 9 else None)
                         for index in range(days)],
    })
    calendar.to_csv(raw / "calendar.csv", index=False)

    items = ["ITEM1", "ITEM2", "ITEM3", "ITEM4"]
    stores = ["CA_1", "TX_1"]
    rows = []
    for item_index, item in enumerate(items):
        for store in stores:
            row = {
                "id": f"{item}_{store}_evaluation",
                "item_id": item,
                "dept_id": f"DEPT{item_index % 2}",
                "cat_id": "FOODS" if item_index < 3 else "HOBBIES",
                "store_id": store,
                "state_id": store.split("_")[0],
            }
            for day in range(days):
                row[f"d_{day + 1}"] = (item_index + 1) * 3 + day % 4
            rows.append(row)
    pd.DataFrame(rows).to_csv(raw / "sales_train_evaluation.csv", index=False)

    prices = []
    for item in items:
        for store in stores:
            for week in sorted(set(calendar["wm_yr_wk"])):
                prices.append({"store_id": store, "item_id": item,
                               "wm_yr_wk": week, "sell_price": 2.5})
    pd.DataFrame(prices).to_csv(raw / "sell_prices.csv", index=False)


def test_prepare_m5_subset_and_manifest(tmp_path):
    raw = tmp_path / "m5"
    _write_m5(raw)
    out = tmp_path / "m5_subset.csv"
    manifest = prepare_m5(raw, out, max_skus=2, stores=["CA_1"], days=21,
                          max_series=10)

    frame = read_dataset(out)
    assert set(frame["store_id"]) == {"CA_1"}
    assert set(frame["sku_id"]) == {"ITEM3", "ITEM4"}
    assert len(frame) == 2 * 21
    assert frame["sales"].sum() > 0
    assert frame["holiday"].sum() == 2  # one holiday date x two series
    assert (frame["price"] > 0).all()
    assert manifest["source"].startswith("M5")
    assert "inventory" in manifest["derived_fields"]
    saved = _manifest(out)
    assert saved["rows"] == len(frame)
    assert saved["sha256"]


def test_prepare_favorita_family_mapping(tmp_path):
    raw = tmp_path / "favorita"
    raw.mkdir()
    dates = pd.date_range("2017-01-01", periods=21, freq="D")
    rows = []
    identifier = 1
    for store in (1, 2):
        for family in ("GROCERY I", "BEVERAGES"):
            for date in dates:
                rows.append({
                    "id": identifier, "date": date.strftime("%Y-%m-%d"),
                    "store_nbr": store, "family": family,
                    "sales": (10 if family == "GROCERY I" else 4)
                             + store + date.day % 3,
                    "onpromotion": int(date.day % 5 == 0)})
                identifier += 1
    pd.DataFrame(rows).to_csv(raw / "train.csv", index=False)
    pd.DataFrame([
        {"date": dates[4].strftime("%Y-%m-%d"), "type": "Holiday",
         "transferred": False},
        {"date": dates[5].strftime("%Y-%m-%d"), "type": "Holiday",
         "transferred": True},
    ]).to_csv(raw / "holidays_events.csv", index=False)

    out = tmp_path / "favorita_subset.csv"
    manifest = prepare_favorita(raw, out, max_families=2, days=21,
                                max_series=20)
    frame = read_dataset(out)

    assert {sku for sku in frame["sku_id"]} == {
        "FAMILY_grocery_i", "FAMILY_beverages"}
    assert len(frame) == 2 * 2 * 21
    holiday = frame[frame["date"] == dates[4]]
    transferred = frame[frame["date"] == dates[5]]
    assert (holiday["holiday"] == 1).all()
    assert (transferred["holiday"] == 0).all()
    assert (frame["promotion"].between(0, 1)).all()
    assert manifest["notes"][0].startswith("Favorita train.csv is store/family")


def test_prepare_uci_retail_filters_and_aggregates(tmp_path):
    raw = tmp_path / "online_retail.csv"
    pd.DataFrame([
        {"InvoiceDate": "2011-01-01 10:00", "StockCode": "85123A",
         "Description": "WHITE HANGING HEART", "Quantity": 6,
         "UnitPrice": 2.5, "Country": "United Kingdom"},
        {"InvoiceDate": "2011-01-01 10:05", "StockCode": "85123A",
         "Description": "WHITE HANGING HEART", "Quantity": 4,
         "UnitPrice": 2.5, "Country": "United Kingdom"},
        {"InvoiceDate": "2011-01-01 11:00", "StockCode": "22423",
         "Description": "REGENCY CAKESTAND", "Quantity": 3,
         "UnitPrice": 12.0, "Country": "United Kingdom"},
        {"InvoiceDate": "2011-01-01 12:00", "StockCode": "85123A",
         "Description": "WHITE HANGING HEART", "Quantity": 5,
         "UnitPrice": 2.5, "Country": "USA"},
        {"InvoiceDate": "2011-01-02 09:00", "StockCode": "POST",
         "Description": "POSTAGE", "Quantity": 1, "UnitPrice": 18.0,
         "Country": "United Kingdom"},
        {"InvoiceDate": "2011-01-02 10:00", "StockCode": "85123A",
         "Description": "WHITE HANGING HEART", "Quantity": -2,
         "UnitPrice": 2.5, "Country": "United Kingdom"},
        {"InvoiceDate": "2011-01-02 11:00", "StockCode": "85123A",
         "Description": "WHITE HANGING HEART", "Quantity": 20000,
         "UnitPrice": 2.5, "Country": "United Kingdom"},
        {"InvoiceDate": "2011-01-03 10:00", "StockCode": "12345",
         "Description": "TOY BALL", "Quantity": 2, "UnitPrice": 4.0,
         "Country": "France"},
    ]).to_csv(raw, index=False)

    out = tmp_path / "uci_subset.csv"
    manifest = prepare_uci_online_retail(
        raw, out, max_skus=2, max_countries=2, max_line_quantity=10000)

    frame = read_dataset(out)
    assert frame["sales"].max() <= 10  # the 20k bulk line is removed
    assert set(frame["store_id"]) == {"UCI_united_kingdom", "UCI_usa"}
    assert not any("post" in sku.lower() for sku in frame["sku_id"])
    assert (frame["sales"] >= 0).all()
    assert manifest["subset"]["max_line_quantity"] == 10000.0
    assert "Cancellations" in " ".join(manifest["notes"])


def test_prepare_generic_series_fills_missing_days(tmp_path):
    raw = tmp_path / "series.csv"
    pd.DataFrame({
        "date": ["2024-01-01", "2024-01-03", "2024-01-05"],
        "value": [10, 12, 14],
    }).to_csv(raw, index=False)
    out = tmp_path / "series_out.csv"
    manifest = prepare_uci_series(raw, out)

    frame = read_dataset(out)
    assert len(frame) == 5
    assert frame["sales"].tolist() == [10, 0, 12, 0, 14]
    assert set(frame["store_id"]) == {"STORE01"}
    assert manifest["source"].startswith("UCI")


def test_validate_dataset_rejects_missing_columns():
    with pytest.raises(DatasetValidationError, match="missing required"):
        validate_dataset(pd.DataFrame({
            "date": ["2024-01-01"], "store_id": ["S1"], "sku_id": ["K1"]}))
