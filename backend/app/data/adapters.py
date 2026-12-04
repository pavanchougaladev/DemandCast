"""Adapters that normalise public retail datasets into the canonical schema.

Supported sources
-----------------
* Kaggle M5 Forecasting (Walmart) -- item/store/day unit sales.
* Kaggle Favorita Grocery Sales -- store/family/day sales.
* UCI Online Retail -- invoice lines aggregated to country/SKU/day.
* A generic UCI single-series CSV (date + value columns).

M5 and Favorita do not ship inventory, competitor prices, web trends or
supplier lead times.  Those columns are derived deterministically and listed
in the manifest so no consumer mistakes them for observed values.
"""

from __future__ import annotations

import re
import zlib
from pathlib import Path

import numpy as np
import pandas as pd

from .schema import DERIVED_FIELD_NOTES, write_dataset


# ---------------------------------------------------------------------------
# Shared helpers
def _slug(value) -> str:
    text = re.sub(r"[^a-z0-9]+", "_", str(value).strip().lower())
    return text.strip("_") or "unknown"


def _derive_lead_times(frame: pd.DataFrame, base: int = 3,
                       spread: int = 5) -> pd.Series:
    """Deterministic store/category lead-time proxy (base .. base+spread-1)."""
    if "category" not in frame:
        frame["category"] = "general"
    keys = (frame["store_id"].astype(str) + "|" + frame["category"].astype(str))
    return keys.map(
        lambda value: base + zlib.crc32(value.encode("utf-8")) % spread
    ).astype(int)


def _simulate_inventory(frame: pd.DataFrame, seed: int = 42,
                        cover_days: int = 14) -> pd.Series:
    """Deterministic order-up-to inventory proxy.

    The source datasets do not publish stock levels.  We replay a simple
    reorder policy over observed sales so the inventory/anomaly/replenishment
    surfaces have a coherent series.  It is explicitly labelled as derived.
    """
    rng = np.random.default_rng(seed)
    result = np.zeros(len(frame), dtype=float)
    for _, part in frame.groupby(["store_id", "sku_id"], sort=False):
        part = part.sort_values("date")
        sales = part["sales"].to_numpy(dtype=float)
        lead = int(part["lead_time_days"].iloc[0])
        window = max(1, min(28, len(sales)))
        average = max(1.0, float(np.nanmean(sales[:window])))
        target = average * (lead + cover_days)
        stock = target
        pipeline: dict[pd.Timestamp, float] = {}
        values = np.empty(len(part), dtype=float)
        for index, (day, sale) in enumerate(zip(part["date"], sales)):
            stock += pipeline.pop(day, 0.0)
            stock = max(0.0, stock - max(0.0, float(sale)))
            reorder_point = average * lead * 1.1 + 0.25 * average
            if stock <= reorder_point:
                quantity = max(0.0, target - stock)
                arrival = day + pd.Timedelta(days=lead)
                if arrival <= day:
                    arrival = day + pd.Timedelta(days=1)
                pipeline[arrival] = pipeline.get(arrival, 0.0) + quantity
            # Small deterministic jitter keeps the simulated series from
            # looking perfectly piecewise linear.
            values[index] = stock * (1.0 + 0.01 * rng.standard_normal())
        frame.loc[part.index, "inventory"] = np.clip(values, 0.0, None)
    return frame["inventory"].round(2)


def _complete_grid(frame: pd.DataFrame) -> pd.DataFrame:
    """Fill missing store/SKU/day combinations with zero sales."""
    dates = pd.date_range(frame["date"].min(), frame["date"].max(), freq="D")
    keys = frame[["store_id", "sku_id", "category"]].drop_duplicates()
    grid = keys.merge(pd.DataFrame({"date": dates}), how="cross")
    base = frame.drop(columns=["category"], errors="ignore")
    merged = grid.merge(base, on=["date", "store_id", "sku_id"], how="left")
    merged["sales"] = merged["sales"].fillna(0.0)
    merged = merged.sort_values(["store_id", "sku_id", "date"])
    merged["price"] = (merged.groupby(["store_id", "sku_id"])["price"]
                       .transform(lambda series: series.ffill().bfill()))
    return merged


def _limit_series(frame: pd.DataFrame, max_series: int | None) -> pd.DataFrame:
    if not max_series:
        return frame
    keys = frame[["store_id", "sku_id"]].drop_duplicates()
    if len(keys) <= max_series:
        return frame
    totals = (frame.groupby(["store_id", "sku_id"], as_index=False)["sales"]
              .sum().sort_values("sales", ascending=False).head(max_series))
    return frame.merge(totals[["store_id", "sku_id"]],
                       on=["store_id", "sku_id"], how="inner")


def _finish(frame: pd.DataFrame, out_path, *, source: str,
            metadata: dict, derived: list[str], seed: int = 42) -> dict:
    frame = frame.copy()
    frame["store_id"] = frame["store_id"].astype(str)
    frame["sku_id"] = frame["sku_id"].astype(str)
    frame["category"] = frame["category"].astype(str)
    if "lead_time_days" not in frame:
        frame["lead_time_days"] = _derive_lead_times(frame)
    frame["lead_time_days"] = (
        pd.to_numeric(frame["lead_time_days"], errors="coerce")
        .fillna(7).clip(lower=1, upper=180).astype(int))
    frame["inventory"] = _simulate_inventory(frame, seed=seed)

    def numeric(column: str) -> pd.Series:
        if column not in frame:
            return pd.Series(0.0, index=frame.index)
        return pd.to_numeric(frame[column], errors="coerce").fillna(0.0)

    frame["promotion"] = numeric("promotion")
    frame["holiday"] = numeric("holiday")
    frame["web_trend"] = numeric("web_trend")
    frame["price"] = pd.to_numeric(frame["price"], errors="coerce")
    frame["price"] = frame["price"].fillna(
        frame.groupby("category")["price"].transform("median")).fillna(1.0)
    frame["competitor_price"] = pd.to_numeric(
        frame.get("competitor_price", frame["price"]), errors="coerce")
    frame["competitor_price"] = frame["competitor_price"].fillna(frame["price"])

    manifest = dict(metadata)
    manifest["source"] = source
    manifest["seed"] = int(seed)
    manifest["derived_fields"] = {
        field: DERIVED_FIELD_NOTES.get(field, "Derived by the adapter.")
        for field in derived
    }
    return write_dataset(frame, out_path, manifest)


# ---------------------------------------------------------------------------
# M5 Forecasting (Walmart)
def prepare_m5(raw_dir, out_path, *, max_skus: int = 20,
               stores: list[str] | None = None, start=None, end=None,
               days: int = 365, max_series: int = 200,
               seed: int = 42) -> dict:
    """Convert M5 CSV files into the canonical store/item/day table.

    M5 is distributed as ``sales_train_evaluation.csv`` (or
    ``sales_train_validation.csv``), ``calendar.csv`` and ``sell_prices.csv``.
    Only the requested stores/date window and the top-selling items are
    materialised; the full 30k-series matrix is never melted.
    """
    raw = Path(raw_dir)
    sales_path = next((raw / name for name in
                       ("sales_train_evaluation.csv",
                        "sales_train_validation.csv")
                       if (raw / name).exists()), None)
    if sales_path is None:
        raise FileNotFoundError(
            f"M5 sales CSV not found in {raw}. Download the competition "
            "files and place sales_train_evaluation.csv, calendar.csv and "
            "sell_prices.csv there.")
    calendar_path = raw / "calendar.csv"
    if not calendar_path.exists():
        raise FileNotFoundError(f"M5 calendar.csv not found in {raw}.")

    header = pd.read_csv(sales_path, nrows=0).columns.tolist()
    id_columns = [column for column in
                  ("id", "item_id", "dept_id", "cat_id", "store_id",
                   "state_id") if column in header]
    calendar = pd.read_csv(calendar_path)
    calendar["date"] = pd.to_datetime(calendar["date"])
    end_stamp = pd.Timestamp(end) if end else calendar["date"].max()
    start_stamp = (pd.Timestamp(start) if start else
                   end_stamp - pd.Timedelta(days=max(1, int(days)) - 1))
    calendar = calendar[(calendar["date"] >= start_stamp)
                        & (calendar["date"] <= end_stamp)]
    selected_d = [column for column in calendar["d"].tolist()
                  if column in header]
    if not selected_d:
        raise ValueError("No M5 day columns overlap the requested dates.")

    sales = pd.read_csv(sales_path, usecols=id_columns + selected_d)
    if stores:
        sales = sales[sales["store_id"].astype(str).isin([str(s) for s in stores])]
    if sales.empty:
        raise ValueError("No M5 rows matched the requested stores.")

    totals = sales.assign(_total=sales[selected_d].sum(axis=1))
    top_items = (totals.groupby("item_id")["_total"].sum()
                 .sort_values(ascending=False).head(max(1, int(max_skus))).index)
    sales = totals[totals["item_id"].isin(top_items)].drop(columns="_total")

    long = sales.melt(id_vars=id_columns, value_vars=selected_d,
                      var_name="d", value_name="sales")
    long = long.merge(
        calendar[["d", "date", "wm_yr_wk", "event_name_1", "event_type_1"]],
        on="d", how="left")

    price_path = raw / "sell_prices.csv"
    if price_path.exists():
        prices = pd.read_csv(price_path, usecols=[
            "store_id", "item_id", "wm_yr_wk", "sell_price"])
        prices = prices[prices["item_id"].isin(top_items)]
        prices = (prices.groupby(["store_id", "item_id", "wm_yr_wk"],
                                 as_index=False)["sell_price"].mean())
        long = long.merge(prices, on=["store_id", "item_id", "wm_yr_wk"],
                          how="left")
        long["price"] = long["sell_price"]
    else:
        long["price"] = np.nan

    frame = pd.DataFrame({
        "date": long["date"],
        "store_id": long["store_id"].astype(str),
        "sku_id": long["item_id"].astype(str),
        "category": long["cat_id"].astype(str),
        "price": long["price"],
        "promotion": 0,
        "holiday": long["event_type_1"].fillna("")
                        .str.contains("Holiday", case=False).astype(int),
        "web_trend": 0,
        "competitor_price": long["price"],
        "sales": pd.to_numeric(long["sales"], errors="coerce").fillna(0),
    })
    frame = _limit_series(frame, max_series)
    frame["lead_time_days"] = _derive_lead_times(frame, base=2, spread=5)

    return _finish(
        frame, out_path,
        source="M5 Forecasting - Accuracy (Kaggle / Walmart)",
        metadata={
            "subset": {
                "max_skus": int(max_skus), "stores": stores or "all",
                "days": int(days), "start": str(start_stamp.date()),
                "end": str(end_stamp.date()), "max_series": int(max_series),
            },
            "notes": [
                "M5 has no inventory, promotion, competitor price or lead "
                "time columns; those fields are derived or set to zero.",
                "Holiday is inferred from the M5 calendar event type.",
                "M5 is competition data subject to the Kaggle competition "
                "rules; do not redistribute the raw files.",
            ],
            "license": "Kaggle competition terms (M5 Accuracy)",
            "citation": ("Makridakis, Spiliotis & Assimakopoulos (2022), "
                         "M5 competition, International Journal of Forecasting"),
        },
        derived=["price", "inventory", "lead_time_days", "promotion",
                 "web_trend", "competitor_price", "holiday"],
        seed=seed,
    )


# ---------------------------------------------------------------------------
# Favorita grocery sales (Kaggle)
def prepare_favorita(raw_dir, out_path, *, max_families: int = 25,
                     stores: list[int] | None = None, start=None, end=None,
                     days: int = 365, max_series: int = 200,
                     seed: int = 42) -> dict:
    """Convert Favorita ``train.csv`` into the canonical schema.

    Favorita is store/family/day, not item-level.  Each family becomes one
    SKU (``FAMILY_<name>``), so this is a category-level demand view.
    """
    raw = Path(raw_dir)
    train_path = raw / "train.csv"
    if not train_path.exists():
        raise FileNotFoundError(f"Favorita train.csv not found in {raw}.")

    columns = ["id", "date", "store_nbr", "family", "sales", "onpromotion"]
    train = pd.read_csv(train_path, usecols=columns, parse_dates=["date"])
    end_stamp = pd.Timestamp(end) if end else train["date"].max()
    start_stamp = (pd.Timestamp(start) if start else
                   end_stamp - pd.Timedelta(days=max(1, int(days)) - 1))
    train = train[(train["date"] >= start_stamp)
                  & (train["date"] <= end_stamp)]
    if stores:
        train = train[train["store_nbr"].isin([int(s) for s in stores])]
    if train.empty:
        raise ValueError("No Favorita rows matched the requested window.")

    family_totals = train.groupby("family")["sales"].sum().sort_values(
        ascending=False)
    keep_families = family_totals.head(max(1, int(max_families))).index
    train = train[train["family"].isin(keep_families)].copy()
    train["store_id"] = "STORE" + train["store_nbr"].astype(int).astype(str)
    train["sku_id"] = train["family"].map(lambda value: "FAMILY_" + _slug(value))
    train["category"] = train["family"].astype(str)

    # National holidays (any locale, non-transferred) mark a day as a holiday.
    holiday_path = raw / "holidays_events.csv"
    holiday_dates = set()
    if holiday_path.exists():
        holidays = pd.read_csv(holiday_path, parse_dates=["date"])
        holidays = holidays[holidays["type"].astype(str).str.lower()
                            == "holiday"]
        if "transferred" in holidays:
            transferred = holidays["transferred"]
            if transferred.dtype == object:
                transferred = transferred.astype(str).str.lower().isin(
                    ["true", "1", "yes"])
            holidays = holidays[~transferred.astype(bool)]
        holiday_dates = set(holidays["date"].dt.normalize())

    # Favorita does not publish prices; use a stable family-level proxy.
    price_lookup = {
        family: round(3.0 + (zlib.crc32(str(family).encode()) % 1200) / 100, 2)
        for family in keep_families
    }
    frame = pd.DataFrame({
        "date": train["date"].dt.normalize(),
        "store_id": train["store_id"],
        "sku_id": train["sku_id"],
        "category": train["category"],
        "price": train["family"].map(price_lookup).astype(float),
        "promotion": pd.to_numeric(train["onpromotion"], errors="coerce")
                        .fillna(0).clip(0, 1),
        "holiday": train["date"].dt.normalize().isin(holiday_dates).astype(int),
        "web_trend": 0,
        "competitor_price": train["family"].map(price_lookup).astype(float)
                            * 1.05,
        "sales": pd.to_numeric(train["sales"], errors="coerce").fillna(0),
    })
    frame = _complete_grid(frame)
    frame = _limit_series(frame, max_series)
    frame["lead_time_days"] = _derive_lead_times(frame, base=3, spread=5)

    return _finish(
        frame, out_path,
        source="Favorita Grocery Sales Forecasting (Kaggle / Corporacion Favorita)",
        metadata={
            "subset": {
                "max_families": int(max_families), "stores": stores or "all",
                "days": int(days), "start": str(start_stamp.date()),
                "end": str(end_stamp.date()), "max_series": int(max_series),
            },
            "notes": [
                "Favorita train.csv is store/family/day; families are mapped "
                "to SKU ids and are not individual products.",
                "Prices are not published in the train file; a stable "
                "family-level proxy is used.",
                "Holiday uses national holiday events and ignores transferred "
                "holidays.",
            ],
            "license": "Kaggle competition terms (Favorita)",
            "citation": ("Corporacion Favorita Grocery Sales Forecasting, "
                         "Kaggle (2018)"),
        },
        derived=["price", "inventory", "lead_time_days", "web_trend",
                 "competitor_price"],
        seed=seed,
    )


# ---------------------------------------------------------------------------
# UCI Online Retail
_UCI_CATEGORY_RULES = [
    ("seasonal", r"CHRISTMAS|XMAS|EASTER|HALLOWEEN|ADVENT|SANTA"),
    ("kitchen", r"MUG|CUP|PLATE|BOWL|TEAPOT|CUTLERY|JAR|BOTTLE|TRAY|KITCHEN"),
    ("bags", r"BAG|PURSE|SHOPPER|LUNCH BOX"),
    ("stationery", r"CARD|PAPER|NOTEBOOK|PEN|PENCIL|ENVELOPE|STICKER|WRAP"),
    ("textiles", r"TOWEL|APRON|CUSHION|COVER|BLANKET|FABRIC|BUNTING|RUG"),
    ("toys", r"TOY|GAME|PUZZLE|DOLL|SKITTLES|BALL|CHILDREN"),
    ("garden", r"GARDEN|PLANT|FLOWER|WATERING|BIRD"),
    ("jewellery", r"NECKLACE|BRACELET|EARRING|RING|JEWEL"),
    ("home", r"LIGHT|LANTERN|CANDLE|HOLDER|FRAME|CLOCK|MIRROR|VASE|BOX|"
             r"STORAGE|HOOK|HANGER"),
]


def _retail_category(description: str) -> str:
    text = str(description).upper()
    for category, pattern in _UCI_CATEGORY_RULES:
        if re.search(pattern, text):
            return category
    return "general"


def _read_uci_table(path: Path) -> pd.DataFrame:
    columns = ["InvoiceDate", "StockCode", "Description", "Quantity",
               "UnitPrice", "Country"]
    if path.suffix.lower() in {".xlsx", ".xls"}:
        try:
            return pd.read_excel(path, usecols=columns)
        except ImportError as exc:
            raise RuntimeError(
                "Reading the UCI workbook requires openpyxl. Install it with "
                "'pip install openpyxl', install requirements-optional.txt, "
                "or convert the sheet to CSV first.") from exc
    return pd.read_csv(path, usecols=columns)


def prepare_uci_online_retail(raw_path, out_path, *, max_skus: int = 25,
                              max_countries: int = 4, start=None, end=None,
                              days: int = 365, max_series: int = 120,
                              max_line_quantity: float = 10000,
                              seed: int = 42) -> dict:
    """Aggregate UCI Online Retail invoices to country/SKU/day.

    There is no physical store id in this dataset, so the top countries by
    units are used as a market/store proxy.  Cancellations and non-product
    stock codes are removed.  ``sales`` is units shipped, not store demand.
    """
    path = Path(raw_path)
    if not path.exists():
        raise FileNotFoundError(
            f"UCI Online Retail file not found at {path}. Download "
            "'Online Retail' (UCI id 352) and point --raw at the xlsx/csv.")
    frame = _read_uci_table(path)
    frame["InvoiceDate"] = pd.to_datetime(frame["InvoiceDate"],
                                          errors="coerce")
    frame = frame.dropna(subset=["InvoiceDate", "StockCode", "Description"])
    frame = frame[(frame["Quantity"] > 0) & (frame["UnitPrice"] > 0)]
    # Wholesale/bulk lines (e.g. 80k units on one invoice) otherwise dominate
    # the store/SKU series and make daily forecasting meaningless.
    frame = frame[frame["Quantity"] <= float(max_line_quantity)]
    frame = frame[~frame["StockCode"].astype(str).str.upper().isin(
        {"POST", "D", "M", "S", "BANK CHARGES", "PADS", "DOT", "CRUK",
         "AMAZONFEE", "B", "C2"})]
    frame = frame[frame["StockCode"].astype(str).str.contains(r"\d")]

    end_stamp = pd.Timestamp(end) if end else frame["InvoiceDate"].max()
    start_stamp = (pd.Timestamp(start) if start else
                   end_stamp - pd.Timedelta(days=max(1, int(days)) - 1))
    frame = frame[(frame["InvoiceDate"] >= start_stamp)
                  & (frame["InvoiceDate"] <= end_stamp)]
    if frame.empty:
        raise ValueError("No UCI rows matched the requested window.")

    countries = (frame.groupby("Country")["Quantity"].sum()
                 .sort_values(ascending=False).head(max(1, int(max_countries)))
                 .index)
    frame = frame[frame["Country"].isin(countries)]
    skus = (frame.groupby("StockCode")["Quantity"].sum()
            .sort_values(ascending=False).head(max(1, int(max_skus))).index)
    frame = frame[frame["StockCode"].isin(skus)].copy()

    frame["date"] = frame["InvoiceDate"].dt.normalize()
    frame["store_id"] = "UCI_" + frame["Country"].map(_slug)
    frame["sku_id"] = "SKU_" + frame["StockCode"].astype(str).map(_slug)
    frame["category"] = frame["Description"].map(_retail_category)
    frame["revenue"] = frame["Quantity"].astype(float) * frame["UnitPrice"]

    grouped = (frame.groupby(["date", "store_id", "sku_id"],
                             as_index=False)
               .agg(sales=("Quantity", "sum"), revenue=("revenue", "sum"),
                    category=("category", "first")))
    grouped["price"] = grouped["revenue"] / grouped["sales"].replace(0, np.nan)
    grouped = grouped.drop(columns="revenue")
    grouped = _complete_grid(grouped)
    grouped = _limit_series(grouped, max_series)
    grouped["lead_time_days"] = _derive_lead_times(grouped, base=2, spread=6)

    return _finish(
        grouped, out_path,
        source="UCI Online Retail (UCI Machine Learning Repository, id 352)",
        metadata={
            "subset": {
                "max_skus": int(max_skus), "max_countries": int(max_countries),
                "days": int(days), "start": str(start_stamp.date()),
                "end": str(end_stamp.date()), "max_series": int(max_series),
                "max_line_quantity": float(max_line_quantity),
            },
            "notes": [
                "UCI Online Retail has no store id; top countries by units "
                "are used as a market/store proxy.",
                "Cancellations, returns, non-product stock codes and bulk "
                "lines above max_line_quantity are removed before aggregation.",
                "This is a UK online-gift retailer, not grocery demand; use "
                "it to exercise the external-data path, not as a claim about "
                "grocery accuracy.",
            ],
            "license": "CC BY 4.0 (UCI Machine Learning Repository)",
            "citation": ("Chen, D. (2015). Online Retail. UCI Machine Learning "
                         "Repository. https://doi.org/10.24432/C5BW33"),
        },
        derived=["inventory", "lead_time_days", "promotion", "holiday",
                 "web_trend", "competitor_price"],
        seed=seed,
    )


# ---------------------------------------------------------------------------
# Generic UCI single-series CSV
def prepare_uci_series(raw_path, out_path, *, date_column: str = "date",
                       value_column: str = "value",
                       store_column: str | None = None,
                       item_column: str | None = None,
                       category_column: str | None = None,
                       start=None, end=None, max_series: int = 200,
                       seed: int = 42) -> dict:
    """Convert a generic date/value CSV into the canonical schema.

    Useful for UCI time-series datasets that ship one or more series as CSV
    columns (energy demand, orders, traffic).  Missing dates are filled with
    zero and a single store/SKU is created when those columns are absent.
    """
    path = Path(raw_path)
    if not path.exists():
        raise FileNotFoundError(f"UCI series CSV not found at {path}.")
    frame = pd.read_csv(path)
    for column in (date_column, value_column):
        if column not in frame:
            raise ValueError(f"Column {column!r} not found in {path}.")
    frame["date"] = pd.to_datetime(frame[date_column], errors="coerce")
    frame = frame.dropna(subset=["date"])
    if start:
        frame = frame[frame["date"] >= pd.Timestamp(start)]
    if end:
        frame = frame[frame["date"] <= pd.Timestamp(end)]
    frame["store_id"] = (frame[store_column].astype(str) if store_column
                         else "STORE01")
    frame["sku_id"] = (frame[item_column].astype(str) if item_column
                       else "SERIES01")
    frame["category"] = (frame[category_column].astype(str)
                         if category_column else "general")
    frame["sales"] = pd.to_numeric(frame[value_column], errors="coerce")
    frame = frame.dropna(subset=["sales"])
    frame = (frame.groupby(["date", "store_id", "sku_id", "category"],
                           as_index=False)["sales"].sum())
    frame["price"] = 1.0
    frame["promotion"] = 0
    frame["holiday"] = 0
    frame["web_trend"] = 0
    frame["competitor_price"] = 1.0
    frame = _complete_grid(frame)
    frame = _limit_series(frame, max_series)
    frame["lead_time_days"] = _derive_lead_times(frame, base=3, spread=5)

    return _finish(
        frame, out_path,
        source="UCI time-series CSV (generic adapter)",
        metadata={
            "subset": {"max_series": int(max_series)},
            "notes": [
                "Generic date/value adapter; price, inventory, lead time and "
                "calendar flags are derived because the source lacks them.",
            ],
            "license": "Check the source dataset licence",
        },
        derived=["price", "inventory", "lead_time_days", "promotion",
                 "holiday", "web_trend", "competitor_price"],
        seed=seed,
    )
