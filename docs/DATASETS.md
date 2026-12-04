# External datasets

DemandCast AI ships with a synthetic dataset so the full stack runs offline.
Real public datasets can be converted into the same canonical contract with
`scripts/prepare_dataset.py`. No M5, Favorita or UCI data is redistributed in
this repository, and no accuracy claim is made for any adapter output.

## Canonical contract

Every adapter produces one row per `store_id`, `sku_id`, `date` with this
schema:

```text
date, store_id, sku_id, category, price, promotion, holiday, web_trend,
competitor_price, sales, inventory, lead_time_days
```

`backend/app/data/schema.py` validates the table on write and on API startup.
The sidecar `<dataset>.manifest.json` records the source, subset, row counts,
SHA-256 and **every derived field**. Public datasets usually do not publish
inventory, competitor prices, web trends or supplier lead times; those columns
are derived deterministically and labelled as such. Do not present derived
values as observed retailer data.

## Quick commands

```powershell
# Kaggle M5 (Walmart): top 20 items, two stores, last 365 days
python scripts/prepare_dataset.py m5 `
  --raw data/external/m5 --out data/processed/m5_subset.csv `
  --max-skus 20 --stores CA_1,TX_1 --days 365

# Kaggle Favorita: top 25 families, stores 1-3, last 365 days
python scripts/prepare_dataset.py favorita `
  --raw data/external/favorita --out data/processed/favorita_subset.csv `
  --max-families 25 --stores 1,2,3 --days 365

# UCI Online Retail (id 352), top 25 stock codes in the top 4 countries
python scripts/prepare_dataset.py uci-retail `
  --raw "data/external/uci/Online Retail.xlsx" `
  --out data/processed/uci_online_retail.csv `
  --max-skus 25 --max-countries 4 --days 365

# Any generic UCI date/value CSV
python scripts/prepare_dataset.py uci-series `
  --raw data/external/uci/series.csv --out data/processed/uci_series.csv `
  --date-column date --value-column value
```

Then point the API at the prepared file and retrain:

```powershell
$env:DEMANDCAST_DATA = "data/processed/m5_subset.csv"
python scripts/train.py --data $env:DEMANDCAST_DATA --out artifacts
uvicorn backend.app.main:app --reload
```

Training a custom dataset writes `evaluation.json`, `model_card.json` and
`pipeline_manifest.json` into `--out`. Use `--out artifacts` to make the API
pick the new baseline up directly.

## Source details

### M5 Forecasting — Accuracy (Kaggle / Walmart)

Required files in `--raw`:

- `sales_train_evaluation.csv` or `sales_train_validation.csv`
- `calendar.csv`
- `sell_prices.csv` (optional; a median price is used when absent)

The adapter reads only the requested stores and date window, melts only the
top-selling items and joins calendar events plus weekly prices. `holiday` is
inferred from `event_type_1 == "Holiday"`.

| Field | Origin |
|---|---|
| `sales` | Observed unit sales. |
| `price` | `sell_prices.csv`; median fallback. |
| `holiday` | M5 calendar event type. |
| `store_id`, `sku_id`, `category` | M5 `store_id`, `item_id`, `cat_id`. |
| `promotion` | Not available; set to 0. |
| `web_trend`, `competitor_price` | Not available; derived/zero. |
| `inventory`, `lead_time_days` | Derived (documented in the manifest). |

Memory: the full M5 matrix is large. Always subset with `--stores`,
`--max-skus`, `--days` and `--max-series`. The adapter never melts the full
30k-series matrix.

Download: accept the competition rules on Kaggle, then use the Kaggle CLI:

```powershell
kaggle competitions download -c m5-forecasting-accuracy -p data/external/m5
Expand-Archive data/external/m5/m5-forecasting-accuracy.zip -DestinationPath data/external/m5
```

### Favorita Grocery Sales Forecasting (Kaggle)

Required file: `train.csv`. Optional: `holidays_events.csv`.

Favorita `train.csv` is **store/family/day**, not item-level. Each family is
mapped to a synthetic SKU id (`FAMILY_<name>`), so demand is category-level.
Prices are not published; a stable family-level proxy is used. National
non-transferred holidays set `holiday = 1`.

Download after accepting the competition rules:

```powershell
kaggle competitions download -c favorita-grocery-sales-forecasting -p data/external/favorita
Expand-Archive data/external/favorita/favorita-grocery-sales-forecasting.zip -DestinationPath data/external/favorita
```

### UCI Online Retail (UCI id 352)

Source: <https://archive.ics.uci.edu/dataset/352/online+retail> (CC BY 4.0).
The workbook is `Online Retail.xlsx`; install `openpyxl` from
`requirements-optional.txt` or convert it to CSV.

The adapter:

- removes cancellations/returns (`Quantity <= 0`), non-product stock codes
  (`POST`, `DOT`, bank charges, etc.) and bulk lines above
  `--max-line-quantity` (default 10 000 units),
- aggregates invoice lines to country/stock-code/day,
- uses the top countries by units as a **market/store proxy** (there is no
  physical store id),
- derives `category` from the free-text description with keyword rules.

This is a UK online gift retailer, not grocery demand. Expect sparse daily
series (roughly 79% zero-sales rows in the 25-SKU/4-country demo subset). It
exercises the external-data path; it is not evidence of grocery accuracy.

### Generic UCI series

`uci-series` accepts any CSV with date and value columns, plus optional
store/item/category columns. Missing dates are filled with zero sales. Useful
for energy demand, orders, traffic and similar single-series datasets.

## Reproducibility and provenance

Each prepared file gets `<name>.manifest.json`:

```json
{
  "source": "...",
  "dataset_path": "...",
  "rows": 34310,
  "date_start": "2010-12-10",
  "date_end": "2011-12-09",
  "stores": 4,
  "skus": 25,
  "categories": 6,
  "sha256": "...",
  "derived_fields": {"inventory": "...", "lead_time_days": "..."},
  "notes": ["..."],
  "prepared_at": "..."
}
```

`scripts/train.py` writes `pipeline_manifest.json` with the dataset hash,
training cutoff, row counts, environment versions, evaluation protocol and
artifact paths. Every adapter also accepts `--seed` (default 42) for the derived
inventory simulation. The API exposes both at `GET /dataset` and `GET
/pipeline`, and the dashboard shows them under **Model health → Dataset
provenance**.

The evaluation also reports a weekly seasonal-naive benchmark per horizon
(`naive_MAE`, `skill_vs_naive_pct`). A model that cannot beat this baseline on a
real dataset is not adding value, regardless of its architecture.

## Honest caveats

- The adapters are tested with tiny synthetic fixtures shaped like the public
  files; the public datasets themselves are not bundled.
- M5/Favorita inventory, lead times, competitor prices and web trends are
  **derived**, not observed. The manifest always discloses this.
- Favorita is family-level; M5 is item/store-level; UCI Online Retail is
  transactional. Their evaluation numbers are not directly comparable.
- The UCI country→store mapping and Favorita family→SKU mapping are proxies.
- Validate licensing and competition rules before redistributing any prepared
  file or model trained on competition data.
