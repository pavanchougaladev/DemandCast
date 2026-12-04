"""Prepare an external retail dataset for DemandCast AI.

Examples
--------
python scripts/prepare_dataset.py m5 \
    --raw data/external/m5 --out data/processed/m5_subset.csv \
    --max-skus 20 --stores CA_1,TX_1 --days 365

python scripts/prepare_dataset.py favorita \
    --raw data/external/favorita --out data/processed/favorita_subset.csv \
    --max-families 25 --stores 1,2,3 --days 365

python scripts/prepare_dataset.py uci-retail \
    --raw "data/external/uci/Online Retail.xlsx" \
    --out data/processed/uci_online_retail.csv --max-skus 25 --max-countries 4

python scripts/prepare_dataset.py uci-series \
    --raw data/external/uci/orders.csv --out data/processed/uci_orders.csv \
    --date-column date --value-column value
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from backend.app.data.adapters import (prepare_favorita, prepare_m5,  # noqa: E402
                                       prepare_uci_online_retail,
                                       prepare_uci_series)


def _csv_list(value):
    if not value:
        return None
    return [item.strip() for item in str(value).split(",") if item.strip()]


def _int_list(value):
    if not value:
        return None
    return [int(item) for item in str(value).split(",") if item.strip()]


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    m5 = sub.add_parser("m5", help="Prepare the Kaggle M5 Walmart dataset.")
    m5.add_argument("--raw", default="data/external/m5")
    m5.add_argument("--out", default="data/processed/m5_subset.csv")
    m5.add_argument("--max-skus", type=int, default=20)
    m5.add_argument("--stores", default="")
    m5.add_argument("--start", default=None)
    m5.add_argument("--end", default=None)
    m5.add_argument("--days", type=int, default=365)
    m5.add_argument("--max-series", type=int, default=200)

    fav = sub.add_parser("favorita",
                         help="Prepare the Kaggle Favorita grocery dataset.")
    fav.add_argument("--raw", default="data/external/favorita")
    fav.add_argument("--out", default="data/processed/favorita_subset.csv")
    fav.add_argument("--max-families", type=int, default=25)
    fav.add_argument("--stores", default="")
    fav.add_argument("--start", default=None)
    fav.add_argument("--end", default=None)
    fav.add_argument("--days", type=int, default=365)
    fav.add_argument("--max-series", type=int, default=200)

    uci = sub.add_parser("uci-retail",
                         help="Prepare UCI Online Retail (id 352).")
    uci.add_argument("--raw", default="data/external/uci/Online Retail.xlsx")
    uci.add_argument("--out", default="data/processed/uci_online_retail.csv")
    uci.add_argument("--max-skus", type=int, default=25)
    uci.add_argument("--max-countries", type=int, default=4)
    uci.add_argument("--max-line-quantity", type=float, default=10000)
    uci.add_argument("--start", default=None)
    uci.add_argument("--end", default=None)
    uci.add_argument("--days", type=int, default=365)
    uci.add_argument("--max-series", type=int, default=120)

    series = sub.add_parser(
        "uci-series", help="Prepare a generic UCI date/value CSV.")
    series.add_argument("--raw", required=True)
    series.add_argument("--out", default="data/processed/uci_series.csv")
    series.add_argument("--date-column", default="date")
    series.add_argument("--value-column", default="value")
    series.add_argument("--store-column", default=None)
    series.add_argument("--item-column", default=None)
    series.add_argument("--category-column", default=None)
    series.add_argument("--start", default=None)
    series.add_argument("--end", default=None)
    series.add_argument("--max-series", type=int, default=200)
    for subparser in (m5, fav, uci, series):
        subparser.add_argument("--seed", type=int, default=42)
    return parser


def main():
    args = build_parser().parse_args()
    if args.command == "m5":
        manifest = prepare_m5(
            args.raw, args.out, max_skus=args.max_skus,
            stores=_csv_list(args.stores), start=args.start, end=args.end,
            days=args.days, max_series=args.max_series, seed=args.seed)
    elif args.command == "favorita":
        manifest = prepare_favorita(
            args.raw, args.out, max_families=args.max_families,
            stores=_int_list(args.stores), start=args.start, end=args.end,
            days=args.days, max_series=args.max_series, seed=args.seed)
    elif args.command == "uci-retail":
        manifest = prepare_uci_online_retail(
            args.raw, args.out, max_skus=args.max_skus,
            max_countries=args.max_countries,
            max_line_quantity=args.max_line_quantity, start=args.start,
            end=args.end, days=args.days, max_series=args.max_series,
            seed=args.seed)
    else:
        manifest = prepare_uci_series(
            args.raw, args.out, date_column=args.date_column,
            value_column=args.value_column, store_column=args.store_column,
            item_column=args.item_column,
            category_column=args.category_column, start=args.start,
            end=args.end, max_series=args.max_series, seed=args.seed)

    print(json.dumps({
        "dataset_path": manifest["dataset_path"],
        "source": manifest["source"],
        "rows": manifest["rows"],
        "date_start": manifest["date_start"],
        "date_end": manifest["date_end"],
        "stores": manifest["stores"],
        "skus": manifest["skus"],
        "categories": manifest["categories"],
        "derived_fields": sorted(manifest["derived_fields"]),
        "seed": manifest.get("seed"),
        "sha256": manifest["sha256"],
    }, indent=2))
    print("\nPoint the API at it with:")
    print(f'  $env:DEMANDCAST_DATA="{manifest["dataset_path"]}"')
    print("Then retrain: python scripts/train.py")


if __name__ == "__main__":
    main()
