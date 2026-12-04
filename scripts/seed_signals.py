"""Seed the market-signal store with demo headlines.

Signals are synthetic examples for UI/demo purposes, not real market data.
Run: python scripts/seed_signals.py
"""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from backend.app.agents.market_intelligence import (  # noqa: E402
    MarketIntelligenceAgent, MarketSignalStore)
from backend.app.config import SIGNAL_PATH  # noqa: E402

SAMPLES = [
    ("Beverages", "Viral social media trend drives a demand surge for canned drinks",
     "social"),
    ("Snacks", "Major port strike causes shipment delays and retail backlogs for snacks",
     "news"),
    ("Personal Care", "Supplier recall and contamination concerns hit personal-care products",
     "news"),
    ("Household", "Heatwave lifts household cleaning demand; promotion campaign extended",
     "social"),
    ("Beverages", "New tariff on imported ingredients raises beverage input costs",
     "news"),
]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default=str(SIGNAL_PATH))
    parser.add_argument("--reset", action="store_true",
                        help="Delete existing signal records before seeding.")
    args = parser.parse_args()
    path = Path(args.out)
    if args.reset and path.exists():
        path.unlink()
    store = MarketSignalStore(MarketIntelligenceAgent(), path=str(path))
    for category, text, source in SAMPLES:
        store.ingest(text, category=category.lower(), source=source)
    print(f"Stored {len(store.records)} demo signal records -> {path}")
    print("These are synthetic demo headlines, not real market data.")


if __name__ == "__main__":
    main()
