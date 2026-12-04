"""Train the baseline direct multi-horizon model and write evaluation artifacts.

The evaluation is a rolling-origin backtest: every scored target is strictly
after the training cutoff, so in-sample accuracy is never reported as
out-of-sample.  A weekly seasonal-naive benchmark is produced alongside the
model so the skill of the model is visible.

Example
-------
python scripts/train.py
python scripts/train.py --data data/processed/m5_subset.csv --out artifacts
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from backend.app.models.direct_forecaster import (  # noqa: E402
    DirectMultiHorizonForecaster, HORIZONS)
from backend.app.models.features import model_matrix, prepare_history  # noqa: E402

SEED = 42
PIPELINE_VERSION = "2.2"


def wmape(y, p) -> float:
    """Weighted MAPE (sum of absolute errors over sum of actuals)."""
    return float(np.abs(y - p).sum() / max(np.abs(y).sum(), 1e-8) * 100.0)


def _sha256(path: Path) -> str | None:
    try:
        digest = hashlib.sha256()
        with path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1 << 20), b""):
                digest.update(chunk)
        return digest.hexdigest()
    except OSError:
        return None


def _package_versions() -> dict:
    versions = {"python": platform.python_version(),
                "platform": platform.platform()}
    try:
        import sklearn
        versions["scikit-learn"] = sklearn.__version__
    except Exception:
        pass
    versions["pandas"] = pd.__version__
    versions["numpy"] = np.__version__
    return versions


def _metrics(actual, predicted) -> dict:
    return {
        "MAE": round(float(mean_absolute_error(actual, predicted)), 3),
        "RMSE": round(float(mean_squared_error(actual, predicted) ** 0.5), 3),
        "WMAPE_pct": round(wmape(actual, predicted), 3),
    }


def _dataset_manifest(path: Path) -> dict:
    manifest_path = path.with_suffix(".manifest.json")
    try:
        payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    except Exception:
        payload = {}
    payload = dict(payload or {})
    payload.setdefault("dataset_path", str(path))
    payload.setdefault("sha256", _sha256(path))
    if "source" not in payload:
        payload["source"] = (
            "Bundled synthetic retailer dataset (scripts/generate_data.py)"
            if "demand_history" in path.name
            else "No dataset manifest found; provenance unknown.")
    return payload


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data", default=str(ROOT / "data/raw/demand_history.csv"))
    parser.add_argument("--out", default=str(ROOT / "artifacts"))
    args = parser.parse_args()

    data_path = Path(args.data)
    out_dir = Path(args.out)
    df = pd.read_csv(data_path, parse_dates=["date"])

    # Chronological cutoff: the last 28 days are held out from training.
    cutoff = df.date.max() - pd.Timedelta(days=28)
    train = df[df.date <= cutoff].copy()
    model = DirectMultiHorizonForecaster().fit(train)

    out_dir.mkdir(parents=True, exist_ok=True)
    model.save(out_dir / "direct_forecaster.joblib")

    # Rolling-origin evaluation: origins sit at or before the cutoff, targets
    # strictly after it.  Seasonal-naive forecasts use only origin information.
    features = prepare_history(df)
    max_horizon = max(HORIZONS)
    origins = features["date"].drop_duplicates().sort_values()
    origins = origins[(origins > cutoff - pd.Timedelta(days=max_horizon))
                      & (origins <= cutoff)]
    snapshot = features[features.date.isin(origins)].copy()

    report = {}
    for horizon in HORIZONS:
        if horizon not in model.models or snapshot.empty:
            continue
        targets = df[["date", "store_id", "sku_id", "sales"]].copy()
        targets["target_date"] = targets["date"]
        targets["date"] = targets["date"] - pd.Timedelta(days=horizon)
        targets = targets.rename(columns={"sales": "actual"})
        joined = snapshot.merge(
            targets, on=["date", "store_id", "sku_id"], how="inner")
        joined = joined[joined["target_date"] > cutoff]
        if not len(joined):
            continue

        actual = joined["actual"].to_numpy(dtype=float)
        predicted = model.models[horizon].predict(model_matrix(joined))
        # Weekly seasonal naive: all supported horizons are multiples of 7, so
        # the forecast is the last observed value at the forecast origin.
        naive = joined["sales"].to_numpy(dtype=float)
        entry = {**_metrics(actual, predicted), "evaluation_rows": int(len(joined))}
        entry.update({f"naive_{key}": value
                      for key, value in _metrics(actual, naive).items()})
        naive_mae = entry["naive_MAE"]
        entry["skill_vs_naive_pct"] = (
            round((1.0 - entry["MAE"] / naive_mae) * 100.0, 2)
            if naive_mae > 0 else 0.0)
        entry["naive_baseline"] = "weekly seasonal naive (origin value)"
        report[str(horizon)] = entry

    evaluation = {
        "protocol": ("rolling-origin snapshot; targets strictly after the "
                     "training cutoff"),
        "training_cutoff": str(cutoff.date()),
        "evaluation_origins": int(len(origins)),
        "benchmark": "weekly seasonal naive",
        "horizons": report,
    }
    (out_dir / "evaluation.json").write_text(
        json.dumps(evaluation, indent=2), encoding="utf-8")

    dataset = _dataset_manifest(data_path)
    model_card = {
        "model": "HistGradientBoosting direct multi-horizon baseline",
        "trained_through": str(train.date.max().date()),
        "training_rows": len(train),
        "horizons_days": list(model.models.keys()),
        "data_end": str(df.date.max().date()),
        "data_rows": int(len(df)),
        "dataset_source": dataset.get("source"),
        "dataset_sha256": dataset.get("sha256"),
        "features": list(getattr(model, "feature_columns", [])),
        "data_warning": ("Synthetic/demo data unless replaced by a real "
                         "dataset."),
    }
    (out_dir / "model_card.json").write_text(
        json.dumps(model_card, indent=2), encoding="utf-8")

    pipeline = {
        "pipeline_version": PIPELINE_VERSION,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "command": " ".join([Path(sys.executable).name, "scripts/train.py",
                             "--data", str(data_path), "--out", str(out_dir)]),
        "seed": SEED,
        "dataset": {
            "path": str(data_path),
            "sha256": dataset.get("sha256"),
            "rows": int(len(df)),
            "source": dataset.get("source"),
            "date_start": str(df.date.min().date()),
            "date_end": str(df.date.max().date()),
            "stores": int(df.store_id.nunique()),
            "skus": int(df.sku_id.nunique()),
            "derived_fields": dataset.get("derived_fields", {}),
        },
        "training": {
            "cutoff": str(cutoff.date()),
            "rows": int(len(train)),
            "horizons_days": sorted(model.models.keys()),
        },
        "evaluation": {
            "protocol": evaluation["protocol"],
            "origins": evaluation["evaluation_origins"],
            "horizons": report,
        },
        "environment": _package_versions(),
        "artifacts": {
            "model": str(out_dir / "direct_forecaster.joblib"),
            "evaluation": str(out_dir / "evaluation.json"),
            "model_card": str(out_dir / "model_card.json"),
        },
    }
    (out_dir / "pipeline_manifest.json").write_text(
        json.dumps(pipeline, indent=2), encoding="utf-8")

    print(json.dumps(report, indent=2))
    print(f"\nWrote artifacts to {out_dir}")


if __name__ == "__main__":
    main()
