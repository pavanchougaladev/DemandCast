"""Model-agnostic forecast explanations.

The primary method is permutation importance: shuffle one feature at a time
and measure how much held-out MAE degrades.  It is slower than SHAP but works
for every sklearn-compatible model and needs no extra dependency.  If the
optional ``shap`` package is installed, a TreeExplainer path is attempted
first for tree models.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error

from ..models.features import model_matrix, prepare_history

FEATURE_LABELS = {
    "lag_1": "Sales yesterday",
    "lag_7": "Sales 7 days ago",
    "lag_14": "Sales 14 days ago",
    "lag_28": "Sales 28 days ago",
    "roll_mean_7": "7-day rolling mean",
    "roll_mean_28": "28-day rolling mean",
    "roll_std_28": "28-day demand volatility",
    "price": "Price",
    "promotion": "Promotion",
    "holiday": "Holiday",
    "web_trend": "Web/search trend",
    "competitor_price": "Competitor price",
    "dayofweek": "Day of week",
    "month": "Month",
    "dayofyear": "Day of year",
    "lead_time_days": "Supplier lead time",
    "sku_id": "SKU identity (coded)",
    "store_id": "Store identity (coded)",
    "category": "Category identity (coded)",
}

_CACHE: dict[tuple, dict] = {}
_MAX_CACHE = 48


def _cache_key(model, data, sku_id, store_id, horizon, top_k, sample_size):
    return (id(model), sku_id, store_id, int(horizon), int(top_k),
            int(sample_size), len(data), str(pd.to_datetime(data["date"]).max()))


def explain_forecast(model, data: pd.DataFrame, sku_id: str,
                     store_id: str | None = None, horizon: int = 28,
                     top_k: int = 10, sample_size: int = 200,
                     seed: int = 42) -> dict:
    """Explain the baseline horizon model for one SKU/store.

    The explanation is a global-within-scope importance: rows for the
    requested SKU/store when there are enough, otherwise the whole portfolio.
    It describes what drives the model on recent history, not a causal claim.
    """
    key = _cache_key(model, data, sku_id, store_id, horizon, top_k,
                     sample_size)
    if key in _CACHE:
        return _CACHE[key]

    if not getattr(model, "models", None):
        raise ValueError("The baseline model has no trained horizon models.")
    horizon = int(horizon)
    horizon_used = (horizon if horizon in model.models
                    else min(model.models, key=lambda value: abs(value - horizon)))

    history = prepare_history(data)
    history["_target"] = (history.groupby(["store_id", "sku_id"])["sales"]
                          .shift(-horizon_used))
    valid = history.dropna(subset=["_target", "lag_28"])
    subset = valid[valid["sku_id"].astype(str) == str(sku_id)]
    scope = "sku"
    if store_id:
        subset = subset[subset["store_id"].astype(str) == str(store_id)]
        scope = "sku_store"
    if len(subset) < max(30, top_k):
        subset = valid
        scope = "portfolio"
    if subset.empty:
        raise ValueError("Not enough history to explain this forecast.")

    sample = subset.sample(n=min(int(sample_size), len(subset)),
                           random_state=int(seed))
    features = model_matrix(sample)
    target = sample["_target"].to_numpy(dtype=float)
    estimator = model.models[horizon_used]
    baseline = float(mean_absolute_error(target, estimator.predict(features)))

    method = "permutation_importance"
    values = None
    try:  # Optional, if the user installed shap.
        import shap  # type: ignore
        explainer = shap.TreeExplainer(estimator)
        shap_values = explainer.shap_values(features)
        if isinstance(shap_values, list):
            shap_values = shap_values[0]
        shap_values = np.asarray(shap_values, dtype=float)
        if shap_values.ndim == 3:
            shap_values = shap_values[0]
        if shap_values.ndim != 2 or shap_values.shape[1] != features.shape[1]:
            raise ValueError("Unexpected SHAP output shape")
        values = np.abs(shap_values).mean(axis=0)
        method = "shap_tree"
    except Exception:
        values = None

    if values is None:
        rng = np.random.default_rng(int(seed))
        values = []
        for column in features.columns:
            shuffled = features[column].to_numpy(copy=True)
            rng.shuffle(shuffled)
            permuted = features.copy()
            permuted[column] = shuffled
            score = mean_absolute_error(target, estimator.predict(permuted))
            values.append(max(0.0, float(score - baseline)))
        values = np.asarray(values, dtype=float)

    total = float(values.sum())
    if total <= 1e-12:
        percentages = np.zeros_like(values)
    else:
        percentages = values / total * 100.0
    correlations = []
    for column in features.columns:
        try:
            with np.errstate(invalid="ignore", divide="ignore"):
                correlation = float(np.corrcoef(features[column], target)[0, 1])
        except Exception:
            correlation = 0.0
        correlations.append(0.0 if not np.isfinite(correlation) else correlation)

    ranking = sorted(range(len(features.columns)),
                     key=lambda index: values[index], reverse=True)[:max(1, int(top_k))]
    rows = []
    for index in ranking:
        column = features.columns[index]
        correlation = correlations[index]
        rows.append({
            "feature": column,
            "label": FEATURE_LABELS.get(column, column),
            "importance_pct": round(float(percentages[index]), 2),
            "mae_increase": round(float(values[index]), 4),
            "correlation": round(correlation, 3),
            "direction": ("higher values associated with higher demand"
                          if correlation > 0.05 else
                          "higher values associated with lower demand"
                          if correlation < -0.05 else "no clear direction"),
        })

    result = {
        "sku_id": str(sku_id),
        "store_id": store_id,
        "requested_horizon": horizon,
        "horizon_used": int(horizon_used),
        "scope": scope,
        "rows": int(len(sample)),
        "baseline_mae": round(baseline, 4),
        "method": method,
        "features": rows,
        "notes": [
            "Importance is measured by shuffling one feature at a time and "
            "re-scoring held-out history; it is not causal.",
            "Coded SKU/store/category identities absorb cross-series level "
            "differences, so their importance can look large.",
            "Install the optional shap package to use TreeSHAP for tree "
            "models automatically.",
        ],
    }
    if len(_CACHE) >= _MAX_CACHE:
        _CACHE.pop(next(iter(_CACHE)))
    _CACHE[key] = result
    return result
