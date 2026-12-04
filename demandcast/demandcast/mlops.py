"""Drift detection, retrain triggers, model registry and champion/challenger retraining."""
import json
import os
import time
from dataclasses import replace

import numpy as np
import pandas as pd

from .bundle import load_bundle, save_bundle
from .features import make_windows, prepare, split_windows
from .metrics import wmape
from .train import predict, train_tft

DRIFT_FEATURES = ["sales", "price_ratio", "promo", "web_trend", "comp_price_ratio", "macro", "news_sentiment"]


def psi(ref, cur, bins=10):
    """Population Stability Index. <0.1 stable, 0.1-0.25 moderate, >0.25 major shift."""
    ref, cur = np.asarray(ref, float), np.asarray(cur, float)
    edges = np.unique(np.quantile(ref, np.linspace(0, 1, bins + 1)))
    if len(edges) < 3:
        return 0.0
    edges[0], edges[-1] = -np.inf, np.inf
    r = np.histogram(ref, edges)[0] / len(ref)
    c = np.histogram(cur, edges)[0] / len(cur)
    r, c = np.clip(r, 1e-4, None), np.clip(c, 1e-4, None)
    return float(((c - r) * np.log(c / r)).sum())


def drift_report(panel: pd.DataFrame, ref_days, cur_days, dates):
    """panel is the long panel; ref/cur are (lo, hi) day-index ranges into `dates`."""
    from .features import add_calendar
    df = add_calendar(panel.copy())
    d = pd.DatetimeIndex(dates)
    ref = df[df.date.between(d[ref_days[0]], d[ref_days[1] - 1])]
    cur = df[df.date.between(d[cur_days[0]], d[cur_days[1] - 1])]
    rows = []
    for f in DRIFT_FEATURES:
        v = psi(ref[f], cur[f])
        rows.append((f, v, "major" if v > 0.25 else "moderate" if v > 0.1 else "stable"))
    return pd.DataFrame(rows, columns=["feature", "psi", "status"])


def should_retrain(drift: pd.DataFrame, recent_wmape, ref_wmape, days_since_train,
                   psi_major=0.25, wmape_degradation=0.20, max_age_days=60):
    reasons = []
    major = drift[drift.status == "major"].feature.tolist()
    if major:
        reasons.append(f"major drift in {major}")
    if ref_wmape and recent_wmape > ref_wmape * (1 + wmape_degradation):
        reasons.append(f"WMAPE degraded {100 * (recent_wmape / ref_wmape - 1):.0f}% vs reference")
    if days_since_train > max_age_days:
        reasons.append(f"model is {days_since_train} days old")
    return bool(reasons), reasons


class ModelRegistry:
    """Directory registry: <root>/index.json + <root>/v<N>/bundle.pt. `champion` is the served model."""

    def __init__(self, root):
        self.root = root
        os.makedirs(root, exist_ok=True)
        self.index_path = os.path.join(root, "index.json")
        if not os.path.exists(self.index_path):
            self._write(dict(champion=None, versions=[]))

    def _read(self):
        return json.load(open(self.index_path))

    def _write(self, idx):
        json.dump(idx, open(self.index_path, "w"), indent=2)

    def register(self, model, cfg, scalers, adj, skus, metrics, promote=False):
        idx = self._read()
        v = len(idx["versions"]) + 1
        path = os.path.join(self.root, f"v{v}")
        os.makedirs(path, exist_ok=True)
        save_bundle(os.path.join(path, "bundle.pt"), model, cfg, scalers, adj, skus, meta=dict(metrics=metrics))
        idx["versions"].append(dict(version=v, created=time.strftime("%Y-%m-%dT%H:%M:%S"), metrics=metrics))
        if promote or idx["champion"] is None:
            idx["champion"] = v
        self._write(idx)
        return v

    def champion_path(self):
        c = self._read()["champion"]
        return None if c is None else os.path.join(self.root, f"v{c}", "bundle.pt")

    def promote(self, v):
        idx = self._read()
        idx["champion"] = v
        self._write(idx)

    def info(self):
        return self._read()


def _holdout_wmape(model, t, scalers, cfg, hold_days):
    w = make_windows(t, cfg, len(t.dates) - hold_days, len(t.dates), cfg.horizon)
    return wmape(w["y_raw"][..., 0], predict(model, w, scalers)[..., 0, 1])


def retrain_challenger(panel, cfg, registry: ModelRegistry, hold_days=28, min_gain=0.0, verbose=False):
    """Train a challenger on all data except the last `hold_days`, compare with the champion on that
    hold-out, and promote only if it wins by more than `min_gain` (relative WMAPE)."""
    champ_path = registry.champion_path()
    n_days = panel.groupby("sku_id").size().iloc[0]
    ccfg = replace(cfg, n_days=n_days, val_end=n_days - hold_days, train_end=n_days - hold_days - 70)
    t, sc = prepare(panel, ccfg)
    tr, va, _ = split_windows(t, ccfg)
    model, _ = train_tft(ccfg, len(t.skus), int(t.static_cat[:, 1].max()) + 1, t.adj, tr, va, verbose=verbose)
    chall = _holdout_wmape(model, t, sc, ccfg, hold_days)
    res = dict(challenger_wmape=chall, champion_wmape=None, promoted=False)
    if champ_path:
        cm, ccfg_old, csc, cadj, _ = load_bundle(champ_path)
        ct, _ = prepare(panel, ccfg_old, csc, cadj)
        res["champion_wmape"] = _holdout_wmape(cm, ct, csc, ccfg_old, hold_days)
    win = res["champion_wmape"] is None or chall < res["champion_wmape"] * (1 - min_gain)
    v = registry.register(model, ccfg, sc, t.adj, t.skus, dict(holdout_wmape=chall), promote=win)
    res.update(promoted=bool(win), version=v)
    return res
