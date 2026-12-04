import json
import numpy as np
import pandas as pd
import pytest

from demandcast.sentiment import lexicon_score, _parse_llm_json, score_headlines
from demandcast.mlops import psi, drift_report, should_retrain, ModelRegistry, retrain_challenger
from demandcast.anomaly import forecast_frame, detect, fit_detector, score
from demandcast.inventory import inventory_plan
from demandcast.baselines import seasonal_naive, train_xgb, predict_xgb
from demandcast.train import predict
from demandcast.explain import tft_permutation_importance, tft_vsn_importance, xgb_shap


def test_sentiment_lexicon_and_llm_parsing():
    s, d = lexicon_score("Port strike delays shipments of snacks")
    assert d == 1
    assert lexicon_score("Retail sales surge as consumer confidence climbs")[0] > 0
    assert lexicon_score("Weak demand hits sellers")[0] < 0
    sc, dis = _parse_llm_json('```json\n[{"sentiment": 2.0, "supply_disruption": 1}, {"sentiment": -0.5, "supply_disruption": 0}]\n```', 2)
    assert sc == [1.0, -0.5] and dis == [1, 0]
    with pytest.raises(ValueError):
        _parse_llm_json("[]", 2)


def test_llm_backend_falls_back_without_credentials():
    s, d = score_headlines(["Port strike delays shipments"], backend="claude")
    assert d == [1]


def test_psi():
    rng = np.random.default_rng(0)
    a = rng.normal(0, 1, 5000)
    assert psi(a, rng.normal(0, 1, 5000)) < 0.1
    assert psi(a, rng.normal(2, 1, 5000)) > 0.25


def test_drift_and_retrain_trigger(tiny):
    t, cfg = tiny["t"], tiny["cfg"]
    shifted = tiny["panel"].copy()
    m = shifted.date >= t.dates[-28]
    shifted.loc[m, "web_trend"] += 40
    rep = drift_report(shifted, (cfg.train_end - 90, cfg.train_end), (len(t.dates) - 28, len(t.dates)), t.dates)
    assert rep.set_index("feature").loc["web_trend", "status"] == "major"
    yes, why = should_retrain(rep, 0.30, 0.20, 10)
    assert yes and len(why) >= 2
    no, _ = should_retrain(rep[rep.status == "stable"], 0.2, 0.2, 10)
    assert not no


def test_anomaly_pipeline_runs_and_scores(tiny):
    m, sc, te, va, t = tiny["model"], tiny["sc"], tiny["te"], tiny["va"], tiny["t"]
    iso = fit_detector(forecast_frame(predict(m, va, sc), va, t))
    df = detect(forecast_frame(predict(m, te, sc), te, t), iso)
    r = score(df)
    assert 0 <= r["precision"] <= 1 and 0 <= r["recall"] <= 1
    # injected massive supply drop must be flagged by the rule layer
    fake = df.copy(); fake["z_inv"] = -8.0; fake["z_sales"] = 0.0
    assert detect(fake).flag.all()


def test_inventory_plan_logic():
    q = np.tile([[80.0, 100.0, 120.0]], (14, 1))
    low = inventory_plan(q, 150.0)
    high = inventory_plan(q, 5000.0)
    assert low["action"] == "REORDER NOW" and high["action"] == "OK"
    assert low["stockout_risk_lead_time"] > 0.5 > high["stockout_risk_lead_time"]
    assert low["days_of_cover"] == 1 and high["days_of_cover"] is None


def test_xgb_and_shap(tiny):
    t, tr, te, cfg = tiny["t"], tiny["tr"], tiny["te"], tiny["cfg"]
    x = train_xgb(t, tr, cfg.horizon, n_estimators=30)
    p = predict_xgb(x, t, te, cfg.horizon)
    assert p.shape == (len(te["sku"]), cfg.horizon)
    imp, sv, Xs = xgb_shap(x, t, te, cfg.horizon, max_rows=200)
    assert sv.shape == Xs.shape and imp.iloc[0] > 0


def test_tft_explainability(tiny):
    v = tft_vsn_importance(tiny["model"], tiny["te"])
    for k in ("static", "encoder", "decoder"):
        assert abs(v[k].sum() - 1) < 1e-4
    perm, base = tft_permutation_importance(tiny["model"], tiny["te"], tiny["sc"])
    assert len(perm) == 9 and np.isfinite(base)


def test_registry_and_champion_challenger(tiny, tmp_path):
    cfg = tiny["cfg"]
    reg = ModelRegistry(str(tmp_path / "reg"))
    reg.register(tiny["model"], cfg, tiny["sc"], tiny["t"].adj, tiny["t"].skus, dict(x=1))
    assert reg.info()["champion"] == 1 and reg.champion_path().endswith("v1/bundle.pt")
    from dataclasses import replace
    res = retrain_challenger(tiny["panel"], replace(cfg, epochs=2), reg, hold_days=28)
    assert res["version"] == 2 and res["champion_wmape"] is not None
    assert reg.info()["champion"] == (2 if res["promoted"] else 1)
