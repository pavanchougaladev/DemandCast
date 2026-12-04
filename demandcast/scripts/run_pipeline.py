"""End-to-end: data -> baselines -> TFT-MTL -> explainability -> anomalies -> inventory -> registry."""
import json, os, sys, time
import numpy as np, pandas as pd

from demandcast.config import Config
from demandcast.data import generate
from demandcast.features import prepare, split_windows, make_windows
from demandcast.baselines import (seasonal_naive, sarima, train_xgb, predict_xgb, train_lstm, predict_lstm)
from demandcast.train import train_tft, predict
from demandcast.evaluate import score_point, score_tft, reduction_table
from demandcast.explain import xgb_shap, tft_vsn_importance, tft_permutation_importance
from demandcast.anomaly import forecast_frame, fit_detector, detect, score as anomaly_score
from demandcast.inventory import inventory_plan
from demandcast.mlops import ModelRegistry, drift_report
from demandcast.bundle import save_bundle

OUT = sys.argv[1] if len(sys.argv) > 1 else "artifacts"
os.makedirs(OUT, exist_ok=True)
cfg = Config()
t0 = time.time()
panel, news = generate(cfg)
panel.to_csv(f"{OUT}/panel.csv", index=False); news.to_csv(f"{OUT}/news.csv", index=False)
t, sc = prepare(panel, cfg)
tr, va, te = split_windows(t, cfg)
H, ncat = cfg.horizon, int(t.static_cat[:, 1].max()) + 1
y = te["y_raw"]
print(f"data ready: {len(t.skus)} SKUs x {len(t.dates)} days; windows train/val/test = {len(tr['sku'])}/{len(va['sku'])}/{len(te['sku'])}", flush=True)

rows = [score_point(y[..., 0], seasonal_naive(t, te, H), "Seasonal naive"),
        score_point(y[..., 0], sarima(t, te, H, cfg.train_end), "SARIMA")]
xgb = train_xgb(t, tr, H)
rows.append(score_point(y[..., 0], predict_xgb(xgb, t, te, H), "XGBoost"))
lstm = train_lstm(cfg, t, tr, va)
lp = predict_lstm(lstm, te, sc)
rows.append(score_point(y[..., 0], lp[..., 0], "LSTM+exog"))
rows.append(score_point(y[..., 1], lp[..., 1], "LSTM+exog", "inventory"))
print("baselines done", round(time.time() - t0), "s", flush=True)

model, hist = train_tft(cfg, len(t.skus), ncat, t.adj, tr, va)
q = predict(model, te, sc)
rows += score_tft(y, q, cfg.quantiles)
res = pd.DataFrame(rows)
res.to_csv(f"{OUT}/results.csv", index=False)
print(res.round(4).to_string(), flush=True)
red = reduction_table(res)
print({k: round(v, 1) for k, v in red.items()}, flush=True)

# explainability
imp, sv, Xs = xgb_shap(xgb, t, te, H)
vsn = tft_vsn_importance(model, te)
perm, base = tft_permutation_importance(model, te, sc)
expl = dict(xgb_shap_mean_abs=imp.round(4).to_dict(),
            tft_static_weights=vsn["static"].round(4).to_dict(),
            tft_encoder_weights=vsn["encoder"].round(4).to_dict(),
            tft_decoder_weights=vsn["decoder"].round(4).to_dict(),
            tft_local_attention_by_lag=vsn["local_attention_by_lag"].round(4).to_dict(),
            tft_permutation_delta_wmape=perm.set_index("feature_group")["delta_wmape"].round(4).to_dict())
print(json.dumps({k: expl[k] for k in ("tft_permutation_delta_wmape",)}, indent=1), flush=True)

# anomaly detection (IsolationForest fitted on validation residuals, evaluated on test blocks)
vb = make_windows(t, cfg, cfg.train_end, cfg.val_end, H)
iso = fit_detector(forecast_frame(predict(model, vb, sc), vb, t))
adf = detect(forecast_frame(q, te, t), iso)
an_rule = anomaly_score(detect(forecast_frame(q, te, t), None))
an_full = anomaly_score(adf)
print("anomaly rule-only", {k: round(v, 3) for k, v in an_rule.items()}, flush=True)
print("anomaly rule+iforest", {k: round(v, 3) for k, v in an_full.items()}, flush=True)

# inventory plan for the last forecast origin
plans = []
last = np.where(te["d"] == te["d"].max())[0]
for r in last[:3]:
    stock = float(t.extra["inventory"][te["sku"][r], te["d"][r] - 1])
    plans.append(dict(sku=int(te["sku"][r]), **inventory_plan(q[r, :, 0, :], stock, cfg.lead_time, cfg.service_z)))

# drift: reference = last 90 train days vs final 28 days
drift = drift_report(panel, (cfg.train_end - 90, cfg.train_end), (len(t.dates) - 28, len(t.dates)), t.dates)

metrics = dict(results=res.round(4).to_dict("records"), reductions_pct={k: round(v, 1) for k, v in red.items()},
               anomaly_rule_only=an_rule, anomaly_rule_plus_iforest=an_full, explain=expl,
               inventory_plans=plans, drift=drift.round(4).to_dict("records"), history=hist,
               wall_clock_s=round(time.time() - t0))
json.dump(metrics, open(f"{OUT}/metrics.json", "w"), indent=1, default=float)
save_bundle(f"{OUT}/bundle.pt", model, cfg, sc, t.adj, t.skus, meta=dict(sales_wmape=float(res[(res.model.str.startswith("TFT")) & (res.task == "sales")].WMAPE.iloc[0])))
reg = ModelRegistry(f"{OUT}/registry")
reg.register(model, cfg, sc, t.adj, t.skus, dict(test_wmape=float(res[(res.model.str.startswith("TFT")) & (res.task == "sales")].WMAPE.iloc[0])))

# figures
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
fig, ax = plt.subplots(1, 3, figsize=(16, 4))
i = 0; rr = np.where(te["sku"] == i)[0]
days = np.concatenate([t.dates[te["d"][r]: te["d"][r] + H] for r in rr])
ax[0].plot(days, np.concatenate([y[r, :, 0] for r in rr]), "k", lw=1, label="actual")
ax[0].plot(days, np.concatenate([q[r, :, 0, 1] for r in rr]), "C0", lw=1.2, label="TFT-MTL p50")
ax[0].fill_between(days, np.concatenate([q[r, :, 0, 0] for r in rr]), np.concatenate([q[r, :, 0, 2] for r in rr]), color="C0", alpha=.2, label="p10-p90")
ax[0].set_title("SKU 0 sales, 14-day blocks"); ax[0].legend(); ax[0].tick_params(axis="x", rotation=30)
perm.set_index("feature_group").delta_wmape[::-1].plot.barh(ax=ax[1], color="C1"); ax[1].set_title("Permutation importance (Δ WMAPE)")
s = res[res.task == "sales"].set_index("model").WMAPE.sort_values(); s[::-1].plot.barh(ax=ax[2], color="C2"); ax[2].set_title("Test WMAPE (sales)")
plt.tight_layout(); plt.savefig(f"{OUT}/summary.png", dpi=110)
print("ALL DONE", round(time.time() - t0), "s", flush=True)
