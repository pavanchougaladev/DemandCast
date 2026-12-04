"""Streamlit dashboard: forecasts, accuracy, explainability, anomalies, inventory, drift.
Run:  PYTHONPATH=. streamlit run dashboard/app.py   (needs artifacts/ from scripts/run_pipeline.py)"""
import json
import os

import numpy as np
import pandas as pd
import streamlit as st

from demandcast.anomaly import detect, forecast_frame
from demandcast.features import make_windows
from demandcast.inference import Forecaster
from demandcast.train import predict

ROOT = os.environ.get("DEMANDCAST_ARTIFACTS", "artifacts")
st.set_page_config(page_title="DemandCast", layout="wide")


@st.cache_resource
def load():
    return Forecaster(f"{ROOT}/bundle.pt", f"{ROOT}/panel.csv"), json.load(open(f"{ROOT}/metrics.json"))


fc, M = load()
st.title("DemandCast: demand forecasting and inventory intelligence")
tabs = st.tabs(["Forecast", "Accuracy", "Why (explainability)", "Disruptions", "Drift"])

with tabs[0]:
    c1, c2 = st.columns(2)
    sku = c1.selectbox("SKU", [int(s) for s in fc.t.skus])
    origin = c2.slider("Forecast origin (day index)", fc.cfg.encoder_len, fc.last_origin, fc.last_origin)
    f = fc.forecast(sku, origin)
    d = pd.DataFrame({"date": pd.to_datetime(f["dates"]), "actual": f["actual_sales"], **{f"p{k}": f["sales"][f"p{k}"] for k in (10, 50, 90)}}).set_index("date")
    st.line_chart(d)
    p = f["inventory_plan"]
    a, b, c, e = st.columns(4)
    a.metric("Stock on hand", f"{p['stock']:.0f}")
    b.metric("Reorder point", f"{p['reorder_point']:.0f}")
    c.metric("Stockout risk (lead time)", f"{100 * p['stockout_risk_lead_time']:.1f}%")
    e.metric("Action", p["action"])
    st.caption(f"Recommended order-up-to {p['order_up_to']:.0f}; suggested qty {p['recommended_order_qty']:.0f}. Heuristic (independent daily errors).")

with tabs[1]:
    r = pd.DataFrame(M["results"])
    st.dataframe(r[r.task == "sales"].set_index("model")[["WMAPE", "MAE", "RMSE", "WMAPE_h1_7", "WMAPE_h8_plus"]].round(4))
    st.json(M["reductions_pct"])
    st.dataframe(r[r.model.str.startswith("TFT")].set_index("task")[["WMAPE", "pinball", "coverage_80"]].round(4))

with tabs[2]:
    ex = M["explain"]
    st.subheader("Permutation importance (increase in WMAPE when shuffled)")
    st.bar_chart(pd.Series(ex["tft_permutation_delta_wmape"]))
    st.subheader("XGBoost SHAP (mean |value|)")
    st.bar_chart(pd.Series(ex["xgb_shap_mean_abs"]))
    st.subheader("TFT variable-selection weights")
    st.bar_chart(pd.Series(ex["tft_encoder_weights"]))

with tabs[3]:
    w = make_windows(fc.t, fc.cfg, fc.cfg.val_end, len(fc.t.dates), fc.cfg.horizon)
    df = detect(forecast_frame(predict(fc.model, w, fc.scalers), w, fc.t))
    st.write(f"{int(df.flag.sum())} flagged SKU-days in the test period")
    st.dataframe(df[df.flag][["sku", "date", "type", "z_sales", "z_inv"]].round({"z_sales": 2, "z_inv": 2}))

with tabs[4]:
    st.dataframe(pd.DataFrame(M["drift"]))
