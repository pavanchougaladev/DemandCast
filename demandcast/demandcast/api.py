"""FastAPI service. Env: DEMANDCAST_ARTIFACTS (dir with bundle.pt + panel.csv, default ./artifacts)."""
import os
from contextlib import asynccontextmanager

import pandas as pd
from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel

from .anomaly import detect, forecast_frame
from .data import load_panel_csv
from .explain import tft_permutation_importance, tft_vsn_importance
from .features import make_windows
from .inference import Forecaster
from .mlops import drift_report
from .train import predict

STATE = {}


def _load():
    root = os.environ.get("DEMANDCAST_ARTIFACTS", "artifacts")
    STATE["root"] = root
    STATE["fc"] = Forecaster(os.path.join(root, "bundle.pt"), os.path.join(root, "panel.csv"))
    STATE["panel"] = load_panel_csv(os.path.join(root, "panel.csv"))


@asynccontextmanager
async def lifespan(app):
    _load()
    yield


app = FastAPI(title="DemandCast", version="1.0.0", lifespan=lifespan)


class ForecastRequest(BaseModel):
    sku: int
    as_of_index: int | None = None


@app.get("/health")
def health():
    fc = STATE["fc"]
    return dict(status="ok", skus=len(fc.t.skus), horizon=fc.cfg.horizon, last_origin=fc.last_origin,
                model_meta=fc.meta)


@app.post("/forecast")
def forecast(req: ForecastRequest):
    try:
        return STATE["fc"].forecast(req.sku, req.as_of_index)
    except (ValueError, IndexError) as e:
        raise HTTPException(400, str(e))


@app.get("/explain")
def explain():
    fc = STATE["fc"]
    w = make_windows(fc.t, fc.cfg, fc.cfg.val_end, len(fc.t.dates), fc.cfg.horizon)
    v = tft_vsn_importance(fc.model, w)
    perm, base = tft_permutation_importance(fc.model, w, fc.scalers)
    return dict(
        variable_selection={k: v[k].round(4).to_dict() for k in ("static", "encoder", "decoder")},
        local_attention_by_lag=v["local_attention_by_lag"].round(4).to_dict(),
        permutation_importance=dict(base_wmape=base, delta_wmape=perm.set_index("feature_group")["delta_wmape"].round(4).to_dict()),
    )


@app.get("/anomalies")
def anomalies(sku: int | None = None):
    fc = STATE["fc"]
    w = make_windows(fc.t, fc.cfg, fc.cfg.val_end, len(fc.t.dates), fc.cfg.horizon)
    df = detect(forecast_frame(predict(fc.model, w, fc.scalers), w, fc.t))
    df = df[df.flag]
    if sku is not None:
        df = df[df.sku == sku]
    df = df.assign(date=df.date.astype(str))
    return df[["sku", "date", "type", "z_sales", "z_inv"]].round(2).to_dict("records")


@app.get("/drift")
def drift(window: int = Query(28, ge=7, le=120)):
    fc = STATE["fc"]
    T = len(fc.t.dates)
    rep = drift_report(STATE["panel"], (fc.cfg.train_end - 90, fc.cfg.train_end), (T - window, T), fc.t.dates)
    return rep.round(4).to_dict("records")
