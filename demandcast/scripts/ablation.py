"""Ablate SOTA components of TFT-MTL (same seed/splits). Usage: python scripts/ablation.py no_graph no_hier no_text"""
import sys, json
from dataclasses import replace
import numpy as np
from demandcast.config import Config
from demandcast.data import generate
from demandcast.features import prepare, split_windows
from demandcast.train import train_tft, predict
from demandcast.metrics import wmape, pinball

cfg0 = Config()
panel, _ = generate(cfg0)
out = {}
for v in sys.argv[1:]:
    cfg = replace(cfg0, gnn_layers=0) if v == "no_graph" else replace(cfg0, hier_attn=False) if v == "no_hier" else cfg0
    t, sc = prepare(panel, cfg)
    if v == "no_text":
        t.obs_real[..., 3:5] = 0.0                      # news_sentiment, news_disruption
    tr, va, te = split_windows(t, cfg)
    if v == "no_text":
        for w in (tr, va, te):
            w["enc_obs"][..., 3:5] = 0.0
    m, h = train_tft(cfg, len(t.skus), 3, t.adj, tr, va, verbose=False)
    q = predict(m, te, sc); y = te["y_raw"]
    out[v] = dict(epochs_run=len(h), sales_wmape=round(wmape(y[..., 0], q[..., 0, 1]), 4),
                  inv_wmape=round(wmape(y[..., 1], q[..., 1, 1]), 4),
                  sales_pinball=round(pinball(y[..., 0], q[..., 0, :], cfg.quantiles), 3))
    print(v, out[v], flush=True)
