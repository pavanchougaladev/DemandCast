import time, numpy as np, pandas as pd
from demandcast.data import generate
from demandcast.config import Config
from demandcast.features import prepare, split_windows
from demandcast.baselines import *
from demandcast.evaluate import score_point
cfg = Config(); p, _ = generate(cfg); t, sc = prepare(p, cfg); tr, va, te = split_windows(t, cfg)
y = te["y_raw"][..., 0]; H = cfg.horizon; rows = []
tt = time.time(); rows.append(score_point(y, seasonal_naive(t, te, H), "Seasonal naive")); print("naive", round(time.time()-tt,1))
tt = time.time(); rows.append(score_point(y, sarima(t, te, H, cfg.train_end), "SARIMA")); print("sarima", round(time.time()-tt,1))
tt = time.time(); x = train_xgb(t, tr, H); rows.append(score_point(y, predict_xgb(x, t, te, H), "XGBoost")); print("xgb", round(time.time()-tt,1))
tt = time.time(); l = train_lstm(cfg, t, tr, va); rows.append(score_point(y, predict_lstm(l, te, sc)[..., 0], "LSTM+exog")); print("lstm", round(time.time()-tt,1))
print(pd.DataFrame(rows).round(4).to_string())
