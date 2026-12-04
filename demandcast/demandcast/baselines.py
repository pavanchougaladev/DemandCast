"""Baselines from the spec's Basic/Intermediate levels: seasonal naive, SARIMA,
XGBoost (direct multi-horizon) and an LSTM with exogenous inputs."""
import warnings

import numpy as np
import torch
import torch.nn as nn

from .features import Tensors
from .train import to_batch


# ---------- seasonal naive ----------
def seasonal_naive(t: Tensors, w, H):
    S = t.extra["sales"]
    h = np.arange(H)[None]
    k = np.ceil((h + 1) / 7).astype(int)
    return S[w["sku"][:, None], w["d"][:, None] + h - 7 * k]


# ---------- SARIMA (fit once on train, filter forward at each origin) ----------
def sarima(t: Tensors, w, H, train_end):
    from statsmodels.tsa.statespace.sarimax import SARIMAX
    S = np.log1p(t.extra["sales"])
    out = np.zeros((len(w["sku"]), H))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for i in np.unique(w["sku"]):
            res = SARIMAX(S[i, :train_end], order=(1, 0, 1), seasonal_order=(1, 1, 1, 7),
                          enforce_stationarity=False, enforce_invertibility=False).fit(disp=False, maxiter=60)
            for r in np.where(w["sku"] == i)[0]:
                d = int(w["d"][r])
                out[r] = res.apply(S[i, :d], refit=False).forecast(H)
    return np.clip(np.expm1(out), 0, None)


# ---------- XGBoost, direct multi-horizon with horizon as a feature ----------
XGB_FEATURES = ["h", "lag1", "mean7", "mean14", "mean28", "seas_lag", "inv_last", "dow", "month", "price_ratio",
                "promo", "holiday", "dth", "neighbor_promo", "web_trend", "comp_price_ratio", "macro",
                "news_sent7", "news_disr3", "sku", "cat", "base_price"]


def xgb_features(t: Tensors, w, H):
    e = t.extra
    S = e["sales"]
    cs = np.concatenate([np.zeros((S.shape[0], 1)), np.cumsum(S, 1)], 1)
    n = len(w["sku"])
    ns, ds = np.repeat(w["sku"], H), np.repeat(w["d"], H)
    hs = np.tile(np.arange(H), n)
    tt = ds + hs
    k = np.ceil((hs + 1) / 7).astype(int)

    def mean(win):
        return (cs[ns, ds] - cs[ns, ds - win]) / win

    nsent = np.concatenate([np.zeros((S.shape[0], 1)), np.cumsum(e["news_sentiment"], 1)], 1)
    ndis = np.concatenate([np.zeros((S.shape[0], 1)), np.cumsum(e["news_disruption"], 1)], 1)
    cols = dict(
        h=hs, lag1=S[ns, ds - 1], mean7=mean(7), mean14=mean(14), mean28=mean(28), seas_lag=S[ns, tt - 7 * k],
        inv_last=e["inventory"][ns, ds - 1], dow=e["dow"][ns, tt], month=e["month"][ns, tt],
        price_ratio=e["price_ratio"][ns, tt], promo=e["promo"][ns, tt], holiday=e["holiday"][ns, tt],
        dth=e["dth"][ns, tt], neighbor_promo=e["neighbor_promo"][ns, tt],
        web_trend=e["web_trend"][ns, ds - 1], comp_price_ratio=e["comp_price_ratio"][ns, ds - 1],
        macro=e["macro"][ns, ds - 1], news_sent7=(nsent[ns, ds] - nsent[ns, ds - 7]) / 7,
        news_disr3=ndis[ns, ds] - ndis[ns, ds - 3], sku=ns, cat=t.static_cat[ns, 1], base_price=e["base_price"][ns],
    )
    X = np.stack([cols[c] for c in XGB_FEATURES], 1).astype(np.float32)
    y = np.log1p(S[ns, tt]).astype(np.float32)
    return X, y


def train_xgb(t, train_w, H, seed=42, **kw):
    from xgboost import XGBRegressor
    X, y = xgb_features(t, train_w, H)
    params = dict(n_estimators=300, max_depth=6, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8,
                  tree_method="hist", random_state=seed, n_jobs=1)
    params.update(kw)
    return XGBRegressor(**params).fit(X, y)


def predict_xgb(model, t, w, H):
    X, _ = xgb_features(t, w, H)
    return np.clip(np.expm1(model.predict(X)), 0, None).reshape(-1, H)


# ---------- LSTM with exogenous variables (point forecast, both targets) ----------
class LSTMBaseline(nn.Module):
    def __init__(self, cfg, n_skus, kr, orr, hidden=64):
        super().__init__()
        self.H = cfg.horizon
        self.sku = nn.Embedding(n_skus, 8)
        self.lstm = nn.LSTM(kr + orr + 2 + 7, hidden, batch_first=True)
        self.mlp = nn.Sequential(nn.Linear(hidden + 8 + cfg.horizon * (kr + 7), 128), nn.ReLU(),
                                 nn.Linear(128, cfg.horizon * 2))

    def forward(self, b):
        oh = lambda c: torch.nn.functional.one_hot(c[..., 0], 7).float()
        enc = torch.cat([b["enc_kr"], b["enc_obs"], b["enc_y"], oh(b["enc_kc"])], -1)
        _, (h, _) = self.lstm(enc)
        dec = torch.cat([b["dec_kr"], oh(b["dec_kc"])], -1).flatten(1)
        return self.mlp(torch.cat([h[-1], self.sku(b["sku"]), dec], -1)).view(-1, self.H, 2)


def train_lstm(cfg, t, train_w, val_w, epochs=12):
    torch.manual_seed(cfg.seed)
    m = LSTMBaseline(cfg, len(t.skus), t.known_real.shape[-1], t.obs_real.shape[-1])
    opt = torch.optim.AdamW(m.parameters(), lr=2e-3)
    n, best, best_state = len(train_w["sku"]), 1e9, None
    for _ in range(epochs):
        m.train()
        perm = np.random.RandomState(cfg.seed).permutation(n)
        for i in range(0, n, cfg.batch_size):
            b = to_batch(train_w, perm[i:i + cfg.batch_size])
            loss = nn.functional.mse_loss(m(b), b["y"])
            opt.zero_grad(); loss.backward(); opt.step()
        m.eval()
        with torch.no_grad():
            vb = to_batch(val_w, np.arange(len(val_w["sku"])))
            v = nn.functional.mse_loss(m(vb), vb["y"]).item()
        if v < best:
            best, best_state = v, {k: x.clone() for k, x in m.state_dict().items()}
    m.load_state_dict(best_state)
    return m.eval()


def predict_lstm(m, w, scalers):
    with torch.no_grad():
        p = m(to_batch(w, np.arange(len(w["sku"])))).numpy()
    mu = scalers.tgt_mu[w["sku"]][:, None, :]
    sd = scalers.tgt_sd[w["sku"]][:, None, :]
    return np.clip(np.expm1(p * sd + mu), 0, None)      # [B,H,2]
