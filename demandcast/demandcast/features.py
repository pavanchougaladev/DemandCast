"""Panel -> model tensors. Includes the product-relationship graph and
graph-aware features (neighbour promotions) used by the SOTA model."""
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .config import Config

KNOWN_REAL = ["price_ratio", "promo", "holiday", "dth", "is_weekend", "neighbor_promo", "doy_sin", "doy_cos"]
KNOWN_CAT = ["dow", "month", "woy"]
KNOWN_CAT_CARD = [7, 13, 54]
OBS_REAL = ["web_trend", "comp_price_ratio", "macro", "news_sentiment", "news_disruption"]
TARGETS = ["sales", "inventory"]


@dataclass
class Scalers:
    real_mu: np.ndarray            # for KNOWN_REAL + OBS_REAL (+ static)
    real_sd: np.ndarray
    tgt_mu: np.ndarray             # [N, 2] mean of log1p(target) per SKU
    tgt_sd: np.ndarray
    cols: list = field(default_factory=list)


@dataclass
class Tensors:
    skus: np.ndarray
    dates: pd.DatetimeIndex
    known_real: np.ndarray         # [N,T,Kr]
    known_cat: np.ndarray          # [N,T,3] int
    obs_real: np.ndarray           # [N,T,Or]
    target: np.ndarray             # [N,T,2] scaled log1p
    raw_target: np.ndarray         # [N,T,2] original units
    static_cat: np.ndarray         # [N,2] int (sku, category)
    static_real: np.ndarray        # [N,1]
    adj: np.ndarray                # [N,N] 0/1 with self loops
    extra: dict = field(default_factory=dict)   # raw arrays for baselines / anomaly eval


def add_calendar(df):
    d = df["date"]
    df["dow"] = d.dt.day_of_week
    df["month"] = d.dt.month
    df["woy"] = d.dt.isocalendar().week.astype(int).clip(1, 53)
    doy = d.dt.day_of_year
    df["doy_sin"] = np.sin(2 * np.pi * doy / 365.25)
    df["doy_cos"] = np.cos(2 * np.pi * doy / 365.25)
    df["is_weekend"] = (df["dow"] >= 5).astype(float)
    df["price_ratio"] = df["price"] / df["base_price"]
    df["comp_price_ratio"] = df["comp_price"] / df["base_price"]
    df["dth"] = df["days_to_holiday"] / 14.0
    return df


def product_graph(sales, cat, train_end, top_k=2):
    """Adjacency from category membership + top-k demand correlation (train period only)."""
    N = sales.shape[1]
    x = np.log1p(sales[:train_end])
    t = np.arange(train_end)
    resid = x.copy()
    for d in range(7):                       # remove weekly profile so correlation reflects co-movement
        m = (t % 7) == d
        resid[m] -= resid[m].mean(0)
    corr = np.corrcoef(resid.T)
    np.fill_diagonal(corr, -np.inf)
    adj = (cat[:, None] == cat[None, :]).astype(float)
    for i in range(N):
        for j in np.argsort(-corr[i])[:top_k]:
            adj[i, j] = adj[j, i] = 1.0
    np.fill_diagonal(adj, 1.0)
    return adj


def prepare(df, cfg: Config, scalers: Scalers = None, adj: np.ndarray = None):
    """df: complete panel. Fits scalers/graph on the train period unless supplied."""
    df = add_calendar(df.sort_values(["sku_id", "date"]).copy())
    skus = np.sort(df.sku_id.unique())
    N = len(skus)
    T = df.groupby("sku_id").size().iloc[0]
    dates = pd.DatetimeIndex(df[df.sku_id == skus[0]]["date"])

    def mat(col):
        return df.pivot(index="date", columns="sku_id", values=col).loc[dates, skus].values  # [T,N]

    sales, inv, promo = mat("sales"), mat("inventory"), mat("promo")
    cat = df.groupby("sku_id")["cat_id"].first().loc[skus].values
    if adj is None:
        adj = product_graph(sales, cat, cfg.train_end)
    off = adj - np.eye(N)
    off = off / np.maximum(off.sum(1, keepdims=True), 1)
    npm = promo @ off.T                                                # [T,N]
    df = df.set_index(["date", "sku_id"])
    df["neighbor_promo"] = pd.DataFrame(npm, index=dates, columns=skus).stack().reindex(df.index).values
    df = df.reset_index()

    def stack(cols):
        return np.stack([mat(c) for c in cols], -1)                    # [T,N,F]

    kr = stack(KNOWN_REAL).transpose(1, 0, 2)
    ob = stack(OBS_REAL).transpose(1, 0, 2)
    kc = stack(KNOWN_CAT).transpose(1, 0, 2).astype(np.int64)
    raw = np.stack([sales, inv], -1).transpose(1, 0, 2)                # [N,T,2]
    bp = df.groupby("sku_id")["base_price"].first().loc[skus].values
    static_real = np.log(bp)[:, None]

    if scalers is None:
        tr = slice(0, cfg.train_end)
        real = np.concatenate([kr[:, tr].reshape(-1, kr.shape[-1]), ], 1)
        mu_k, sd_k = real.mean(0), real.std(0) + 1e-6
        o = ob[:, tr].reshape(-1, ob.shape[-1])
        mu_o, sd_o = o.mean(0), o.std(0) + 1e-6
        lg = np.log1p(raw[:, tr])
        scalers = Scalers(np.concatenate([mu_k, mu_o, static_real.mean(0)]),
                          np.concatenate([sd_k, sd_o, static_real.std(0) + 1e-6]),
                          lg.mean(1), lg.std(1) + 1e-6, KNOWN_REAL + OBS_REAL + ["static"])
    nk, no = kr.shape[-1], ob.shape[-1]
    kr_s = (kr - scalers.real_mu[:nk]) / scalers.real_sd[:nk]
    ob_s = (ob - scalers.real_mu[nk:nk + no]) / scalers.real_sd[nk:nk + no]
    sr_s = (static_real - scalers.real_mu[-1:]) / scalers.real_sd[-1:]
    tgt = (np.log1p(raw) - scalers.tgt_mu[:, None, :]) / scalers.tgt_sd[:, None, :]

    extra = dict(
        sales=raw[..., 0], inventory=raw[..., 1], disruption=mat("disruption").T.astype(int),
        stockout=mat("stockout").T, promo=promo.T, price_ratio=mat("price_ratio").T,
        holiday=mat("holiday").T, dth=mat("dth").T, neighbor_promo=npm.T,
        web_trend=mat("web_trend").T, comp_price_ratio=mat("comp_price_ratio").T,
        macro=mat("macro").T, news_sentiment=mat("news_sentiment").T,
        news_disruption=mat("news_disruption").T, dow=mat("dow").T.astype(int),
        month=mat("month").T.astype(int), base_price=bp,
    )
    t = Tensors(skus, dates, kr_s.astype(np.float32), kc, ob_s.astype(np.float32), tgt.astype(np.float32),
                raw.astype(np.float32), np.stack([np.arange(N), cat], 1).astype(np.int64),
                sr_s.astype(np.float32), adj.astype(np.float32), extra)
    return t, scalers


def make_windows(t: Tensors, cfg: Config, d_lo, d_hi, stride):
    """Decoder start d in [max(d_lo, L), d_hi - H], every `stride` days, for every SKU."""
    L, H = cfg.encoder_len, cfg.horizon
    ds = np.arange(max(d_lo, L), d_hi - H + 1, stride)
    N = len(t.skus)
    sk = np.repeat(np.arange(N), len(ds))
    dd = np.tile(ds, N)
    enc = dd[:, None] + np.arange(-L, 0)[None]
    dec = dd[:, None] + np.arange(H)[None]

    def g(a, idx):
        return a[sk[:, None], idx]

    return dict(
        sku=sk, d=dd,
        enc_kr=g(t.known_real, enc), enc_kc=g(t.known_cat, enc), enc_obs=g(t.obs_real, enc), enc_y=g(t.target, enc),
        dec_kr=g(t.known_real, dec), dec_kc=g(t.known_cat, dec), y=g(t.target, dec), y_raw=g(t.raw_target, dec),
        static_cat=t.static_cat[sk], static_real=t.static_real[sk],
    )


def split_windows(t, cfg):
    tr = make_windows(t, cfg, 0, cfg.train_end, cfg.stride)
    va = make_windows(t, cfg, cfg.train_end, cfg.val_end, cfg.stride)
    te = make_windows(t, cfg, cfg.val_end, len(t.dates), cfg.horizon)   # non-overlapping blocks
    return tr, va, te
