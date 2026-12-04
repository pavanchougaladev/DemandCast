"""Interpretability: SHAP for the tree model, native VSN / attention weights and
model-agnostic permutation importance for TFT-MTL."""
import numpy as np
import pandas as pd

from .baselines import XGB_FEATURES, xgb_features
from .features import KNOWN_CAT, KNOWN_REAL, OBS_REAL
from .metrics import wmape
from .train import predict, to_batch


def xgb_shap(model, t, w, H, max_rows=2000, seed=0):
    import shap
    X, _ = xgb_features(t, w, H)
    rng = np.random.default_rng(seed)
    Xs = X[rng.choice(len(X), min(max_rows, len(X)), replace=False)]
    sv = shap.TreeExplainer(model).shap_values(Xs)
    imp = pd.Series(np.abs(sv).mean(0), index=XGB_FEATURES).sort_values(ascending=False)
    return imp, sv, Xs


def tft_vsn_importance(model, w, bs=256):
    """Mean variable-selection weights (static / encoder / decoder) over the windows."""
    import torch
    acc = {"static": [], "encoder": [], "decoder": []}
    loc, glo = [], []
    with torch.no_grad():
        for i in range(0, len(w["sku"]), bs):
            _, info = model(to_batch(w, np.arange(i, min(len(w["sku"]), i + bs))), return_info=True)
            acc["static"].append(info["static_w"].mean(0).numpy())
            acc["encoder"].append(info["enc_w"].mean((0, 1)).numpy())
            acc["decoder"].append(info["dec_w"].mean((0, 1)).numpy())
            loc.append(info["attn_local"].mean(0).numpy())
            glo.append(info["attn_global"].mean(0).numpy())
    names = {"static": model.static_names, "encoder": model.enc_names, "decoder": model.dec_names}
    out = {k: pd.Series(np.mean(v, 0), index=names[k]).sort_values(ascending=False) for k, v in acc.items()}
    # attention from decoder positions back to encoder lags (local, daily)
    A = np.mean(loc, 0)
    L, T = model.L, model.L + model.H
    lag = np.zeros(8)
    for i in range(L, T):
        for g in range(8):
            lag[g] += A[i, i - g]
    out["local_attention_by_lag"] = pd.Series(lag / (T - L), index=[f"lag_{g}" for g in range(8)])
    out["global_weekly_attention"] = pd.DataFrame(np.mean(glo, 0))
    return out


GROUPS = {
    "price": dict(kr=[0]), "promotions": dict(kr=[1, 5]), "holidays": dict(kr=[2, 3]),
    "calendar": dict(kr=[4, 6, 7], kc=True), "web_search_trend": dict(obs=[0]),
    "competitor_price": dict(obs=[1]), "macro": dict(obs=[2]), "news_text": dict(obs=[3, 4]),
    "sales_inventory_history": dict(y=True),
}


def tft_permutation_importance(model, w, scalers, seed=0):
    """Increase in sales WMAPE when a feature group is shuffled across windows."""
    rng = np.random.default_rng(seed)
    base = wmape(w["y_raw"][..., 0], predict(model, w, scalers)[..., 0, 1])
    rows = []
    for name, spec in GROUPS.items():
        w2 = {k: np.array(v, copy=True) for k, v in w.items()}
        perm = rng.permutation(len(w["sku"]))
        for c in spec.get("kr", []):
            w2["enc_kr"][..., c] = w["enc_kr"][perm][..., c]
            w2["dec_kr"][..., c] = w["dec_kr"][perm][..., c]
        if spec.get("kc"):
            w2["enc_kc"], w2["dec_kc"] = w["enc_kc"][perm], w["dec_kc"][perm]
        for c in spec.get("obs", []):
            w2["enc_obs"][..., c] = w["enc_obs"][perm][..., c]
        if spec.get("y"):
            w2["enc_y"] = w["enc_y"][perm]
        s = wmape(w["y_raw"][..., 0], predict(model, w2, scalers)[..., 0, 1])
        rows.append((name, s - base))
    return pd.DataFrame(rows, columns=["feature_group", "delta_wmape"]).sort_values("delta_wmape", ascending=False), base
