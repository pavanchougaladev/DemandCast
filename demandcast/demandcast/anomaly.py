"""Supply-chain disruption detection from forecast residuals.
Rule layer: sustained |z| of realised vs forecast distribution (sales) or inventory far below forecast.
ML layer: Isolation Forest fitted on residuals from a normal validation period."""
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest

Z90 = 2.563     # (q90 - q10) / (2 * 1.2816)


def forecast_frame(q, w, t):
    """q [B,H,2,3] original units -> long frame with residual z-scores."""
    B, H = q.shape[:2]
    sk, d = np.repeat(w["sku"], H), np.repeat(w["d"], H)
    h = np.tile(np.arange(H), B)
    df = pd.DataFrame(dict(sku=sk, date=t.dates[d + h], h=h))
    for k, name in enumerate(["sales", "inv"]):
        y = w["y_raw"][..., k].reshape(-1)
        lo, med, hi = (q[..., k, i].reshape(-1) for i in range(3))
        sig = np.maximum((hi - lo) / Z90, 0.05 * np.maximum(med, 1.0))
        df[f"y_{name}"], df[f"{name}_p10"], df[f"{name}_p50"], df[f"{name}_p90"] = y, lo, med, hi
        df[f"z_{name}"] = (y - med) / sig
    df["truth"] = (t.extra["disruption"][sk, d + h] > 0).astype(int)
    return df.sort_values(["sku", "date"]).reset_index(drop=True)


def _sustained(cond, sku, min_run=2):
    c = pd.Series(cond.astype(int))
    r = c.groupby(sku).transform(lambda s: s.rolling(min_run, min_periods=1).sum().shift(-(min_run - 1)).fillna(0))
    prev = c.groupby(sku).transform(lambda s: s.rolling(min_run, min_periods=1).sum())
    return ((r >= min_run) | (prev >= min_run)) & (c == 1)


def fit_detector(val_df, contamination=0.03, seed=0):
    return IsolationForest(n_estimators=200, contamination=contamination, random_state=seed).fit(
        val_df[["z_sales", "z_inv"]].values)


def detect(df, iso=None, z=3.0):
    out = df.copy()
    cond = ((out.z_sales.abs() > z) | (out.z_inv < -z)).values
    rule = _sustained(cond, out.sku.values).values
    flag = rule.copy()
    if iso is not None:
        soft = ((out.z_sales.abs() > z - 1) | (out.z_inv < -(z - 1))).values
        flag |= (iso.predict(out[["z_sales", "z_inv"]].values) == -1) & soft
    out["flag"] = flag
    out["type"] = np.where(~flag, "", np.where(out.z_inv < -z + 1, "supply", "demand"))
    return out


def score(df):
    y, p = df.truth.values, df.flag.values
    tp, fp, fn = int((y & p).sum()), int((~y.astype(bool) & p).sum()), int((y.astype(bool) & ~p).sum())
    prec, rec = tp / max(tp + fp, 1), tp / max(tp + fn, 1)
    return dict(precision=prec, recall=rec, f1=2 * prec * rec / max(prec + rec, 1e-9), tp=tp, fp=fp, fn=fn,
                base_rate=float(y.mean()))
