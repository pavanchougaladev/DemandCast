import numpy as np
import pandas as pd

from .metrics import coverage, mae, pinball, rmse, wmape


def score_point(y, yhat, name, task="sales"):
    H = y.shape[1]
    return dict(model=name, task=task, WMAPE=wmape(y, yhat), MAE=mae(y, yhat), RMSE=rmse(y, yhat),
                WMAPE_h1_7=wmape(y[:, :7], yhat[:, :7]), WMAPE_h8_plus=wmape(y[:, 7:], yhat[:, 7:]))


def score_tft(y_raw, q, quantiles):
    """y_raw [B,H,2], q [B,H,2,Q] original units."""
    rows = []
    for k, task in enumerate(["sales", "inventory"]):
        r = score_point(y_raw[..., k], q[..., k, len(quantiles) // 2], "TFT-MTL (ours)", task)
        r["pinball"] = pinball(y_raw[..., k], q[..., k, :], quantiles)
        r["coverage_80"] = coverage(y_raw[..., k], q[..., k, 0], q[..., k, -1])
        rows.append(r)
    return rows


def reduction_table(df, ours="TFT-MTL (ours)"):
    s = df[df.task == "sales"].set_index("model")["WMAPE"]
    classical = [m for m in s.index if m in ("Seasonal naive", "SARIMA")]
    return {
        "vs_seasonal_naive_pct": 100 * (1 - s[ours] / s["Seasonal naive"]),
        "vs_best_classical_pct": 100 * (1 - s[ours] / s[classical].min()),
        "vs_xgboost_pct": 100 * (1 - s[ours] / s["XGBoost"]),
        "vs_lstm_pct": 100 * (1 - s[ours] / s["LSTM+exog"]),
    }
