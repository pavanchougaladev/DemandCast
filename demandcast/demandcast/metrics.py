import numpy as np


def wmape(y, yhat):
    y, yhat = np.asarray(y, float), np.asarray(yhat, float)
    return float(np.abs(y - yhat).sum() / max(np.abs(y).sum(), 1e-9))


def mae(y, yhat):
    return float(np.abs(np.asarray(y) - np.asarray(yhat)).mean())


def rmse(y, yhat):
    return float(np.sqrt(((np.asarray(y) - np.asarray(yhat)) ** 2).mean()))


def pinball(y, q_pred, quantiles):
    """y [...], q_pred [..., Q]"""
    y = np.asarray(y)[..., None]
    q = np.asarray(quantiles)
    e = y - q_pred
    return float(np.maximum(q * e, (q - 1) * e).mean())


def coverage(y, lo, hi):
    y = np.asarray(y)
    return float(((y >= lo) & (y <= hi)).mean())
