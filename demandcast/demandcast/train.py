import copy
import time

import numpy as np
import torch

from .features import Scalers
from .model import TFTMTL

KEYS_F = ["enc_kr", "enc_obs", "enc_y", "dec_kr", "y", "static_real"]
KEYS_L = ["sku", "enc_kc", "dec_kc", "static_cat"]


def to_batch(w, idx):
    b = {k: torch.as_tensor(np.asarray(w[k][idx]), dtype=torch.float32) for k in KEYS_F}
    b.update({k: torch.as_tensor(np.asarray(w[k][idx]), dtype=torch.long) for k in KEYS_L})
    return b


def _eval_loss(model, w, bs=256):
    model.eval()
    tot, n = 0.0, len(w["sku"])
    with torch.no_grad():
        for i in range(0, n, bs):
            idx = np.arange(i, min(n, i + bs))
            b = to_batch(w, idx)
            # unweighted pinball (sum over tasks): the uncertainty-weighted training loss contains learnable
            # log-variance terms that drift as the model fits, so it is a poor early-stopping signal
            tot += model.loss(model(b), b["y"])[1].sum().item() * len(idx)
    return tot / n


def train_tft(cfg, n_skus, n_cats, adj, train_w, val_w, verbose=True):
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    model = TFTMTL(cfg, n_skus, n_cats, adj)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(cfg.epochs, 1))
    best, best_state, bad, hist = float("inf"), None, 0, []
    n = len(train_w["sku"])
    for ep in range(cfg.epochs):
        t0 = time.time()
        model.train()
        perm = np.random.permutation(n)
        run = 0.0
        for i in range(0, n, cfg.batch_size):
            b = to_batch(train_w, perm[i:i + cfg.batch_size])
            loss, _ = model.loss(model(b), b["y"])
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            run += loss.item() * len(b["sku"])
        sched.step()
        val = _eval_loss(model, val_w)
        hist.append(dict(epoch=ep + 1, train=run / n, val=val))
        if verbose:
            print(f"epoch {ep + 1:2d}  train {run / n:.4f}  val {val:.4f}  ({time.time() - t0:.1f}s)", flush=True)
        if val < best - 1e-4:
            best, best_state, bad = val, copy.deepcopy(model.state_dict()), 0
        else:
            bad += 1
            if bad >= cfg.patience:
                break
    model.load_state_dict(best_state)
    model.eval()
    return model, hist


def predict(model, w, scalers: Scalers, bs=256):
    """Returns quantile forecasts in ORIGINAL units, sorted over quantiles: [B,H,2,Q]."""
    model.eval()
    outs, n = [], len(w["sku"])
    with torch.no_grad():
        for i in range(0, n, bs):
            b = to_batch(w, np.arange(i, min(n, i + bs)))
            outs.append(model(b).numpy())
    p = np.concatenate(outs)
    p = np.sort(p, -1)
    mu = scalers.tgt_mu[w["sku"]][:, None, :, None]
    sd = scalers.tgt_sd[w["sku"]][:, None, :, None]
    return np.clip(np.expm1(p * sd + mu), 0, None)
