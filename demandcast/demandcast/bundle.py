import dataclasses

import torch

from .config import Config
from .model import TFTMTL


def save_bundle(path, model, cfg, scalers, adj, skus, meta=None):
    torch.save(dict(state=model.state_dict(), cfg=cfg.to_dict(), scalers=scalers, adj=adj,
                    skus=list(map(int, skus)), n_cats=int(model.cat_emb.num_embeddings), meta=meta or {}), path)


def load_bundle(path):
    b = torch.load(path, weights_only=False)      # trusted local artifact (contains numpy scalers)
    cfg = Config(**{**b["cfg"], "quantiles": tuple(b["cfg"]["quantiles"])})
    model = TFTMTL(cfg, len(b["skus"]), b["n_cats"], b["adj"])
    model.load_state_dict(b["state"])
    return model.eval(), cfg, b["scalers"], b["adj"], b["meta"]
