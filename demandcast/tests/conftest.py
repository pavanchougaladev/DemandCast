import os, sys
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
from demandcast.config import Config
from demandcast.data import generate
from demandcast.features import prepare, split_windows
from demandcast.train import train_tft


@pytest.fixture(scope="session")
def tiny():
    cfg = Config(n_skus=6, n_days=300, train_end=190, val_end=230, epochs=2, hidden=16, patience=2)
    panel, news = generate(cfg)
    t, sc = prepare(panel, cfg)
    tr, va, te = split_windows(t, cfg)
    model, hist = train_tft(cfg, 6, 3, t.adj, tr, va, verbose=False)
    return dict(cfg=cfg, panel=panel, news=news, t=t, sc=sc, tr=tr, va=va, te=te, model=model, hist=hist)
