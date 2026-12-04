import numpy as np
import pandas as pd
import torch

from demandcast.data import generate, holiday_calendar
from demandcast.config import Config
from demandcast.features import prepare, make_windows
from demandcast.metrics import wmape, pinball, coverage
from demandcast.model import TFTMTL
from demandcast.train import to_batch, predict


def test_generator_deterministic_and_complete(tiny):
    cfg = tiny["cfg"]
    p2, _ = generate(cfg)
    pd.testing.assert_frame_equal(tiny["panel"], p2)
    assert tiny["panel"].groupby("sku_id").size().nunique() == 1
    assert tiny["panel"].isna().sum().sum() == 0
    assert (tiny["panel"].disruption > 0).any()


def test_holiday_calendar():
    f, d = holiday_calendar(pd.date_range("2024-12-24", periods=3))
    assert list(f) == [False, True, False] and d[0] == 1 and d[1] == 0


def test_windows_do_not_leak_across_splits(tiny):
    cfg, t = tiny["cfg"], tiny["t"]
    assert tiny["tr"]["d"].max() + cfg.horizon <= cfg.train_end
    assert tiny["va"]["d"].min() >= cfg.train_end and tiny["va"]["d"].max() + cfg.horizon <= cfg.val_end
    assert tiny["te"]["d"].min() >= cfg.val_end


def test_scalers_fit_on_train_only(tiny):
    cfg, t = tiny["cfg"], tiny["t"]
    tr_tgt = t.target[:, :cfg.train_end]
    assert abs(tr_tgt.mean()) < 1e-4 and abs(tr_tgt.std() - 1) < 1e-3


def test_graph_symmetric_with_self_loops(tiny):
    A = tiny["t"].adj
    assert (A == A.T).all() and (np.diag(A) == 1).all()


def test_forward_shape_and_no_future_target_leakage(tiny):
    m = tiny["model"].eval()
    b = to_batch(tiny["te"], np.arange(4))
    out = m(b)
    assert out.shape == (4, tiny["cfg"].horizon, 2, 3)
    b2 = {k: v.clone() for k, v in b.items()}
    b2["y"] = b2["y"] + 10
    assert torch.allclose(out, m(b2))


def test_predictions_sorted_nonnegative(tiny):
    q = predict(tiny["model"], tiny["te"], tiny["sc"])
    assert (np.diff(q, axis=-1) >= -1e-6).all() and (q >= 0).all()


def test_training_reduces_loss(tiny):
    h = tiny["hist"]
    assert h[-1]["train"] < h[0]["train"]


def test_metrics():
    assert wmape([10, 10], [8, 12]) == 0.2
    assert coverage([1, 5], [0, 0], [2, 2]) == 0.5
    assert pinball(np.array([1.0]), np.array([[1.0, 1.0, 1.0]]), (0.1, 0.5, 0.9)) == 0.0


def test_hier_attn_flag_changes_model_output(tiny):
    from dataclasses import replace
    cfg = replace(tiny["cfg"], hier_attn=False)
    torch.manual_seed(0); a = TFTMTL(tiny["cfg"], 6, 3, tiny["t"].adj).eval()
    torch.manual_seed(0); b = TFTMTL(cfg, 6, 3, tiny["t"].adj).eval()
    bt = to_batch(tiny["te"], np.arange(2))
    assert not torch.allclose(a(bt), b(bt))
