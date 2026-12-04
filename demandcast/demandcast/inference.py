import numpy as np

from .bundle import load_bundle
from .data import load_panel_csv
from .features import make_windows, prepare
from .inventory import inventory_plan
from .train import predict


def subset(w, rows):
    return {k: np.asarray(v)[rows] for k, v in w.items()}


class Forecaster:
    def __init__(self, bundle_path, panel_csv):
        self.model, self.cfg, self.scalers, self.adj, self.meta = load_bundle(bundle_path)
        self.t, _ = prepare(load_panel_csv(panel_csv), self.cfg, self.scalers, self.adj)

    @property
    def last_origin(self):
        return len(self.t.dates) - self.cfg.horizon

    def _window(self, sku, d):
        L, H, T = self.cfg.encoder_len, self.cfg.horizon, len(self.t.dates)
        if not (L <= d <= T - H):
            raise ValueError(f"as_of index must be within [{L}, {T - H}]")
        i = int(np.where(self.t.skus == sku)[0][0])
        w = make_windows(self.t, self.cfg, d, d + H, 1)
        return subset(w, [i])

    def forecast(self, sku, as_of=None):
        d = self.last_origin if as_of is None else int(as_of)
        w = self._window(sku, d)
        q = predict(self.model, w, self.scalers)[0]                     # [H,2,3]
        H = self.cfg.horizon
        stock = float(self.t.extra["inventory"][w["sku"][0], d - 1])
        return dict(
            sku=int(sku), as_of_index=d, origin_date=str(self.t.dates[d - 1].date()),
            dates=[str(x.date()) for x in self.t.dates[d:d + H]],
            sales=dict(p10=q[:, 0, 0].tolist(), p50=q[:, 0, 1].tolist(), p90=q[:, 0, 2].tolist()),
            inventory=dict(p10=q[:, 1, 0].tolist(), p50=q[:, 1, 1].tolist(), p90=q[:, 1, 2].tolist()),
            actual_sales=w["y_raw"][0, :, 0].tolist(),
            inventory_plan=inventory_plan(q[:, 0, :], stock, self.cfg.lead_time, self.cfg.service_z),
        )
