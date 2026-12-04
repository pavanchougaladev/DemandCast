"""Inventory intelligence from probabilistic forecasts (newsvendor-style heuristics).
Assumes independent daily errors and normal sums; treat outputs as decision support, not ground truth."""
from math import erf, sqrt

import numpy as np

Z90 = 2.563


def _phi(x):
    return 0.5 * (1 + erf(x / sqrt(2)))


def inventory_plan(q_sales, stock, lead_time=3, service_z=1.645):
    """q_sales [H,3] (p10,p50,p90 daily demand), stock = units on hand now."""
    med = q_sales[:, 1]
    sig = np.maximum((q_sales[:, 2] - q_sales[:, 0]) / Z90, 1e-6)
    mu_l, sd_l = med[:lead_time].sum(), sqrt((sig[:lead_time] ** 2).sum())
    mu_h, sd_h = med.sum(), sqrt((sig ** 2).sum())
    cover = np.where(np.cumsum(med) > stock)[0]
    rop = mu_l + service_z * sd_l
    return dict(
        stock=float(stock), reorder_point=float(rop), order_up_to=float(mu_h + service_z * sd_h),
        recommended_order_qty=float(max(0.0, mu_h + service_z * sd_h - stock)),
        stockout_risk_lead_time=float(1 - _phi((stock - mu_l) / max(sd_l, 1e-6))),
        days_of_cover=int(cover[0]) if len(cover) else None,       # None = covered for the whole horizon
        action="REORDER NOW" if stock <= rop else "OK",
    )
