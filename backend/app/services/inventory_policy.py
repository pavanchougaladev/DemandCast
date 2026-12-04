import math

def recommend_replenishment(avg_daily_demand, forecast_demand, current_inventory,
                            lead_time_days=7, service_factor=1.65, pack_size=1,
                            safety_days=3):
    """Simple reorder-point policy; all quantities are non-negative integers."""
    avg_daily_demand = max(0.0, float(avg_daily_demand))
    lead = max(1, int(lead_time_days))
    safety_stock = service_factor * math.sqrt(max(avg_daily_demand, 0.1) * (lead + safety_days))
    reorder_point = avg_daily_demand * lead + safety_stock
    target_stock = max(reorder_point, float(forecast_demand) + safety_stock)
    raw_order = max(0.0, target_stock - max(0.0, float(current_inventory)))
    order_qty = int(math.ceil(raw_order / max(1, int(pack_size))) * max(1, int(pack_size)))
    return {"reorder_point": round(reorder_point, 2),
            "safety_stock": round(safety_stock, 2),
            "recommended_order_qty": order_qty,
            "stockout_risk": "high" if current_inventory < reorder_point * 0.5 else
                             "medium" if current_inventory < reorder_point else "low"}
