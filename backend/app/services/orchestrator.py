"""Forecast orchestration: fuse tabular, TFT, graph, text and risk signals.

All adjustments are bounded and returned with their own attribution field. The
final point forecast is a transparent weighted ensemble, never a black box.
"""
from __future__ import annotations

from ..models.direct_forecaster import latest_feature_row
from ..services.inventory_policy import recommend_replenishment

ENSEMBLE_WEIGHTS = {"baseline": 0.55, "temporal": 0.30, "gnn": 0.15}


def _clip(value, low, high):
    return float(max(low, min(high, value)))


class DemandOrchestrator:
    def __init__(self, forecaster, graph_agent, anomaly_agent, market_agent,
                 data, temporal_agent=None, graph_forecaster=None,
                 signal_store=None):
        self.forecaster = forecaster
        self.graph = graph_agent
        self.anomaly = anomaly_agent
        self.market = market_agent
        self.data = data
        self.temporal = temporal_agent
        self.graph_forecaster = graph_forecaster
        self.signal_store = signal_store

    # ---------------------------------------------------------------- signals
    def _signal_context(self, sku_id, category, text=None):
        stored = (self.signal_store.aggregate(sku_id=sku_id, category=category)
                  if self.signal_store is not None else None)
        if text:
            live = self.market.analyze(text)
            live["documents"] = 1
        else:
            live = None
        stored = (stored if stored and stored.get("documents", 0) > 0 else None)
        candidates = [item for item in (stored, live)
                      if item and item.get("documents", 0) > 0]
        if not candidates:
            return {"documents": 0, "sentiment_score": 0.0,
                    "disruption_probability": 0.0, "demand_impact": 0.0,
                    "confidence": 0.0, "signals": [], "source": "none",
                    "applied_multiplier_pct": 0.0}
        if stored and live:
            source = "aggregated"
        elif live:
            source = live.get("source", "local")
        else:
            source = stored.get("source", "none")
        total_weight = sum(max(0.05, item.get("confidence", 0.0))
                           for item in candidates)
        merged = {
            "documents": sum(int(item.get("documents", 0)) for item in candidates),
            "sentiment_score": sum(
                item.get("sentiment_score", item.get("score", 0.0))
                * max(0.05, item.get("confidence", 0.0))
                for item in candidates) / total_weight,
            "disruption_probability": sum(
                item.get("disruption_probability", 0.0)
                * max(0.05, item.get("confidence", 0.0))
                for item in candidates) / total_weight,
            "demand_impact": sum(
                item.get("demand_impact", 0.0)
                * max(0.05, item.get("confidence", 0.0))
                for item in candidates) / total_weight,
            "confidence": sum(item.get("confidence", 0.0)
                              for item in candidates) / len(candidates),
            "signals": sorted({signal for item in candidates
                               for signal in item.get("signals", [])})[:12],
            "source": source,
        }
        # Bounded: at most +/-12% even for very confident extreme text.
        impact = (0.10 * merged["demand_impact"]
                  + 0.04 * merged["sentiment_score"]) * merged["confidence"]
        merged["applied_multiplier_pct"] = round(
            _clip(impact, -0.12, 0.12) * 100, 2)
        for key in ("sentiment_score", "disruption_probability", "demand_impact"):
            merged[key] = round(merged[key], 4)
        merged["confidence"] = round(merged["confidence"], 4)
        return merged

    # --------------------------------------------------------------- forecast
    def forecast(self, sku_id, store_id, horizons, text=None):
        row = latest_feature_row(self.data, sku_id, store_id)
        baseline = self.forecaster.predict(row, horizons)
        hist = self.data[(self.data.sku_id == sku_id)
                         & (self.data.store_id == store_id)].sort_values("date")
        latest = hist.iloc[-1]
        category = getattr(latest, "category", None)
        average = float(hist.sales.tail(28).mean())
        recent = {
            str(key): float(value) for key, value in
            (self.data.sort_values("date").groupby("sku_id").tail(7)
             .groupby("sku_id").sales.mean().to_dict().items())}

        temporal = (self.temporal.predict(hist)
                    if self.temporal is not None and self.temporal.available
                    else None)
        temporal_map = {int(item["horizon_days"]): item
                        for item in (temporal or [])}

        gnn_payload = (self.graph_forecaster.forecast(sku_id, self.data)
                       if self.graph_forecaster is not None
                       and self.graph_forecaster.available else None)
        gnn_map = ({int(item["horizon_days"]): float(item["demand_units"])
                    for item in (gnn_payload or {}).get("horizons", [])})
        # GNN is trained on SKU demand summed across stores; convert to the
        # requested store using its recent share of that SKU's total demand.
        store_recent = float(hist.sales.tail(7).mean())
        sku_store_recent = (
            self.data[self.data.sku_id == sku_id]
            .sort_values("date").groupby("store_id").tail(7)
            .groupby("store_id").sales.mean())
        sku_recent_total = float(sku_store_recent.sum())
        store_share = _clip(store_recent / max(sku_recent_total, 1e-6), 0.0, 1.0)

        signal = self._signal_context(sku_id, category, text)
        risk = (self.anomaly.disruption_risk(self.data, sku_id, store_id)
                if self.anomaly is not None else
                {"score": 0.0, "level": "low", "drivers": []})
        # Text disruption probability and numeric anomalies share one risk view.
        combined_risk_score = max(
            float(risk.get("score", 0.0)),
            float(signal.get("disruption_probability", 0.0)) * 100.0)
        risk_level = ("critical" if combined_risk_score >= 70 else
                      "high" if combined_risk_score >= 50 else
                      "medium" if combined_risk_score >= 30 else "low")

        forecasts = []
        sentiment_multiplier = 1.0 + signal["applied_multiplier_pct"] / 100.0
        for horizon, prediction in baseline.items():
            horizon = int(horizon)
            baseline_demand = max(0.0, float(prediction["demand"]))
            graph_value, graph_adjustment = self.graph.adjust_signal(
                sku_id, baseline_demand, recent)
            temporal_item = temporal_map.get(horizon)
            temporal_p50 = (float(temporal_item["demand_p50"])
                            if temporal_item else None)
            gnn_value = (gnn_map.get(horizon, 0.0) * store_share
                         if gnn_map else None)

            components = {"baseline": graph_value}
            weights = {"baseline": ENSEMBLE_WEIGHTS["baseline"]}
            if temporal_p50 is not None:
                components["temporal"] = temporal_p50
                weights["temporal"] = ENSEMBLE_WEIGHTS["temporal"]
            if gnn_value is not None:
                components["gnn"] = max(0.0, gnn_value)
                weights["gnn"] = ENSEMBLE_WEIGHTS["gnn"]
            total_weight = sum(weights.values())
            ensemble = sum(components[name] * weight
                           for name, weight in weights.items()) / total_weight
            final_units = max(0.0, ensemble * sentiment_multiplier)

            if temporal_item:
                p10 = max(0.0, float(temporal_item["demand_p10"])
                          * sentiment_multiplier)
                p90 = max(0.0, float(temporal_item["demand_p90"])
                          * sentiment_multiplier)
                inventory_estimate = float(temporal_item["inventory_p50"])
            else:
                p10 = max(0.0, final_units * 0.8)
                p90 = final_units * 1.2
                inventory_estimate = prediction.get("inventory")

            forecasts.append({
                "horizon_days": horizon,
                "demand_units": round(final_units, 2),
                "baseline_units": round(baseline_demand, 2),
                "graph_adjusted_units": round(graph_value, 2),
                "graph_adjustment_pct": round(graph_adjustment * 100, 2),
                "temporal_p50_units": (round(temporal_p50, 2)
                                       if temporal_p50 is not None else None),
                "gnn_units": (round(gnn_value, 2)
                              if gnn_value is not None else None),
                "baseline_model_horizon": int(
                    prediction.get("model_horizon", horizon)),
                "ensemble_units": round(ensemble, 2),
                "sentiment_adjustment_pct": signal["applied_multiplier_pct"],
                "demand_p10": round(p10, 2),
                "demand_p90": round(p90, 2),
                "inventory_estimate": (round(inventory_estimate, 2)
                                       if inventory_estimate is not None else None),
                "disruption_risk": risk_level,
            })

        # Horizon models predict demand *on* the horizon day. For the policy,
        # use the horizon closest to the supplier lead time as the daily-rate
        # estimate, then convert it to lead-time demand.
        lead_time_days = int(latest.lead_time_days)
        primary = min(forecasts,
                      key=lambda item: abs(item["horizon_days"] - lead_time_days))
        lead_time_demand = primary["demand_units"] * lead_time_days
        inventory = recommend_replenishment(
            average, lead_time_demand, float(latest.inventory), lead_time_days)

        attention = (self.temporal.explain(hist)
                     if self.temporal is not None and self.temporal.available
                     else None)
        gnn_neighbors = (self.graph_forecaster.neighbor_attention(sku_id)
                         if self.graph_forecaster is not None
                         and self.graph_forecaster.available else [])

        return {
            "sku_id": sku_id,
            "store_id": store_id,
            "category": category,
            "as_of": str(latest.date.date()),
            "current_inventory": int(latest.inventory),
            "temporal_model_available": bool(
                self.temporal and self.temporal.available),
            "temporal_model_status": getattr(self.temporal, "reason", None),
            "gnn_model_available": bool(
                self.graph_forecaster and self.graph_forecaster.available),
            "gnn_model_status": getattr(self.graph_forecaster, "reason", None),
            "temporal_quantile_forecasts": temporal,
            "temporal_attention_explanation": attention,
            "avg_daily_sales_28d": round(average, 2),
            "forecasts": forecasts,
            "inventory_recommendation": inventory,
            "related_products": self.graph.related(sku_id),
            "graph_neighbors": self.graph.neighbors(sku_id),
            "gnn_neighbor_attention": gnn_neighbors,
            "market_signals": signal,
            "disruption_risk": {
                "score": round(combined_risk_score, 1),
                "level": risk_level,
                "numeric_anomaly_score": risk.get("score", 0.0),
                "drivers": risk.get("drivers", []),
                "latest_anomaly": risk.get("latest_anomaly"),
                "recent_anomaly_count": risk.get("recent_anomaly_count", 0),
            },
            "ensemble_policy": {
                "weights": ENSEMBLE_WEIGHTS,
                "sentiment_cap_pct": 12,
                "graph_cap_pct": 10,
                "note": ("Graph and text signals are bounded and advisory. "
                         "They must not auto-place purchase orders."),
            },
        }
