"""Supply-chain resilience simulator and digital-twin helpers.

This is deliberately dependency-light: graph search, Monte Carlo and
criticality are implemented in plain Python/NumPy so the base install does
not need NetworkX.  The model is an advisory what-if simulator, not a
validated network design tool.
"""

from __future__ import annotations

import heapq
import math
import random
import zlib
from collections import deque

import numpy as np
import pandas as pd

MAX_NODES = 40
MAX_EDGES = 120
MAX_RUNS = 2000
MAX_GRID_COMBINATIONS = 240


# ---------------------------------------------------------------------------
# Network construction and validation
def default_network(data) -> dict:
    """Build a two-tier supplier -> DC -> store twin from the demand table."""
    if data is None or len(data) == 0:
        raise ValueError("Cannot build a network from an empty dataset.")
    data = data.copy()
    data["date"] = pd.to_datetime(data["date"])
    end = data["date"].max()
    recent = data[data["date"] >= end - pd.Timedelta(days=28)]
    latest = (data.sort_values("date")
              .groupby(["store_id", "sku_id"]).tail(1))

    store_demand = (recent.groupby(["store_id", "date"])["sales"].sum()
                    .groupby("store_id").mean().to_dict())
    store_inventory = (latest.groupby("store_id")["inventory"].sum()
                       .to_dict())
    lead_by_category = (data.groupby("category")["lead_time_days"]
                        .median().to_dict())
    categories = sorted(data["category"].astype(str).unique().tolist())
    stores = sorted(data["store_id"].astype(str).unique().tolist())

    nodes = []
    edges = []
    for index, category in enumerate(categories):
        lead = int(max(2, min(14, round(float(
            lead_by_category.get(category, 7))))))
        nodes.append({
            "id": f"SUP_{_slug(category)}",
            "name": f"{category.title()} supplier",
            "type": "supplier",
            "inventory": 0.0,
            "daily_demand": 0.0,
            "disruption_probability": 0.05,
            "holding_cost_per_unit_day": 0.01,
            "service_level": 0.95,
        })
        edges.append({
            "source": f"SUP_{_slug(category)}",
            "target": "DC01",
            "transit_days": lead,
            "cost_per_unit": round(0.8 + 0.15 * index, 2),
            "capacity": 1_000_000.0,
            "distance_km": lead * 350.0,
            "disruption_probability": 0.05,
            "emission_factor": 0.062,
        })

    total_inventory = float(sum(store_inventory.values()))
    nodes.append({
        "id": "DC01",
        "name": "Distribution centre",
        "type": "warehouse",
        "inventory": round(total_inventory * 0.25, 2),
        "daily_demand": 0.0,
        "disruption_probability": 0.03,
        "holding_cost_per_unit_day": 0.008,
        "service_level": 0.98,
    })

    for store in stores:
        node_id = f"STORE_{_slug(store)}"
        nodes.append({
            "id": node_id,
            "name": store,
            "type": "store",
            "inventory": round(float(store_inventory.get(store, 0.0)), 2),
            "daily_demand": round(float(store_demand.get(store, 0.0)), 2),
            "disruption_probability": 0.02,
            "holding_cost_per_unit_day": 0.015,
            "service_level": 0.95,
            "on_order_days": 5.0,
        })
        transit = 2 + zlib.crc32(str(store).encode()) % 3
        edges.append({
            "source": "DC01",
            "target": node_id,
            "transit_days": transit,
            "cost_per_unit": 0.45,
            "capacity": 500_000.0,
            "distance_km": transit * 250.0,
            "disruption_probability": 0.02,
            "emission_factor": 0.062,
        })

    return {
        "nodes": nodes,
        "edges": edges,
        "meta": {
            "generated_from": "latest 28 days of the active dataset",
            "date_end": str(end.date()),
            "assumptions": [
                "Supply network topology is a two-tier proxy generated from "
                "the active store/category table, not a real logistics map.",
                "Supplier lead times use the dataset's lead-time column.",
                "Costs, distances and disruption probabilities are editable "
                "planning assumptions.",
            ],
        },
    }


def validate_network(payload: dict) -> dict:
    """Validate and normalise a user-supplied network payload."""
    if not isinstance(payload, dict):
        raise ValueError("Network must be an object with nodes and edges.")
    raw_nodes = payload.get("nodes")
    raw_edges = payload.get("edges")
    if not isinstance(raw_nodes, list) or not raw_nodes:
        raise ValueError("Network needs a non-empty nodes list.")
    if not isinstance(raw_edges, list):
        raise ValueError("Network needs an edges list.")
    if len(raw_nodes) > MAX_NODES:
        raise ValueError(f"At most {MAX_NODES} nodes are supported.")
    if len(raw_edges) > MAX_EDGES:
        raise ValueError(f"At most {MAX_EDGES} edges are supported.")

    nodes = []
    seen = set()
    for item in raw_nodes:
        node_id = str(item.get("id") or item.get("name") or "").strip()
        if not node_id or node_id in seen:
            raise ValueError(f"Node ids must be unique and non-empty: {node_id!r}")
        seen.add(node_id)
        nodes.append({
            "id": node_id,
            "name": str(item.get("name") or node_id),
            "type": str(item.get("type") or "node"),
            "inventory": _non_negative(item.get("inventory", 0.0)),
            "daily_demand": _non_negative(item.get("daily_demand", 0.0)),
            "disruption_probability": _probability(
                item.get("disruption_probability", 0.0)),
            "holding_cost_per_unit_day": _non_negative(
                item.get("holding_cost_per_unit_day", 0.01)),
            "service_level": _probability(item.get("service_level", 0.95)),
            "on_order_days": _non_negative(item.get("on_order_days", 0.0)),
        })

    edges = []
    for index, item in enumerate(raw_edges):
        source = str(item.get("source") or "")
        target = str(item.get("target") or "")
        if source not in seen or target not in seen:
            raise ValueError(
                f"Edge {index} references unknown source/target "
                f"({source!r} -> {target!r}).")
        edges.append({
            "source": source,
            "target": target,
            "transit_days": max(0.1, _finite(item.get("transit_days", 1.0))),
            "cost_per_unit": _non_negative(item.get("cost_per_unit", 0.0)),
            "capacity": _non_negative(item.get("capacity", 1_000_000.0)) or 1.0,
            "distance_km": _non_negative(item.get("distance_km", 0.0)),
            "disruption_probability": _probability(
                item.get("disruption_probability", 0.0)),
            "emission_factor": _non_negative(
                item.get("emission_factor", 0.062)),
        })
    if not edges:
        raise ValueError("Network needs at least one edge.")

    return {"nodes": nodes, "edges": edges,
            "meta": dict(payload.get("meta") or {})}


def _finite(value) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Expected a number, got {value!r}.") from exc
    if not math.isfinite(result):
        raise ValueError(f"Expected a finite number, got {value!r}.")
    return result


def _non_negative(value) -> float:
    return max(0.0, _finite(value))


def _probability(value) -> float:
    return min(1.0, max(0.0, _finite(value)))


def _slug(value) -> str:
    return "".join(character if character.isalnum() else "_"
                   for character in str(value).lower()).strip("_") or "node"


# ---------------------------------------------------------------------------
# Graph search
def _adjacency(network: dict):
    adjacency = {node["id"]: [] for node in network["nodes"]}
    for edge in network["edges"]:
        adjacency[edge["source"]].append(edge)
    return adjacency


def _dijkstra(adjacency, source: str, transit: dict):
    """Return node -> (lead, cost, distance) and predecessors."""
    distances = {source: (0.0, 0.0, 0.0)}
    previous = {}
    heap = [(0.0, 0.0, source)]
    while heap:
        lead, cost, node = heapq.heappop(heap)
        if lead > distances.get(node, (math.inf,))[0] + 1e-12:
            continue
        for edge in adjacency.get(node, []):
            key = id(edge)
            step = transit.get(key, edge["transit_days"])
            candidate = lead + step
            target = edge["target"]
            current = distances.get(target)
            if current is None or candidate < current[0] - 1e-12:
                distances[target] = (
                    candidate, cost + edge["cost_per_unit"],
                    distances[node][2] + edge["distance_km"])
                previous[target] = (node, edge)
                heapq.heappush(heap, (candidate, distances[target][1], target))
    return distances, previous


def _sources_and_sinks(network: dict):
    incoming = {node["id"]: 0 for node in network["nodes"]}
    outgoing = {node["id"]: 0 for node in network["nodes"]}
    for edge in network["edges"]:
        outgoing[edge["source"]] += 1
        incoming[edge["target"]] += 1
    sources = [node["id"] for node in network["nodes"]
               if node["type"] in {"supplier", "source"} or incoming[node["id"]] == 0]
    sinks = [node["id"] for node in network["nodes"]
             if node["type"] in {"store", "sink"} or outgoing[node["id"]] == 0]
    if not sources:
        sources = [node["id"] for node in network["nodes"]
                   if node["type"] in {"supplier", "source"}]
    if not sinks:
        sinks = [node["id"] for node in network["nodes"]
                 if node["type"] in {"store", "sink"}]
    return sorted(set(sources)), sorted(set(sinks))


def _betweenness(network: dict) -> dict:
    """Unweighted Brandes betweenness for node criticality."""
    adjacency = {node["id"]: [] for node in network["nodes"]}
    for edge in network["edges"]:
        adjacency[edge["source"]].append(edge["target"])
    centrality = {node["id"]: 0.0 for node in network["nodes"]}
    for source in adjacency:
        stack = []
        predecessors = {node: [] for node in adjacency}
        paths = {node: 0.0 for node in adjacency}
        distance = {node: -1 for node in adjacency}
        paths[source] = 1.0
        distance[source] = 0
        queue = deque([source])
        while queue:
            node = queue.popleft()
            stack.append(node)
            for target in adjacency[node]:
                if distance[target] < 0:
                    distance[target] = distance[node] + 1
                    queue.append(target)
                if distance[target] == distance[node] + 1:
                    paths[target] += paths[node]
                    predecessors[target].append(node)
        dependency = {node: 0.0 for node in adjacency}
        while stack:
            node = stack.pop()
            for previous in predecessors[node]:
                if paths[node]:
                    dependency[previous] += (paths[previous] / paths[node]) * (
                        1.0 + dependency[node])
            if node != source:
                centrality[node] += dependency[node]
    scale = max(1.0, (len(adjacency) - 1) * (len(adjacency) - 2))
    return {node: round(value / scale, 4) for node, value in centrality.items()}


# ---------------------------------------------------------------------------
# Simulation
def simulate(network: dict, scenario: dict | None = None, *,
             runs: int = 500, seed: int = 42) -> dict:
    """Monte Carlo what-if simulation.

    Returns baseline and scenario metrics, distributions, critical nodes and
    human-readable alerts.  ``runs=1`` produces the deterministic expected
    case (delay applied at ``delay_probability``).
    """
    network = validate_network(network)
    scenario = dict(scenario or {})
    runs = int(max(1, min(MAX_RUNS, runs)))
    demand_shock = _finite(scenario.get("demand_shock_pct", 0.0))
    delay_days = _non_negative(scenario.get("delay_days", 0.0))
    delay_probability = _probability(
        scenario.get("delay_probability", 1.0))
    disrupted_nodes = {str(value) for value in
                       (scenario.get("disrupted_nodes") or [])}
    disrupted_edges = {_edge_key(item) for item in
                       (scenario.get("disrupted_edges") or [])}
    capacity_reduction = _probability(
        scenario.get("capacity_reduction_pct", 0.0) / 100.0)
    stockout_penalty = _non_negative(
        scenario.get("stockout_penalty_per_unit", 4.0))
    carbon_price = _non_negative(
        scenario.get("carbon_price_per_kg", 0.05))

    node_by_id = {node["id"]: node for node in network["nodes"]}
    adjacency = _adjacency(network)
    sources, sinks = _sources_and_sinks(network)
    baseline = _evaluate(
        network, adjacency, sources, sinks, node_by_id,
        transit={}, demand_shock=0.0, capacity_reduction=0.0,
        stockout_penalty=stockout_penalty, carbon_price=carbon_price)
    if not baseline["reachable_pairs"]:
        raise ValueError("No source can reach a sink in this network.")

    rng = random.Random(int(seed))
    records = []
    for _ in range(runs):
        transit = {}
        for edge in network["edges"]:
            key = id(edge)
            selected = ((not disrupted_edges and not disrupted_nodes)
                        or (edge["source"], edge["target"]) in disrupted_edges
                        or edge["source"] in disrupted_nodes
                        or edge["target"] in disrupted_nodes)
            probability = (delay_probability if selected
                           else edge["disruption_probability"])
            base_transit = edge["transit_days"] * (
                1.0 + capacity_reduction * 0.5)
            if runs == 1:
                transit[key] = base_transit + delay_days * probability
            elif rng.random() < probability:
                transit[key] = base_transit + delay_days * rng.uniform(
                    0.5, 1.5)
            else:
                transit[key] = base_transit
        records.append(_evaluate(
            network, adjacency, sources, sinks, node_by_id,
            transit=transit, demand_shock=demand_shock,
            capacity_reduction=capacity_reduction,
            stockout_penalty=stockout_penalty, carbon_price=carbon_price))

    lead_times = np.array([item["lead_time"] for item in records], dtype=float)
    costs = np.array([item["cost"] for item in records], dtype=float)
    stockouts = np.array([item["stockout"] for item in records], dtype=float)
    unmet = np.array([item["unmet"] for item in records], dtype=float)
    emissions = np.array([item["co2_kg"] for item in records], dtype=float)

    scenario_service = float(1.0 - stockouts.mean())
    scenario_lead = float(np.mean(lead_times))
    scenario_cost = float(np.mean(costs))
    score = _resilience_score(
        scenario_service, scenario_lead, scenario_cost,
        baseline["lead_time"], baseline["cost"])

    criticality = _betweenness(network)
    node_risk = []
    for node in network["nodes"]:
        node_risk.append({
            "id": node["id"],
            "name": node["name"],
            "type": node["type"],
            "centrality": criticality.get(node["id"], 0.0),
            "disruption_probability": node["disruption_probability"],
            "risk_score": round(
                criticality.get(node["id"], 0.0)
                * node["disruption_probability"] * 100, 2),
        })
    node_risk.sort(key=lambda item: item["risk_score"], reverse=True)

    alerts = _alerts(scenario_service, scenario_lead, scenario_cost,
                     baseline, node_risk)
    return {
        "network": {
            "nodes": network["nodes"],
            "edges": network["edges"],
            "sources": sources,
            "sinks": sinks,
            "meta": network.get("meta", {}),
        },
        "baseline": baseline,
        "scenario": {
            "demand_shock_pct": round(demand_shock, 2),
            "delay_days": round(delay_days, 2),
            "delay_probability": round(delay_probability, 3),
            "capacity_reduction_pct": round(capacity_reduction * 100, 2),
            "runs": runs,
            "seed": int(seed),
            "service_level": round(scenario_service, 4),
            "stockout_probability": round(float(stockouts.mean()), 4),
            "avg_lead_time": round(scenario_lead, 3),
            "p50_lead_time": round(float(np.percentile(lead_times, 50)), 3),
            "p95_lead_time": round(float(np.percentile(lead_times, 95)), 3),
            "expected_cost_per_day": round(scenario_cost, 2),
            "p95_cost_per_day": round(float(np.percentile(costs, 95)), 2),
            "expected_unmet_units_per_day": round(float(unmet.mean()), 2),
            "expected_co2_kg_per_day": round(float(emissions.mean()), 2),
            "resilience_score": round(score, 1),
            "cost_delta_pct": _delta(scenario_cost, baseline["cost"]),
            "lead_time_delta_pct": _delta(scenario_lead,
                                          baseline["lead_time"]),
            "co2_delta_pct": _delta(float(emissions.mean()),
                                    baseline["co2_kg"]),
        },
        "distributions": {
            "lead_time": _histogram(lead_times),
            "cost": _histogram(costs),
        },
        "node_risk": node_risk,
        "alerts": alerts,
        "assumptions": [
            "Monte Carlo samples independent edge disruptions per run.",
            "Demand is split equally across reachable supplier paths.",
            "Stockout compares lead-time demand with inventory position "
            "(on-hand plus on-order days); unmet units carry the scenario "
            "stockout penalty.",
            "Costs are per simulated day (transport + holding + stockout + "
            "carbon), not a full financial statement.",
        ],
    }


def _edge_key(item) -> tuple[str, str]:
    if isinstance(item, (list, tuple)) and len(item) == 2:
        return str(item[0]), str(item[1])
    if isinstance(item, dict):
        return str(item.get("source")), str(item.get("target"))
    text = str(item)
    if "->" in text:
        left, right = text.split("->", 1)
        return left.strip(), right.strip()
    if ":" in text:
        left, right = text.split(":", 1)
        return left.strip(), right.strip()
    raise ValueError(f"Invalid disrupted edge {item!r}; use [source, target].")


def _evaluate(network, adjacency, sources, sinks, node_by_id, *,
              transit, demand_shock, capacity_reduction,
              stockout_penalty, carbon_price):
    reachable = 0
    lead_times = []
    cost = 0.0
    co2 = 0.0
    stockout = 0.0
    unmet = 0.0
    emission_factor = float(np.mean([
        edge.get("emission_factor", 0.062) for edge in network["edges"]]))
    # Distances depend only on the sampled transit times, not on the sink, so
    # run one search per source per scenario and reuse the results.
    distance_maps = {
        source: _dijkstra(adjacency, source, transit)[0] for source in sources
    }
    for sink in sinks:
        node = node_by_id[sink]
        demand = node["daily_demand"] * (1.0 + demand_shock / 100.0)
        paths = []
        for source in sources:
            result = distance_maps[source].get(sink)
            if result is not None and math.isfinite(result[0]):
                paths.append(result)
        if not paths:
            stockout = 1.0
            unmet += max(demand, 1.0)
            continue
        reachable += 1
        # Conservative inbound lead time is the slowest reachable supplier.
        lead = max(path[0] for path in paths)
        lead_times.append(lead)
        units_per_source = demand / len(paths)
        lead_time_demand = sum(units_per_source * path[0] for path in paths)
        # Inventory position includes replenishment already in transit.  The
        # default twin assumes five days of on-order stock; user networks can
        # set on_order_days explicitly.
        inventory_position = (node["inventory"]
                              + node.get("on_order_days", 0.0) * demand)
        shortage = max(0.0, lead_time_demand - inventory_position)
        unmet += shortage
        if shortage > 0:
            stockout = 1.0
        for path in paths:
            _, path_cost, distance = path
            lane_cost = units_per_source * path_cost
            # Capacity reduction increases the effective cost of constrained
            # lanes; this keeps the knob meaningful without a full LP.
            lane_cost *= (1.0 + capacity_reduction * 0.15)
            cost += lane_cost
            ton_km = units_per_source * distance / 1000.0
            co2 += ton_km * emission_factor
            cost += ton_km * emission_factor * carbon_price
        cost += node["inventory"] * node["holding_cost_per_unit_day"]
        cost += shortage * stockout_penalty
    return {
        "reachable_pairs": reachable,
        "lead_time": float(np.mean(lead_times)) if lead_times else 0.0,
        "cost": float(cost),
        "co2_kg": float(co2),
        "stockout": float(stockout),
        "unmet": float(unmet),
    }


def _histogram(values: np.ndarray) -> dict:
    if len(values) == 0:
        return {"bins": [], "counts": []}
    counts, bins = np.histogram(values, bins=min(20, max(5, len(values))))
    return {"bins": [round(float(value), 3) for value in bins],
            "counts": [int(value) for value in counts]}


def _delta(value: float, baseline: float) -> float:
    if abs(baseline) < 1e-9:
        return 0.0
    return round((value - baseline) / baseline * 100.0, 2)


def _resilience_score(service, lead, cost, baseline_lead, baseline_cost):
    lead_ratio = 1.0 if lead <= 0 else min(1.0, baseline_lead / lead)
    cost_ratio = 1.0 if cost <= 0 else min(1.0, baseline_cost / cost)
    score = 100.0 * (0.5 * service + 0.3 * lead_ratio + 0.2 * cost_ratio)
    return max(0.0, min(100.0, score))


def _alerts(service, lead, cost, baseline, node_risk):
    alerts = []
    if service < 0.8:
        alerts.append({
            "severity": "critical" if service < 0.6 else "high",
            "message": f"Service level falls to {service:.0%} in this scenario.",
        })
    elif service < 0.95:
        alerts.append({
            "severity": "medium",
            "message": f"Service level is {service:.0%}; below a 95% target.",
        })
    if baseline["lead_time"] and lead > baseline["lead_time"] * 1.5:
        alerts.append({
            "severity": "high",
            "message": (f"Average inbound lead time rises "
                        f"{_delta(lead, baseline['lead_time']):+.1f}%."),
        })
    if baseline["cost"] and cost > baseline["cost"] * 1.2:
        alerts.append({
            "severity": "medium",
            "message": f"Daily cost rises {_delta(cost, baseline['cost']):+.1f}%.",
        })
    top = [item for item in node_risk if item["risk_score"] > 0][:3]
    for item in top:
        alerts.append({
            "severity": "info",
            "message": (f"Critical node {item['name']} "
                        f"(risk {item['risk_score']:.1f})."),
        })
    return alerts


# ---------------------------------------------------------------------------
# Grid search
def what_if(network: dict, *, delays: list[float], demand_shocks: list[float],
            disrupted_nodes: list[str] | None = None,
            disrupted_edges=None, runs: int = 100, seed: int = 42) -> dict:
    """Evaluate a bounded grid of delay x demand-shock scenarios."""
    network = validate_network(network)
    delays = [max(0.0, _finite(value)) for value in (delays or [0.0])]
    shocks = [_finite(value) for value in (demand_shocks or [0.0])]
    if len(delays) * len(shocks) > MAX_GRID_COMBINATIONS:
        raise ValueError(
            f"Grid has {len(delays) * len(shocks)} combinations; "
            f"the limit is {MAX_GRID_COMBINATIONS}.")
    rows = []
    for delay in delays:
        for shock in shocks:
            result = simulate(
                network, {
                    "delay_days": delay, "delay_probability": 1.0,
                    "demand_shock_pct": shock,
                    "disrupted_nodes": disrupted_nodes or [],
                    "disrupted_edges": disrupted_edges or [],
                }, runs=max(1, min(runs, 200)), seed=seed)
            rows.append({
                "delay_days": delay,
                "demand_shock_pct": shock,
                "resilience_score": result["scenario"]["resilience_score"],
                "service_level": result["scenario"]["service_level"],
                "stockout_probability": result["scenario"][
                    "stockout_probability"],
                "avg_lead_time": result["scenario"]["avg_lead_time"],
                "p95_lead_time": result["scenario"]["p95_lead_time"],
                "expected_cost_per_day": result["scenario"][
                    "expected_cost_per_day"],
                "co2_kg_per_day": result["scenario"][
                    "expected_co2_kg_per_day"],
            })
    best = max(rows, key=lambda row: (
        row["resilience_score"], -row["expected_cost_per_day"]))
    return {"rows": rows, "best": best,
            "grid": {"delays": delays, "demand_shocks": shocks},
            "runs_per_scenario": max(1, min(runs, 200))}
