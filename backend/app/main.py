import json
from contextlib import asynccontextmanager

import pandas as pd
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.gzip import GZipMiddleware
from pydantic import BaseModel, Field

from .agents.anomaly_agent import SupplyAnomalyAgent
from .agents.graph_predictor import GraphDemandForecaster
from .agents.market_intelligence import (MarketIntelligenceAgent,
                                         MarketSignalStore)
from .agents.product_graph import ProductRelationshipAgent
from .agents.temporal_predictor import TemporalPredictor
from .config import ARTIFACT_DIR, DATA_PATH, SIGNAL_PATH
from .data.schema import validate_dataset as validate_canonical
from .models.direct_forecaster import DirectMultiHorizonForecaster
from .models.features import BASE_FEATURES
from .services.explainability import explain_forecast
from .services.inventory_policy import recommend_replenishment
from .services.orchestrator import DemandOrchestrator
from .services.resilience import (default_network, simulate as simulate_network,
                                  what_if as what_if_grid)

state = {}


def _json_records(df: pd.DataFrame):
    return json.loads(df.to_json(orient="records", date_format="iso"))


def _read_json(path, default=None):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return default


def _validate_dataset(data: pd.DataFrame):
    """Fail fast with an actionable message when the CSV schema is wrong."""
    try:
        return validate_canonical(data)
    except ValueError as exc:
        raise RuntimeError(f"Dataset at {DATA_PATH}: {exc}") from exc


def _dataset_manifest() -> dict:
    path = DATA_PATH.with_suffix(".manifest.json")
    manifest = dict(_read_json(path, {}) or {})
    manifest.setdefault("dataset_path", str(DATA_PATH))
    data = state.get("data")
    if data is not None:
        manifest.setdefault("rows", int(len(data)))
        manifest.setdefault("date_start", str(data["date"].min().date()))
        manifest.setdefault("date_end", str(data["date"].max().date()))
        manifest.setdefault("stores", int(data["store_id"].nunique()))
        manifest.setdefault("skus", int(data["sku_id"].nunique()))
        manifest.setdefault("categories", int(data["category"].nunique()))
        if "source" not in manifest:
            if "demand_history" in DATA_PATH.name:
                manifest["source"] = ("Bundled synthetic retailer dataset "
                                      "(scripts/generate_data.py)")
                manifest.setdefault("notes", [
                    "Every field, including inventory and lead times, is "
                    "simulated. It exercises the pipeline; it is not real "
                    "retail data.",
                ])
            else:
                manifest["source"] = DATA_PATH.name
                manifest.setdefault("notes", [
                    "No preparation manifest was found next to this CSV. "
                    "scripts/prepare_dataset.py writes one automatically.",
                ])
        manifest.setdefault("derived_fields", {})
    return manifest


def _pipeline_manifest() -> dict:
    return _read_json(ARTIFACT_DIR / "pipeline_manifest.json", {}) or {}


def _artifact_is_fresh(path) -> bool:
    """Treat artifacts older than the dataset as stale."""
    try:
        return path.stat().st_mtime >= DATA_PATH.stat().st_mtime
    except OSError:
        return False


def load_state():
    if not DATA_PATH.exists():
        raise RuntimeError(
            f"Dataset missing at {DATA_PATH}. Run python scripts/generate_data.py")
    data = _validate_dataset(pd.read_csv(DATA_PATH))
    model_path = ARTIFACT_DIR / "direct_forecaster.joblib"
    model = None
    if model_path.exists() and _artifact_is_fresh(model_path):
        try:
            model = DirectMultiHorizonForecaster.load(model_path)
            # Refit if the artifact was trained with a different feature set.
            if list(getattr(model, "feature_columns", [])) != list(BASE_FEATURES):
                model = None
        except Exception:
            model = None
    if model is None:
        model = DirectMultiHorizonForecaster().fit(data)

    graph_path = ARTIFACT_DIR / "product_graph.json"
    if graph_path.exists() and _artifact_is_fresh(graph_path):
        graph = ProductRelationshipAgent.load(graph_path)
        if set(graph.skus) != set(data.sku_id.astype(str)):
            graph = ProductRelationshipAgent().fit(data)
    else:
        graph = ProductRelationshipAgent().fit(data)

    anomaly = SupplyAnomalyAgent().fit(data)
    market = MarketIntelligenceAgent()
    signal_store = MarketSignalStore(market, path=str(SIGNAL_PATH))
    temporal = TemporalPredictor(ARTIFACT_DIR / "multitask_temporal.pt")
    graph_forecaster = GraphDemandForecaster(ARTIFACT_DIR / "product_gnn.pt")

    state.update(data=data, model=model, graph=graph, anomaly=anomaly,
                 market=market, signal_store=signal_store,
                 temporal=temporal, graph_forecaster=graph_forecaster)
    state["orchestrator"] = DemandOrchestrator(
        model, graph, anomaly, market, data,
        temporal_agent=temporal, graph_forecaster=graph_forecaster,
        signal_store=signal_store)


@asynccontextmanager
async def lifespan(app):
    load_state()
    yield


app = FastAPI(
    title="DemandCast AI", version="2.2.0",
    description=("Multi-horizon demand forecasting, TFT-MTL, graph attention, "
                 "LLM market intelligence and supply-chain anomaly detection"),
    lifespan=lifespan)
app.add_middleware(GZipMiddleware, minimum_size=1000)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"])


class ForecastRequest(BaseModel):
    sku_id: str
    store_id: str
    horizons: list[int] = Field(default=[7, 14, 28], max_length=4)
    text: str | None = Field(
        default=None, max_length=8000,
        description="Optional news/social text to analyse for this forecast.")


class InventoryRequest(BaseModel):
    avg_daily_demand: float = Field(ge=0)
    forecast_demand: float = Field(ge=0)
    current_inventory: float = Field(ge=0)
    lead_time_days: int = Field(default=7, ge=1, le=180)


class TextRequest(BaseModel):
    text: str = Field(max_length=8000)


class IngestRequest(BaseModel):
    text: str = Field(max_length=8000)
    sku_id: str | None = None
    category: str | None = None
    source: str = "news"
    timestamp: str | None = None


class BatchTextRequest(BaseModel):
    texts: list[str] = Field(default_factory=list, max_length=50)


class ExplainRequest(BaseModel):
    sku_id: str
    store_id: str | None = None
    horizon: int = Field(default=28, ge=1, le=56)
    top_k: int = Field(default=10, ge=1, le=30)
    sample_size: int = Field(default=200, ge=20, le=1000)


class ResilienceSimulateRequest(BaseModel):
    network: dict | None = None
    scenario: dict = Field(default_factory=dict)
    runs: int = Field(default=500, ge=1, le=2000)
    seed: int = 42


class ResilienceWhatIfRequest(BaseModel):
    network: dict | None = None
    delays: list[float] = Field(default_factory=lambda: [0.0, 3.0, 7.0],
                                max_length=24)
    demand_shocks: list[float] = Field(
        default_factory=lambda: [-10.0, 0.0, 20.0], max_length=24)
    disrupted_nodes: list[str] = Field(default_factory=list, max_length=40)
    disrupted_edges: list[list[str]] = Field(default_factory=list,
                                             max_length=120)
    runs: int = Field(default=100, ge=1, le=200)
    seed: int = 42


@app.get("/")
def root():
    return {"name": "DemandCast AI", "version": app.version,
            "docs": "/docs", "health": "/health", "metrics": "/metrics"}


@app.get("/health")
def health():
    data = state.get("data")
    return {
        "status": "ok",
        "model_loaded": "model" in state,
        "rows": 0 if data is None else len(data),
        "date_start": (str(data.date.min().date()) if data is not None else None),
        "date_end": (str(data.date.max().date()) if data is not None else None),
        "temporal_model": bool(state.get("temporal")
                               and state["temporal"].available),
        "gnn_model": bool(state.get("graph_forecaster")
                          and state["graph_forecaster"].available),
    }


@app.get("/catalog")
def catalog():
    df = state["data"]
    return {"skus": sorted(df.sku_id.astype(str).unique().tolist()),
            "stores": sorted(df.store_id.astype(str).unique().tolist()),
            "categories": sorted(df.category.astype(str).unique().tolist())}


@app.get("/history/{sku_id}")
def history(sku_id: str, store_id: str | None = None,
            days: int = Query(default=90, ge=1, le=3650)):
    """Recent observed history for one SKU, used by the dashboard charts."""
    data = state["data"]
    if sku_id not in set(data.sku_id.astype(str)):
        raise HTTPException(404, f"Unknown SKU {sku_id}")
    subset = data[data.sku_id.astype(str) == sku_id]
    if store_id is not None:
        if store_id not in set(data.store_id.astype(str)):
            raise HTTPException(404, f"Unknown store {store_id}")
        subset = subset[subset.store_id.astype(str) == store_id]
    if subset.empty:
        raise HTTPException(404, "No history for that SKU/store combination")
    end = subset.date.max()
    subset = (subset[subset.date >= end - pd.Timedelta(days=days)]
              .sort_values(["store_id", "date"]))
    columns = [column for column in
               ("date", "store_id", "sku_id", "category", "sales", "inventory",
                "price", "promotion", "holiday", "web_trend", "lead_time_days")
               if column in subset.columns]
    return {"sku_id": sku_id, "store_id": store_id, "days": days,
            "count": int(len(subset)),
            "items": _json_records(subset[columns])}


@app.get("/summary")
def summary():
    """Latest inventory position and 28-day demand per store/SKU."""
    data = state["data"]
    ordered = data.sort_values(["store_id", "sku_id", "date"])
    latest = ordered.groupby(["store_id", "sku_id"], as_index=False).tail(1)
    recent = (ordered.groupby(["store_id", "sku_id"], as_index=False)
              .tail(28)
              .groupby(["store_id", "sku_id"], as_index=False)
              .agg(avg_daily_sales_28d=("sales", "mean"),
                   avg_inventory_28d=("inventory", "mean")))
    merged = latest.merge(recent, on=["store_id", "sku_id"], how="left")
    merged["avg_daily_sales_28d"] = merged["avg_daily_sales_28d"].fillna(0.0)
    merged["avg_inventory_28d"] = merged["avg_inventory_28d"].fillna(0.0)
    merged["stock_cover_days"] = (
        merged["inventory"] / merged["avg_daily_sales_28d"].clip(lower=0.1)
    ).clip(lower=0, upper=365).round(1)
    merged = merged.sort_values(["stock_cover_days", "sku_id"])
    columns = [column for column in
               ("store_id", "sku_id", "category", "date", "sales", "inventory",
                "avg_daily_sales_28d", "avg_inventory_28d", "stock_cover_days",
                "lead_time_days")
               if column in merged.columns]
    return {"count": int(len(merged)),
            "items": _json_records(merged[columns])}


@app.get("/trend")
def trend(days: int = Query(default=180, ge=7, le=3650)):
    """Daily portfolio totals for the overview chart."""
    data = state["data"]
    end = data.date.max()
    window = data[data.date >= end - pd.Timedelta(days=days)]
    grouped = (window.groupby("date", as_index=False)
               .agg(sales=("sales", "sum"), inventory=("inventory", "sum"),
                    promotion=("promotion", "mean")))
    grouped = grouped.sort_values("date")
    return {"days": days, "count": int(len(grouped)),
            "items": _json_records(grouped)}


@app.post("/forecast")
def forecast(req: ForecastRequest):
    horizons = sorted({int(h) for h in req.horizons})
    if not horizons or any(h not in (7, 14, 28, 56) for h in horizons):
        raise HTTPException(422, "Supported horizons: 7, 14, 28, 56 days")
    try:
        return state["orchestrator"].forecast(
            req.sku_id, req.store_id, horizons, text=req.text)
    except ValueError as exc:
        raise HTTPException(404, str(exc))


@app.post("/inventory/recommend")
def inventory(req: InventoryRequest):
    return recommend_replenishment(req.avg_daily_demand, req.forecast_demand,
                                   req.current_inventory, req.lead_time_days)


@app.post("/anomalies/scan")
def anomalies(days: int = Query(default=400, ge=1, le=3650),
              limit: int = Query(default=100, ge=1, le=500),
              include_normal: bool = Query(default=False)):
    data = state["data"]
    since = data["date"].max() - pd.Timedelta(days=days)
    found = state["anomaly"].scan(data, since=since,
                                  include_normal=include_normal,
                                  limit=limit)
    return {"count": int(len(found)),
            "scanned_days": days,
            "items": _json_records(found)}


@app.get("/anomalies/risk/{sku_id}")
def anomaly_risk(sku_id: str, store_id: str | None = None,
                 days: int = Query(default=14, ge=1, le=365)):
    data = state["data"]
    if sku_id not in set(data.sku_id.astype(str)):
        raise HTTPException(404, f"Unknown SKU {sku_id}")
    if store_id is not None and store_id not in set(data.store_id.astype(str)):
        raise HTTPException(404, f"Unknown store {store_id}")
    return state["anomaly"].disruption_risk(
        data, sku_id=sku_id, store_id=store_id, days=days)


@app.get("/graph/{sku_id}")
def graph_details(sku_id: str):
    graph = state["graph"]
    if sku_id not in graph.sku_index:
        raise HTTPException(404, f"Unknown SKU {sku_id}")
    gnn = state.get("graph_forecaster")
    return {
        "sku_id": sku_id,
        "community": graph.community(sku_id),
        "category": graph.category_by_sku.get(sku_id),
        "related_products": graph.related(sku_id),
        "neighbors": graph.neighbors(sku_id),
        "gnn_attention": (gnn.neighbor_attention(sku_id)
                          if gnn and gnn.available else []),
        "method": ("edges combine log-demand co-movement, partial correlation "
                   "and category affinity; correlation is not causation"),
    }


@app.post("/intelligence/analyze")
def intelligence(req: TextRequest):
    return state["market"].analyze(req.text)


@app.post("/intelligence/batch")
def intelligence_batch(req: BatchTextRequest):
    return {"results": state["market"].analyze_batch(req.texts)}


@app.post("/intelligence/ingest")
def intelligence_ingest(req: IngestRequest):
    try:
        return state["signal_store"].ingest(
            req.text, sku_id=req.sku_id, category=req.category,
            source=req.source, timestamp=req.timestamp)
    except ValueError as exc:
        raise HTTPException(422, str(exc))


@app.get("/intelligence/signals/{sku_id}")
def intelligence_signals(sku_id: str, category: str | None = None,
                         half_life_days: float = Query(default=7.0, gt=0, le=365)):
    return state["signal_store"].aggregate(
        sku_id=sku_id, category=category, half_life_days=half_life_days)


@app.get("/intelligence/store")
def intelligence_store(limit: int = Query(default=20, ge=1, le=200)):
    records = state["signal_store"].records[-limit:]
    return {"count": len(state["signal_store"].records),
            "items": [record.__dict__ for record in records]}


@app.get("/metrics")
def metrics():
    data = state["data"]
    temporal = state.get("temporal")
    gnn = state.get("graph_forecaster")
    return {
        "rows": len(data),
        "sku_count": int(data.sku_id.nunique()),
        "store_count": int(data.store_id.nunique()),
        "date_start": str(data.date.min().date()),
        "date_end": str(data.date.max().date()),
        "model_horizons": sorted(state["model"].models.keys()),
        "graph_edges": len(state["graph"].edges),
        "graph_communities": len(set(state["graph"].communities.values())),
        "temporal_model_available": bool(temporal and temporal.available),
        "temporal_model_status": getattr(temporal, "reason", None),
        "temporal_metrics": (temporal.meta.get("metrics")
                             if temporal and temporal.meta else None),
        "gnn_model_available": bool(gnn and gnn.available),
        "gnn_model_status": getattr(gnn, "reason", None),
        "gnn_metrics": (gnn.meta.get("metrics")
                        if gnn and gnn.meta else None),
        "baseline_evaluation": _read_json(ARTIFACT_DIR / "evaluation.json", {}),
        "baseline_model_card": _read_json(ARTIFACT_DIR / "model_card.json", {}),
        "signal_documents": len(state["signal_store"].records),
        "dataset_manifest": _dataset_manifest(),
        "pipeline_manifest": _pipeline_manifest(),
    }


@app.get("/dataset")
def dataset():
    """Provenance and derived-field disclosure for the active dataset."""
    manifest = _dataset_manifest()
    pipeline = _pipeline_manifest()
    if pipeline:
        manifest = dict(manifest)
        manifest["pipeline"] = pipeline
    return manifest


@app.get("/pipeline")
def pipeline():
    """Reproducible training/evaluation run manifest, when present."""
    return _pipeline_manifest()


@app.post("/explain")
def explain(req: ExplainRequest):
    """Feature attribution for the baseline horizon model."""
    data = state["data"]
    if req.sku_id not in set(data.sku_id.astype(str)):
        raise HTTPException(404, f"Unknown SKU {req.sku_id}")
    if (req.store_id is not None
            and req.store_id not in set(data.store_id.astype(str))):
        raise HTTPException(404, f"Unknown store {req.store_id}")
    try:
        return explain_forecast(
            state["model"], data, req.sku_id, store_id=req.store_id,
            horizon=req.horizon, top_k=req.top_k,
            sample_size=req.sample_size)
    except ValueError as exc:
        raise HTTPException(422, str(exc))


@app.get("/resilience/network")
def resilience_network():
    """Digital-twin supply network derived from the active dataset."""
    try:
        return default_network(state["data"])
    except ValueError as exc:
        raise HTTPException(422, str(exc))


@app.post("/resilience/simulate")
def resilience_simulate(req: ResilienceSimulateRequest):
    """Monte Carlo disruption simulation with cost, emissions and risk."""
    try:
        network = req.network or default_network(state["data"])
        return simulate_network(network, req.scenario, runs=req.runs,
                                seed=req.seed)
    except ValueError as exc:
        raise HTTPException(422, str(exc))


@app.post("/resilience/what-if")
def resilience_what_if(req: ResilienceWhatIfRequest):
    """Evaluate a bounded delay x demand-shock grid and pick the best cell."""
    try:
        network = req.network or default_network(state["data"])
        return what_if_grid(
            network, delays=req.delays, demand_shocks=req.demand_shocks,
            disrupted_nodes=req.disrupted_nodes,
            disrupted_edges=req.disrupted_edges, runs=req.runs, seed=req.seed)
    except ValueError as exc:
        raise HTTPException(422, str(exc))
