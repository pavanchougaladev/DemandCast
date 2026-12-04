# DemandCast AI
**Multi-Horizon Demand Forecasting & Inventory Intelligence Platform**

A locally runnable, research-oriented supply-chain forecasting system. It predicts
SKU-level demand across multiple horizons, jointly forecasts inventory, detects
disruptions, models inter-product relationships with a graph attention network,
and fuses unstructured news/social signals into bounded advisory adjustments.

> This is a portfolio/research implementation, not a validated production
> supply-chain system. The bundled data is synthetic and exists for engineering
> and demo use. Forecast quality must be evaluated on a real, time-split dataset
> before operational use. The included TFT-MTL and GAT are TFT/GAT-*inspired*
> implementations, not reproductions of a specific paper's canonical code.

## Watch the demo
[![DemandCast AI demo](docs/assets/demandcast-demo-poster.png)](docs/assets/demandcast-demo.mp4)

A two-minute narrated walkthrough of the running dashboard: portfolio overview,
forecast workspace, anomaly detection, market intelligence, product graph,
resilience simulator and model health. The demo uses the bundled synthetic
dataset and the deterministic local text analyzer (no LLM key), so the numbers
are illustrative.

## What is implemented
| Capability | Implementation |
|---|---|
| Multi-task TFT (sales + inventory) | `backend/app/models/multitask_tft.py`: GRNs, variable-selection gates, LSTM encoder, shared trunk, two quantile heads, uncertainty-weighted multi-task pinball loss. |
| Hierarchical attention + learned temporal embeddings | `TemporalHierarchicalAttention`: local attention inside weekly segments then global attention across segment summaries. Learned embeddings for day-of-week, day-of-month, month and ISO week. |
| LLM unstructured intelligence | `backend/app/agents/market_intelligence.py`: Gemini, OpenAI-compatible and deterministic local fallbacks; strict signal schema (sentiment, event type, disruption probability, demand impact, confidence, entities) and a time-decayed signal store. |
| GNN product relationships | `backend/app/agents/product_graph.py` builds multi-signal edges; `backend/app/models/gnn.py` is a two-layer graph attention network trained on SKU-level demand. NumPy message passing is the fallback. |
| Supply-chain anomaly detection | `backend/app/agents/anomaly_agent.py`: robust rolling median/MAD z-scores, CUSUM level shifts, stock-cover rules and Isolation Forest, classified into disruption reasons with severity and risk. |
| Forecast fusion | `backend/app/services/orchestrator.py`: bounded ensemble of tabular baseline, TFT-MTL, GAT, graph propagation, text sentiment and anomaly risk, with full attribution per horizon. |
| External datasets | `backend/app/data/`: canonical schema, validation and adapters for M5, Favorita, UCI Online Retail and generic UCI date/value CSVs. `scripts/prepare_dataset.py` subsets, derives disclosed fields and writes a provenance manifest. |
| Explainability | `backend/app/services/explainability.py`: permutation importance over held-out history for any sklearn model, with automatic TreeSHAP when the optional `shap` package is installed. |
| Resilience simulator | `backend/app/services/resilience.py`: dependency-light digital twin, Monte Carlo disruptions, delay/demand shocks, cost, CO₂e, criticality and a what-if grid. No NetworkX required. |
| Reproducibility | Dataset and training manifests (`manifest.json`, `pipeline_manifest.json`), fixed seeds, environment versions and a weekly seasonal-naive benchmark in `evaluation.json`. |

## Architecture
```mermaid
flowchart LR
  A[Sales / Promotions / Calendar / Price] --> B[Validation + feature engineering]
  X[M5 / Favorita / UCI adapters] --> B
  B --> C[Direct multi-horizon baseline]
  B --> D[TFT-MTL: joint sales + inventory]
  B --> E[GAT: inter-product demand graph]
  B --> F[Anomaly + disruption detection]
  B --> R[Resilience twin + Monte Carlo]
  G[News / social / supplier notices] --> H[LLM market intelligence]
  H --> I[Time-decayed signal store]
  C --> J[Forecast orchestrator]
  D --> J
  E --> J
  F --> J
  I --> J
  J --> K[Inventory policy + replenishment]
  R --> K
  K --> L[FastAPI]
  L --> M[Streamlit dashboard]
```

## Quick start (Windows PowerShell)
Requires Python 3.10+ (the bundled test suite is verified on Python 3.13 with
current packages).
```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python scripts\generate_data.py
python scripts\train.py
uvicorn backend.app.main:app --reload
```
In another terminal:
```powershell
streamlit run frontend\dashboard.py
```
API docs: http://127.0.0.1:8000/docs

### Docker Compose (alternative)
The API and dashboard can also run together in containers:
```powershell
docker compose up --build
```
- API docs: http://127.0.0.1:8000/docs
- Dashboard: http://127.0.0.1:8501

The image installs the base requirements and generates the synthetic dataset plus
baseline artifacts during build. Optional neural models are not included in the
default image; install `requirements-optional.txt` and run the training scripts
to enable them.

### Dashboard
The Streamlit dashboard is organised into seven workspaces:

| Tab | What it shows |
|---|---|
| **Overview** | Portfolio demand/inventory trend, category demand and an inventory-cover watchlist. |
| **Forecast** | Observed history plus ensemble/TFT/GAT forecast, p10–p90 band, adjustment attribution, risk gauge, inventory recommendation, TFT attention and on-demand permutation-importance attribution. |
| **Anomalies** | Severity-ranked anomaly scan, reason breakdown and per-SKU disruption risk. |
| **Market intelligence** | Structured analysis of news/social text, bounded signals, time-decayed aggregates and the persisted signal store. |
| **Product graph** | Community, related products, edge evidence, GAT attention and a network view. |
| **Resilience** | Digital-twin supplier → DC → store network, Monte Carlo disruption scenarios, service/lead-time/cost/CO₂e outcomes, node criticality and a delay × demand what-if grid. |
| **Model health** | Baseline held-out evaluation with seasonal-naive skill, model cards, neural-checkpoint status, dataset provenance and the pipeline manifest. |

### Optional neural models
```powershell
pip install -r requirements-optional.txt
python scripts\train_temporal.py --epochs 12 --batch-size 128
python scripts\train_graph.py --epochs 30 --batch-size 8
python scripts\seed_signals.py   # synthetic demo headlines, not real data
python scripts\evaluate.py
```
The API loads `artifacts/multitask_temporal.pt` and `artifacts/product_gnn.pt`
when present and reports availability in `/health` and `/metrics`. Without
torch, the tabular baseline, graph propagation, local text analysis and anomaly
detection remain fully functional.

## Dataset
The generator creates reproducible daily sales, inventory, promotion, price,
holiday, store, category and SKU data in `data/raw/demand_history.csv`.

Required columns:
`date, store_id, sku_id, category, price, promotion, holiday, web_trend, competitor_price, sales, inventory, lead_time_days`

On startup the API validates this schema and reports missing, null or
non-numeric columns with an actionable error. Saved baseline/graph artifacts
older than the dataset are refitted in memory (rerun `scripts/train.py` to
persist a new baseline artifact).

### External public datasets
`scripts/prepare_dataset.py` converts M5, Favorita, UCI Online Retail or a
generic UCI date/value CSV into the same schema, with subsetting and a sidecar
manifest that discloses every derived field:

```powershell
python scripts/prepare_dataset.py m5 --raw data/external/m5 `
  --out data/processed/m5_subset.csv --max-skus 20 --stores CA_1,TX_1 --days 365
$env:DEMANDCAST_DATA = "data/processed/m5_subset.csv"
python scripts/train.py --data $env:DEMANDCAST_DATA --out artifacts
```

M5/Favorita do not publish inventory, supplier lead times, competitor prices or
web trends, and Favorita is family-level rather than item-level. The adapters
derive those fields deterministically and label them in the manifest; they are
not real stock or supplier data. Full download, licensing, subsetting and
caveat details are in [docs/DATASETS.md](docs/DATASETS.md).

## Models and training
- **Tabular baseline** — one direct model per horizon; avoids recursive error
  accumulation and supplies the CPU-safe fallback.
- **TFT-MTL** — joint multi-horizon quantile forecasts for sales and inventory.
  Training uses a chronological 80/20 anchor split, early stopping and was
  normalised on the training period only.
- **GAT** — fixed SKU graph; node features come from trailing demand/market
  windows. The graph is inferred from the training period to avoid look-ahead.
  Edge weights combine log-demand co-movement, partial correlation and category
  affinity. Correlation is not causation.
- **Anomaly agent** — rolling robust statistics and Isolation Forest; outputs
  reasons such as `demand_spike`, `demand_collapse`, `stockout`,
  `inventory_glut`, `price_shock` and `level_shift`.

```bash
python scripts/generate_data.py --days 540 --skus 40 --stores 3
python scripts/train.py --data data/raw/demand_history.csv
python scripts/train_temporal.py --epochs 12
python scripts/train_graph.py --epochs 30
python scripts/evaluate.py
```

## API
| Endpoint | Purpose |
|---|---|
| `GET /` | Service name, version, docs and health links. |
| `GET /health` | Liveness, data range and neural model availability. |
| `GET /catalog` | SKUs, stores, categories. |
| `GET /history/{sku_id}` | Recent observed sales/inventory for one SKU (`store_id`, `days`). |
| `GET /summary` | Latest inventory position and 28-day demand per store/SKU. |
| `GET /trend` | Daily portfolio sales and inventory totals for the overview chart. |
| `POST /forecast` | Ensemble forecast with TFT bands, GAT, graph and text attribution, disruption risk and replenishment. Accepts optional `text`. |
| `POST /inventory/recommend` | Stateless reorder-point policy. |
| `POST /anomalies/scan` | Classified anomaly scan (`days`, `limit`, `include_normal`). |
| `GET /anomalies/risk/{sku_id}` | Bounded disruption risk for one SKU. |
| `GET /graph/{sku_id}` | Graph neighbours, community, edge evidence and GAT attention. |
| `POST /intelligence/analyze` | Structured LLM/local analysis of one text. |
| `POST /intelligence/ingest` | Analyse and persist a news/social signal. |
| `POST /intelligence/batch` | Analyse up to 50 texts. |
| `GET /intelligence/signals/{sku_id}` | Time-decayed aggregate signal for a SKU/category. |
| `GET /intelligence/store` | Most recent persisted signals from the on-disk store. |
| `GET /metrics` | Dataset, graph, model and signal-store metadata. |
| `GET /dataset` | Dataset provenance, derived-field disclosure and active pipeline manifest. |
| `GET /pipeline` | Reproducible training/evaluation manifest, when generated. |
| `POST /explain` | Permutation-importance (or TreeSHAP) feature attribution for one SKU/store and horizon. |
| `GET /resilience/network` | Digital-twin supplier → DC → store network derived from the dataset. |
| `POST /resilience/simulate` | Monte Carlo delay/demand/capacity scenario with service, lead time, cost, CO₂e, criticality and alerts. |
| `POST /resilience/what-if` | Bounded delay × demand-shock grid with the best-scoring cell. |

Example:
```bash
curl -X POST http://127.0.0.1:8000/forecast \
  -H "Content-Type: application/json" \
  -d '{"sku_id":"SKU0001","store_id":"STORE01","horizons":[7,14,28],
       "text":"Viral social post drives a demand surge"}'
```

## Forecast fusion policy
Horizon outputs are predicted demand *on* the horizon day (a daily rate), not
cumulative demand. The inventory policy converts the horizon nearest the
supplier lead time into lead-time demand.

The final point forecast is a transparent weighted ensemble:
`baseline 0.55 + TFT p50 0.30 + GAT 0.15`, renormalised when a component is
unavailable. Graph propagation is capped at ±10%; text sentiment/demand impact
is capped at ±12%. Anomaly and text disruption probabilities are combined into a
0–100 risk score. Every adjustment is returned with its own attribution field.

Text and graph signals are advisory. They must not auto-place purchase orders.

## Reproducibility and provenance
`scripts/train.py` writes four artifacts: `direct_forecaster.joblib`,
`evaluation.json`, `model_card.json` and `pipeline_manifest.json`. The pipeline
manifest records the dataset SHA-256, row counts, training cutoff, environment
versions, horizon metrics and artifact paths; the model card records the
training window, feature list and dataset provenance. `evaluation.json` uses a
rolling-origin protocol (targets strictly after the training cutoff) and reports
a weekly seasonal-naive benchmark per horizon (`naive_MAE`,
`skill_vs_naive_pct`).

Prepared external datasets also carry `<name>.manifest.json`. The API exposes
both at `GET /dataset` and `GET /pipeline`; the dashboard shows them under
**Model health → Dataset provenance**. Derived fields are always disclosed.

## Resilience simulator
The resilience tab builds a two-tier supplier → distribution centre → store twin
from the active dataset, then samples edge disruptions and applies delay,
demand-shock and capacity knobs. Outputs include service level, P50/P95 lead
time, daily cost, CO₂e, node betweenness/criticality, alerts and a bounded
what-if grid. Graph search, Monte Carlo and criticality run in plain
Python/NumPy, so NetworkX is not required. Costs, distances, emission factors
and disruption probabilities are editable planning assumptions, not audited
logistics data.

## Configuration
Copy `.env.example` to `.env`. All LLM settings are optional:
- `GEMINI_API_KEY`, `GEMINI_MODEL`
- `OPENAI_API_KEY`, `OPENAI_BASE_URL`, `OPENAI_MODEL`
- `LLM_PROVIDER=auto|gemini|openai|local`
- `DEMANDCAST_DATA`, `DEMANDCAST_ARTIFACTS`, `DEMANDCAST_SIGNALS`

Without a key, the deterministic local lexicon handles negation, intensifiers,
event types and bounded demand/disruption signals.

## RTX 3050 / 16 GB guidance
- The default baseline and API are lightweight and run on CPU.
- The TFT-MTL uses small batches and a 28-day lookback; start with 8–12 epochs.
- The GAT operates on a fixed SKU graph and scales with SKU count, not history
  length, so it is inexpensive for small catalogues.
- Do not train on the full M5 dataset on a 16 GB machine. Start with the included
  sample, then scale by store/category partitions.
- CUDA use depends on the installed PyTorch wheel and driver; the app falls back
  to CPU automatically.

## Tests
Run the quick-start data generation and baseline training first; the API tests
load the active dataset and saved artifacts.
```bash
python -m pytest -q
```
Tests cover feature generation, TFT forward/backward, sequence shapes, graph
edges/propagation/bounded adjustment, anomaly detection, LLM signal
aggregation, adapter subsetting/manifests for tiny M5/Favorita/UCI fixtures,
explainability, resilience simulation/what-if and the HTTP API (health,
history, summary, trend, forecast validation, provenance, explanation,
resilience and graph/intelligence endpoints).

## Limitations / honest claims
- Synthetic data cannot establish real-world accuracy or a specific WMAPE gain.
- The TFT-MTL is TFT-inspired; it is not a reproduction of a published model.
- The GAT predicts SKU-level demand aggregated across stores; the orchestrator
  rescales it to a store using that store's recent demand share.
- Graph edges are inferred from co-movement/partial correlation/category, not
  causal substitution or basket data.
- LLM outputs can be wrong. The local fallback is intentionally labelled weak
  evidence. Any provider response is bounded and never auto-executes orders.
- Anomaly thresholds are configurable but must be calibrated per business and
  per series before alert routing.
- Inventory recommendations are decision support. Validate service levels, costs,
  shelf life, MOQs and supplier constraints before execution.
- External dataset adapters are tested on tiny fixtures, not on the full public
  datasets. Real M5/Favorita runs require Kaggle credentials and competition
  acceptance; prepared files are not bundled.
- M5/Favorita inventory and supplier lead times are derived proxies, and
  Favorita families are not individual SKUs. UCI Online Retail has no store id
  (countries are used as a proxy) and is a UK gift retailer, not grocery data.
- The resilience twin is a simplified two-tier planning model. It does not solve
  a capacitated multi-echelon optimisation, and its cost/emission constants are
  assumptions. Use it for scenario discussion, not procurement decisions.
- Permutation importance describes model reliance on held-out history, not
  causality; correlated features can share or mask importance.

## Project layout
```text
backend/app/
  agents/       forecast wrappers, graph, anomaly, market intelligence
  data/         canonical schema, validation and M5/Favorita/UCI adapters
  models/       features, direct ML, TFT-MTL, sequence data, GAT, graph data
  services/     inventory policy, forecast orchestration, explainability,
                resilience simulation
  config.py     environment-backed paths and LLM settings
  main.py       FastAPI application
frontend/       Streamlit dashboard
scripts/        data generation, dataset preparation, training, evaluation,
                demo signal seeding
tests/          unit, adapter and API tests
docs/           implementation notes and dataset guide
data/
  raw/          generated history and demo signal store (gitignored)
  processed/    prepared external subsets and manifests (gitignored)
artifacts/      trained models/checkpoints and evaluation manifests (gitignored,
                with .gitkeep placeholders kept)
docker-compose.yml, Dockerfile
requirements.txt, requirements-optional.txt, .env.example
```
