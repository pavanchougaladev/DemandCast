# Implementation notes

## Forecasting design
The production-safe baseline uses direct models for 7, 14, 28 and 56-day
targets. This avoids recursive error accumulation from repeatedly feeding
predictions back into lag features. Each horizon has separate demand and
inventory regressors. Feature generation is strictly lagged for rolling
statistics to prevent target leakage.

## TFT-MTL (`models/multitask_tft.py`)
The joint model follows the main TFT building blocks:

1. **Variable selection** — each continuous covariate passes through its own
   GRN, then a softmax gate (conditioned on the full input) selects variables at
   every timestep. Gate weights are exposed for interpretation.
2. **Learned temporal embeddings** — day-of-week (7), day-of-month (32), month
   (13) and ISO week (54) have learned embedding tables concatenated to the
   observed covariates. This replaces hand-coded calendar one-hots.
3. **LSTM encoder** — two layers capture local temporal context.
4. **Hierarchical attention** — the sequence is split into weekly segments.
   Multi-head attention runs inside each segment, segment means are pooled, and
   a second multi-head attention exchanges information across segments. The
   global context is broadcast back to each timestep and fused with a GRN.
5. **Attention pooling** — a learned query produces per-day importance weights.
6. **Static covariates** — SKU, store and category embeddings are fused with the
   temporal representation.
7. **Multi-task heads** — separate demand and inventory quantile heads
   (p10/p50/p90) share the trunk.

The loss is an uncertainty-weighted multi-task pinball loss:

`L = sum_tasks( exp(-s_task) * pinball_task + s_task )`

where `s_task` is a learned log-variance (Kendall et al., 2018). This avoids
hand-tuning the sales/inventory trade-off. Checkpoints store architecture,
feature names, static vocabularies, temporal cardinalities and train-only
normalisation. Legacy checkpoints are rejected gracefully (`temporal_model_status`
in the API), never silently mis-loaded.

Training windows never cross store/SKU boundaries. The anchor split is
chronological (80/20 by anchor date), with early stopping. Inference reuses the
same `sequence_data.py` feature builder as training.

## Graph attention (`models/gnn.py`, `agents/product_graph.py`)
Edges combine:

- co-movement correlation of daily log-demand changes (0.60),
- partial correlation from the precision matrix (0.25),
- same-category affinity (0.15).

Partial correlation reduces spurious transitive edges; category affinity is a
weak prior. Edges are kept per node by top-k and threshold. The adjacency used
by the GNN is thresholded and normalised (self-loops + symmetric degree
normalisation), not the dense raw score matrix.

The GAT uses two multi-head attention layers with weighted adjacency masking,
residual connections and LayerNorm. Node features are trailing-window demand
mean/std/trend, inventory cover, price gap, promotion/holiday rates, web trend
and lead time. Targets are SKU-level demand summed across stores; the
orchestrator rescales to a store by that store's recent share. A small graph
smoothness prior encourages connected SKUs to receive similar forecasts.

The NumPy `propagate` method is the fallback when torch or the checkpoint is
unavailable. Graph adjustments are capped at ±10% and are advisory.

## LLM market intelligence (`agents/market_intelligence.py`)
Provider order:

1. Gemini (`GEMINI_API_KEY`),
2. OpenAI-compatible chat completions (`OPENAI_API_KEY`, optional base URL),
3. deterministic local lexicon.

Every result is normalised to a strict schema: `sentiment`, `score`,
`signals`, `summary`, `event_type`, `disruption_probability`, `demand_impact`,
`confidence`, `entities`, `source`. Bounds are enforced even if a provider
returns malformed JSON.

The local analyser handles negations ("no disruption"), intensifiers ("major",
"slight"), supply-chain event groups, demand-up/down terms, SKU/category
entities and bounded confidence. `MarketSignalStore` records documents and
aggregates them with exponential recency decay and confidence weighting. Signals
can be attached to a SKU, a category, both or neither.

In the orchestrator the text adjustment is:

`1 + clip(0.10 * demand_impact + 0.04 * sentiment, -0.12, 0.12) * confidence`

so even a maximally confident extreme headline moves the point forecast by at
most ±12%. Text disruption probability is combined with numeric anomaly risk.

## Anomaly detection (`agents/anomaly_agent.py`)
Two layers:

1. **Robust per-series features** — rolling 28-day median and MAD (with
   std/median-scale floors to avoid division by near-zero), stock-cover days,
   demand gap, inventory percentage change, short/long volatility ratio and a
   7-day CUSUM of sales z-scores.
2. **Multivariate Isolation Forest** — 150 trees on sales, inventory, price, web
   trend and the engineered features when at least 30 rows exist.

Detection combines `|z| >= threshold`, Isolation Forest flags supported by
`|z| >= 2.2`, stockouts, CUSUM level shifts and overstock with high z. Results
are classified into demand spike/collapse, inventory drawdown/buildup, stockout,
inventory glut, price shock, demand-signal spike or level shift, then assigned a
severity and recommended action. Scans are cached by dataset signature; the API
can scan a recent window without recomputing engineered features.

Risk for the forecast endpoint is a bounded 0–100 score from recent classified
anomalies, merged with text disruption probability. It is returned with drivers
and the latest anomaly, not just a label.

## Forecast fusion (`services/orchestrator.py`)
Per horizon:

- baseline direct demand, graph-propagated baseline (cap ±10%),
- TFT-MTL p50 (if available),
- GAT demand rescaled to store share (if available),
- weighted ensemble `0.55 / 0.30 / 0.15`, renormalised over available models,
- bounded text multiplier (cap ±12%),
- TFT p10/p90 bands (or ±20% fallback),
- inventory estimate from the TFT inventory head or baseline inventory model.

The response preserves the original fields (`forecasts`, `demand_units`,
`baseline_units`, `graph_adjustment_pct`, `inventory_recommendation`,
`related_products`) and adds component attribution, `temporal_p10/p90`,
`gnn_units`, attention explanations, market-signal aggregate and disruption
risk.

## External dataset adapters (`backend/app/data/`)
All sources are normalised to one long table: `date, store_id, sku_id,
category, price, promotion, holiday, web_trend, competitor_price, sales,
inventory, lead_time_days`. `schema.py` performs strict validation (required
columns, null keys, parseable dates, numeric sales/inventory/lead time) and
writes a sidecar manifest next to every prepared CSV.

`adapters.py` supports:

- **M5** — reads only selected stores/date window, melts only the top items,
  joins M5 calendar events and weekly sell prices. Missing inventory, promotion,
  competitor price and web trend are derived or zero and disclosed.
- **Favorita** — store/family/day source; each family becomes `FAMILY_<slug>`.
  Uses national non-transferred holidays and a stable family-level price proxy.
- **UCI Online Retail** — filters cancellations, non-product stock codes and
  bulk lines, aggregates country/stock-code/day, and uses the top countries as a
  store proxy because the dataset has no store id.
- **Generic UCI series** — date/value CSV with optional store/item/category
  columns; missing dates become zero-sales rows.

Derived inventory replays a simple order-up-to policy over observed sales and
the derived lead time. It is useful for exercising anomaly/replenishment paths,
not a claim about real stock. Country→store, family→SKU and lead-time proxies
are documented in the manifest.

## Explainability (`services/explainability.py`)
The default method is permutation importance: hold out recent history, predict
one horizon, shuffle one feature at a time and measure held-out MAE degradation.
It works for every sklearn-compatible baseline without extra dependencies.
When the optional `shap` package is installed, a TreeExplainer path is attempted
first and labelled `shap_tree`. Results include percentage importance, MAE
increase, correlation direction and an explicit note that importance is not
causal. Coded SKU/store/category identities can dominate importance because they
absorb cross-series level differences.

## Resilience simulator (`services/resilience.py`)
The default twin is supplier → single DC → store, built from the latest 28 days
of demand and latest inventory per store. Graph search is Dijkstra in plain
Python; node criticality is unweighted Brandes betweenness. Monte Carlo samples
independent edge disruptions per run, applies delay multipliers, demand shocks
and capacity reduction, and returns:

- service level and stockout probability,
- P50/P95 lead time, daily transport + holding + stockout + carbon cost,
- CO₂e per day and percentage deltas versus a no-shock baseline,
- critical-node risk scores and human-readable alerts.

Inventory position includes on-hand plus an `on_order_days` allowance so the
baseline scenario is not automatically in stockout. The what-if endpoint
evaluates a bounded delay × demand-shock grid (≤240 cells). This is a
scenario-discussion tool, not a capacitated network optimiser.

## Dashboard and API surface
The Streamlit dashboard consumes read-only overview endpoints (`/summary`,
`/trend`, `/history/{sku}`) plus the forecasting, anomaly, intelligence, graph,
explainability, resilience and metrics endpoints. GET responses are cached
briefly in the UI; mutations (forecast, scan, ingest, simulation) always hit the
API. The dashboard degrades gracefully when the neural checkpoints or torch are
unavailable and labels fallback modes explicitly. It has seven tabs: Overview,
Forecast, Anomalies, Market intelligence, Product graph, Resilience and Model
health. Model health shows the dataset manifest, derived fields and the
reproducible pipeline manifest.

`/summary` reports the latest inventory position, 28-day average demand and
stock-cover days per store/SKU. `/trend` returns daily portfolio totals, and
`/history/{sku}` returns recent observed rows for charting. These endpoints only
read the in-memory dataset; they do not mutate model state.

On startup the API validates the dataset schema (required, null and numeric
columns) and refits the baseline/graph in memory when the CSV is newer than the
saved artifacts, so regenerated demo data cannot silently reuse a stale model.
Persisting the refit still requires rerunning `scripts/train.py`.

## Evaluation caveats
- Synthetic data cannot establish real-world accuracy or the PDF's proposed
  15–20% WMAPE improvement.
- The baseline evaluation scores only pairs whose target date is strictly after
  the training cutoff, using multiple recent origins. It is still a modest
  snapshot; serious evaluation needs rolling-origin backtests over many origins,
  stores and replenishment decisions.
- `evaluation.json` includes a weekly seasonal-naive benchmark
  (`naive_MAE`, `skill_vs_naive_pct`). A model that does not beat it is not
  adding value. The benchmark is simple by design; it is not a tuned competitor.
- `pipeline_manifest.json` records dataset SHA-256, environment versions,
  training cutoff and metrics so a run can be reproduced. It does not pin
  container images or lock dependencies.
- Neural validation metrics are stored in each checkpoint and printed by
  `scripts/evaluate.py`; do not compare them to the tabular snapshot evaluation
  without matching origins, aggregation levels and preprocessing.
- The GAT is trained on aggregated SKU demand. Store-level results are scaled,
  not independently modelled.

## Operational hardening before real deployment
Add data contracts, feature store, authentication/RBAC, secrets management, PII
minimisation, model registry, alert routing, supplier lead-time distributions,
MOQ/case-pack constraints, expiry/perishability, multi-echelon inventory
optimisation and rolling-origin backtesting. Calibrate anomaly thresholds and
quantile coverage per series. Review every LLM provider for data-processing and
retention terms before sending internal text.

## Upstream repository review
Two public repositories informed this implementation:

- `Smit-Parekh/deep-demand-forecast-retail` contains only `README.md` and
  `LICENSE` — no runnable code. Its ideas (TFT-style demand forecasting, model
  explainability, reproducible evaluation/MLOps) were implemented natively in
  DemandCast AI; nothing was copied.
- `AquarlisPrime/AI-Driven-Forecast-Resilience-Simulator-for-Supply-Chain` is a
  single Streamlit prototype using Prophet/XGBoost/LSTM, SHAP, NetworkX/PyVis,
  Monte Carlo disruptions, cost/emissions metrics and what-if analysis. Its
  concepts were reimplemented as FastAPI services and a dashboard tab using
  plain Python/NumPy graph search and sampling. No code or reported results were
  copied, and its vendor/model assumptions are not presented as validated.
