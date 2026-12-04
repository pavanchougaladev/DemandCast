"""DemandCast AI — Streamlit decision-support dashboard."""
from __future__ import annotations

import html
import math
import os

import pandas as pd
import plotly.graph_objects as go
import requests
import streamlit as st
from plotly.subplots import make_subplots

API = os.getenv("API_URL", "http://127.0.0.1:8000").rstrip("/")
PUBLIC_API = os.getenv("PUBLIC_API_URL", API).rstrip("/")
TIMEOUT = int(os.getenv("API_TIMEOUT", "60"))
HORIZON_OPTIONS = [7, 14, 28, 56]

PALETTE = {
    "indigo": "#4f46e5",
    "sky": "#0284c7",
    "emerald": "#059669",
    "amber": "#d97706",
    "rose": "#e11d48",
    "slate": "#64748b",
    "grid": "rgba(148, 163, 184, 0.18)",
}
RISK_COLORS = {
    "low": PALETTE["emerald"],
    "medium": PALETTE["amber"],
    "high": "#ea580c",
    "critical": PALETTE["rose"],
}
SEVERITY_BG = {
    "normal": "#f8fafc",
    "low": "#ecfdf5",
    "medium": "#fffbeb",
    "high": "#fff7ed",
    "critical": "#fff1f2",
}

st.set_page_config(
    page_title="DemandCast AI · Demand Intelligence",
    page_icon="📦",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    html, body, [data-testid="stAppViewContainer"] {
        font-family: "Inter", -apple-system, BlinkMacSystemFont, "Segoe UI",
                     Roboto, Helvetica, Arial, sans-serif;
        color: #0f172a;
    }
    .block-container { max-width: 1500px; padding-top: 1.1rem; padding-bottom: 2.5rem; }
    .dc-hero {
        display: flex; justify-content: space-between; align-items: center;
        gap: 1.2rem; padding: 1.55rem 1.8rem; border-radius: 20px;
        background: linear-gradient(118deg, #0f172a 0%, #1e293b 58%, #3730a3 100%);
        color: #f8fafc; box-shadow: 0 24px 50px -30px rgba(15, 23, 42, 0.85);
    }
    .dc-hero h1 {
        margin: 0; font-size: 2.05rem; line-height: 1.05; letter-spacing: -0.035em;
        font-weight: 750;
    }
    .dc-hero .accent { color: #a5b4fc; }
    .dc-eyebrow {
        text-transform: uppercase; letter-spacing: 0.19em; font-size: 0.68rem;
        color: #c7d2fe; font-weight: 650; margin-bottom: 0.35rem;
    }
    .dc-sub { margin: 0.45rem 0 0; color: #cbd5e1; font-size: 0.92rem; }
    .dc-status-wrap {
        display: flex; flex-wrap: wrap; gap: 0.4rem; justify-content: flex-end;
        max-width: 430px;
    }
    .dc-chip {
        border: 1px solid rgba(148, 163, 184, 0.35);
        background: rgba(15, 23, 42, 0.38); padding: 0.34rem 0.62rem;
        border-radius: 999px; font-size: 0.71rem; color: #e2e8f0;
        white-space: nowrap; font-weight: 550;
    }
    .dc-chip.ok { border-color: rgba(74, 222, 128, 0.55); color: #bbf7d0; }
    .dc-chip.warn { border-color: rgba(251, 191, 36, 0.55); color: #fde68a; }
    .dc-section {
        margin: 1.15rem 0 0.45rem; font-size: 1.02rem; font-weight: 700;
        letter-spacing: -0.01em; color: #0f172a;
    }
    .dc-muted { color: #64748b; font-size: 0.84rem; }
    .dc-empty {
        border: 1px dashed #cbd5e1; border-radius: 16px; padding: 2.2rem 1.5rem;
        text-align: center; color: #64748b; background: #f8fafc;
    }
    .dc-empty strong { color: #334155; }
    div[data-testid="stMetric"] {
        background: #ffffff; border: 1px solid #e2e8f0; border-radius: 15px;
        padding: 0.8rem 1rem;
        box-shadow: 0 10px 28px -24px rgba(15, 23, 42, 0.45);
    }
    div[data-testid="stMetricLabel"] { color: #64748b; }
    div[data-testid="stMetricValue"] { color: #0f172a; font-weight: 700; }
    .dc-footer {
        margin-top: 2rem; padding-top: 1rem; border-top: 1px solid #e2e8f0;
        color: #94a3b8; font-size: 0.76rem; line-height: 1.5;
    }
    .stTabs [data-baseweb="tab-list"] { gap: 0.35rem; }
    .stTabs [data-baseweb="tab"] {
        background: #f8fafc; border-radius: 10px 10px 0 0;
        padding: 0.5rem 0.95rem; font-weight: 600; color: #475569;
    }
    .stTabs [aria-selected="true"] { background: #eef2ff; color: #3730a3; }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data(ttl=20, show_spinner=False)
def fetch_json(path: str, params: tuple | None = None):
    response = requests.get(
        API + path,
        params=dict(params) if params else None,
        timeout=20,
    )
    response.raise_for_status()
    return response.json()


def get_json(path: str, **params):
    key = tuple(sorted((name, value) for name, value in params.items()
                       if value is not None))
    return fetch_json(path, key or None)


def post_json(path: str, payload=None, params=None):
    response = requests.post(API + path, json=payload, params=params,
                             timeout=TIMEOUT)
    if not response.ok:
        try:
            detail = response.json().get("detail", response.text)
        except Exception:
            detail = response.text
        raise RuntimeError(f"{response.status_code} · {detail}")
    return response.json()


def chip(label: str, ok: bool, detail: str = "") -> str:
    css = "ok" if ok else "warn"
    title = f' title="{html.escape(detail)}"' if detail else ""
    return f'<span class="dc-chip {css}"{title}>{html.escape(label)}</span>'


def style_figure(fig, height: int = 380, legend: bool = True):
    fig.update_layout(
        height=height,
        margin=dict(l=8, r=8, t=46, b=8),
        template="plotly_white",
        font=dict(family="Inter, system-ui, sans-serif", size=12,
                  color="#334155"),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        hovermode="x unified",
        legend=(dict(orientation="h", yanchor="bottom", y=1.02, x=0,
                     font=dict(size=11)) if legend else dict()),
    )
    fig.update_xaxes(showgrid=False)
    fig.update_yaxes(gridcolor=PALETTE["grid"], zeroline=False)
    return fig


def risk_gauge(score: float, level: str, title: str = "Disruption risk"):
    color = RISK_COLORS.get(str(level).lower(), PALETTE["slate"])
    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=float(score),
        number={"suffix": " / 100", "font": {"size": 28}},
        gauge={
            "axis": {"range": [0, 100], "tickwidth": 0},
            "bar": {"color": color, "thickness": 0.28},
            "bgcolor": "rgba(226, 232, 240, 0.5)",
            "steps": [
                {"range": [0, 30], "color": "rgba(16, 185, 129, 0.10)"},
                {"range": [30, 50], "color": "rgba(245, 158, 11, 0.12)"},
                {"range": [50, 70], "color": "rgba(249, 115, 22, 0.12)"},
                {"range": [70, 100], "color": "rgba(225, 29, 72, 0.12)"},
            ],
        },
    ))
    fig.update_layout(
        height=235, margin=dict(l=22, r=22, t=42, b=8),
        paper_bgcolor="rgba(0,0,0,0)",
        title=dict(text=title, x=0.5, font=dict(size=13, color="#475569")),
    )
    return fig


def portfolio_trend_figure(frame: pd.DataFrame):
    frame = frame.sort_values("date")
    frame["sales_7d"] = frame["sales"].rolling(7, min_periods=1).mean()
    fig = make_subplots(specs=[[{"secondary_y": True}]])
    fig.add_trace(
        go.Scatter(x=frame["date"], y=frame["sales"], name="Units sold",
                   fill="tozeroy", line=dict(color=PALETTE["indigo"], width=2),
                   fillcolor="rgba(79, 70, 229, 0.10)"),
        secondary_y=False)
    fig.add_trace(
        go.Scatter(x=frame["date"], y=frame["sales_7d"],
                   name="7-day average", line=dict(color=PALETTE["sky"],
                                                   width=1.6, dash="dash")),
        secondary_y=False)
    fig.add_trace(
        go.Scatter(x=frame["date"], y=frame["inventory"],
                   name="Inventory on hand",
                   line=dict(color=PALETTE["amber"], width=2, dash="dot")),
        secondary_y=True)
    fig.update_yaxes(title_text="Units sold", secondary_y=False)
    fig.update_yaxes(title_text="Inventory", secondary_y=True,
                     gridcolor="rgba(0,0,0,0)")
    return style_figure(fig, height=360)


def category_figure(frame: pd.DataFrame):
    grouped = (frame.groupby("category", as_index=False)
               .agg(avg_daily_sales=("avg_daily_sales_28d", "sum"),
                    skus=("sku_id", "nunique"))
               .sort_values("avg_daily_sales"))
    colors = [PALETTE["indigo"], PALETTE["sky"], PALETTE["emerald"],
              PALETTE["amber"], PALETTE["rose"]]
    fig = go.Figure(go.Bar(
        x=grouped["avg_daily_sales"], y=grouped["category"],
        orientation="h", marker_color=colors[:len(grouped)],
        text=grouped["skus"].map(lambda n: f"{n} SKUs"),
        textposition="outside", cliponaxis=False,
        hovertemplate="%{y}<br>%{x:,.0f} units/day<extra></extra>"))
    fig.update_layout(xaxis_title="Average units / day",
                      yaxis_title=None, showlegend=False)
    return style_figure(fig, height=360, legend=False)


def forecast_figure(history: pd.DataFrame | None, result: dict):
    forecast = pd.DataFrame(result["forecasts"]).sort_values("horizon_days")
    as_of = pd.Timestamp(result["as_of"])
    fig = go.Figure()

    last_actual = None
    if history is not None and not history.empty and "sales" in history:
        hist = history.copy()
        hist["date"] = pd.to_datetime(hist["date"])
        hist = hist.sort_values("date")
        last_actual = float(hist["sales"].iloc[-1])
        hist["sales_7d"] = hist["sales"].rolling(7, min_periods=1).mean()
        fig.add_trace(go.Scatter(
            x=hist["date"], y=hist["sales"], name="Observed sales",
            line=dict(color="#94a3b8", width=1.8),
            hovertemplate="%{x|%d %b}<br>%{y:,.0f} units<extra></extra>"))
        fig.add_trace(go.Scatter(
            x=hist["date"], y=hist["sales_7d"], name="7-day average",
            line=dict(color="rgba(79, 70, 229, 0.55)", width=1.4, dash="dot"),
            hoverinfo="skip"))

    dates = as_of + pd.to_timedelta(forecast["horizon_days"], unit="D")
    anchor = last_actual if last_actual is not None else float(
        forecast["demand_units"].iloc[0])
    band_x = [as_of] + list(dates)
    band_low = [anchor] + list(forecast["demand_p10"].astype(float))
    band_high = [anchor] + list(forecast["demand_p90"].astype(float))
    fig.add_trace(go.Scatter(
        x=band_x + band_x[::-1], y=band_high + band_low[::-1],
        fill="toself", fillcolor="rgba(79, 70, 229, 0.12)",
        line=dict(width=0), name="p10–p90 band", hoverinfo="skip"))

    line_x = [as_of] + list(dates)
    fig.add_trace(go.Scatter(
        x=line_x, y=[anchor] + list(forecast["demand_units"].astype(float)),
        name="Ensemble forecast", mode="lines+markers",
        line=dict(color=PALETTE["indigo"], width=3),
        marker=dict(size=7, color=PALETTE["indigo"]),
        hovertemplate="%{x|%d %b}<br>%{y:,.0f} units<extra></extra>"))

    for column, label, color, dash in [
        ("baseline_units", "Baseline", PALETTE["sky"], "dash"),
        ("temporal_p50_units", "TFT-MTL p50", PALETTE["emerald"], "dot"),
        ("gnn_units", "GAT", PALETTE["amber"], "dashdot"),
    ]:
        if column not in forecast or forecast[column].isna().all():
            continue
        fig.add_trace(go.Scatter(
            x=dates, y=forecast[column], name=label, mode="lines+markers",
            line=dict(color=color, width=1.6, dash=dash),
            marker=dict(size=5), connectgaps=False))

    fig.add_vline(x=as_of, line_width=1, line_dash="dot",
                  line_color="#cbd5e1")
    fig.add_annotation(x=as_of, y=1.02, yref="paper", text="Forecast origin",
                       showarrow=False, xanchor="left",
                       font=dict(size=10, color="#64748b"))
    fig.update_layout(xaxis_title=None, yaxis_title="Units")
    return style_figure(fig, height=420)


def attribution_figure(forecast: pd.DataFrame):
    labels = [f"{int(h)}d" for h in forecast["horizon_days"]]
    fig = go.Figure()
    fig.add_trace(go.Bar(
        x=labels, y=forecast["graph_adjustment_pct"],
        name="Graph propagation", marker_color=PALETTE["sky"],
        hovertemplate="%{x}<br>%{y:+.2f}%<extra></extra>"))
    fig.add_trace(go.Bar(
        x=labels, y=forecast["sentiment_adjustment_pct"],
        name="Text signal", marker_color=PALETTE["emerald"],
        hovertemplate="%{x}<br>%{y:+.2f}%<extra></extra>"))
    fig.update_layout(barmode="group", xaxis_title=None,
                      yaxis_title="Applied adjustment (%)",
                      showlegend=True)
    fig.update_yaxes(ticksuffix="%")
    return style_figure(fig, height=260)


def graph_network_figure(payload: dict):
    center = str(payload.get("sku_id", "SKU"))
    neighbors = payload.get("neighbors", []) or []
    fig = go.Figure()
    if not neighbors:
        fig.add_annotation(text="No accepted graph edges for this SKU",
                           showarrow=False, font=dict(color="#64748b"))
        return style_figure(fig, height=380, legend=False)
    max_weight = max(float(item.get("weight", 0)) for item in neighbors) or 1.0
    points = []
    for index, item in enumerate(neighbors):
        angle = (2 * math.pi * index / len(neighbors)) - math.pi / 2
        points.append((item, math.cos(angle), math.sin(angle)))
        weight = float(item.get("weight", 0))
        width = 1.5 + 4.0 * (weight / max_weight)
        fig.add_trace(go.Scatter(
            x=[0, math.cos(angle)], y=[0, math.sin(angle)],
            mode="lines", line=dict(color="rgba(100, 116, 139, 0.45)",
                                    width=width),
            hoverinfo="skip", showlegend=False))
    fig.add_trace(go.Scatter(
        x=[0], y=[0], mode="markers+text", text=[center],
        textposition="middle center", textfont=dict(color="white", size=10),
        marker=dict(size=52, color=PALETTE["indigo"],
                    line=dict(color="white", width=2)),
        name="Selected SKU", hoverinfo="skip"))
    fig.add_trace(go.Scatter(
        x=[point[1] for point in points], y=[point[2] for point in points],
        mode="markers+text", text=[str(point[0].get("sku_id")) for point in points],
        textposition="bottom center", textfont=dict(size=10, color="#334155"),
        marker=dict(size=34, color=PALETTE["sky"],
                    line=dict(color="white", width=2)),
        customdata=[[float(point[0].get("weight", 0)),
                     ", ".join(point[0].get("relation", []))]
                    for point in points],
        hovertemplate="%{text}<br>edge weight %{customdata[0]:.3f}"
                      "<br>%{customdata[1]}<extra></extra>",
        name="Related SKUs"))
    fig.update_xaxes(visible=False)
    fig.update_yaxes(visible=False, scaleanchor="x", scaleratio=1)
    fig.update_layout(showlegend=False)
    return style_figure(fig, height=380, legend=False)


def importance_figure(rows: list[dict]):
    """Horizontal feature-importance bars with direction-aware colours."""
    frame = pd.DataFrame(rows)
    if frame.empty:
        fig = go.Figure()
        fig.add_annotation(text="No attribution rows returned.",
                           showarrow=False, font=dict(color="#64748b"))
        return style_figure(fig, height=300, legend=False)
    frame = frame.iloc[::-1]
    colors = [
        PALETTE["indigo"] if value >= 0 else PALETTE["rose"]
        for value in frame.get("correlation", pd.Series(0, index=frame.index))
    ]
    fig = go.Figure(go.Bar(
        x=frame["importance_pct"], y=frame["label"], orientation="h",
        marker_color=colors, cliponaxis=False,
        text=frame["importance_pct"].map(lambda value: f"{value:.1f}%"),
        textposition="outside",
        customdata=[
            [row.get("direction", ""), row.get("mae_increase", 0)]
            for row in frame.to_dict("records")],
        hovertemplate=("%{y}<br>%{x:.2f}% of importance<br>"
                       "%{customdata[0]}<br>MAE +%{customdata[1]:.3f}"
                       "<extra></extra>")))
    fig.update_layout(xaxis_title="Share of permutation importance (%)",
                      yaxis_title=None, showlegend=False)
    fig.update_xaxes(ticksuffix="%")
    return style_figure(fig, height=max(300, 46 * len(frame)), legend=False)


def resilience_network_figure(payload: dict, risk: dict | None = None):
    """Two-tier supplier -> DC -> store view with risk-scaled markers."""
    nodes = payload.get("nodes", []) or []
    edges = payload.get("edges", []) or []
    if not nodes:
        fig = go.Figure()
        fig.add_annotation(text="No network nodes available.",
                           showarrow=False, font=dict(color="#64748b"))
        return style_figure(fig, height=330, legend=False)

    groups: dict[str, list[dict]] = {}
    for node in nodes:
        groups.setdefault(str(node.get("type", "node")), []).append(node)
    for group in groups.values():
        group.sort(key=lambda item: str(item.get("id")))

    position: dict[str, tuple[float, float]] = {}
    x_by_type = {"supplier": 0.0, "warehouse": 1.0, "store": 2.0}
    fallback = 1.0
    for node_type, group in groups.items():
        x = x_by_type.get(node_type, fallback)
        if node_type not in x_by_type:
            fallback += 0.5
        count = len(group)
        for index, node in enumerate(group):
            y = (index - (count - 1) / 2) * 1.1 if count > 1 else 0.0
            position[node["id"]] = (x, y)

    fig = go.Figure()
    risk = risk or {}
    for edge in edges:
        source = position.get(edge["source"])
        target = position.get(edge["target"])
        if not source or not target:
            continue
        fig.add_trace(go.Scatter(
            x=[source[0], target[0]], y=[source[1], target[1]],
            mode="lines",
            line=dict(color="rgba(100, 116, 139, 0.45)",
                      width=1.2 + min(float(edge.get("transit_days", 1)), 14) / 6),
            hoverinfo="skip", showlegend=False))

    palette = {"supplier": PALETTE["emerald"], "warehouse": PALETTE["amber"],
               "store": PALETTE["indigo"]}
    for node_type, group in groups.items():
        xs, ys, texts, custom = [], [], [], []
        for node in group:
            xs.append(position[node["id"]][0])
            ys.append(position[node["id"]][1])
            texts.append(str(node.get("name") or node["id"]))
            info = risk.get(node["id"], {})
            custom.append([
                node_type, float(node.get("inventory", 0) or 0),
                float(node.get("daily_demand", 0) or 0),
                float(info.get("risk_score", 0) or 0),
                float(info.get("centrality", 0) or 0),
            ])
        fig.add_trace(go.Scatter(
            x=xs, y=ys, mode="markers+text", text=texts,
            textposition="bottom center", textfont=dict(size=9, color="#334155"),
            marker=dict(size=34, color=palette.get(node_type, PALETTE["slate"]),
                        line=dict(color="white", width=2)),
            customdata=custom,
            hovertemplate=("%{text}<br>%{customdata[0]}<br>"
                           "inventory %{customdata[1]:,.0f}<br>"
                           "daily demand %{customdata[2]:,.0f}<br>"
                           "risk %{customdata[3]:.1f} · centrality "
                           "%{customdata[4]:.3f}<extra></extra>"),
            name=node_type.title()))
    fig.update_xaxes(visible=False, range=[-0.4, 2.4])
    fig.update_yaxes(visible=False, scaleanchor="x", scaleratio=1)
    fig.update_layout(showlegend=True)
    return style_figure(fig, height=400)


def histogram_figure(distribution: dict, title: str, color: str):
    bins = distribution.get("bins", [])
    counts = distribution.get("counts", [])
    fig = go.Figure(go.Bar(
        x=bins[:-1] if len(bins) == len(counts) + 1 else list(range(len(counts))),
        y=counts, marker_color=color, name=title,
        hovertemplate="%{x:.2f}<br>%{y} runs<extra></extra>"))
    fig.update_layout(title=dict(text=title, x=0.02, font=dict(size=12)),
                      xaxis_title=None, yaxis_title="Simulated runs",
                      showlegend=False, bargap=0.04)
    return style_figure(fig, height=240, legend=False)


def styled_anomalies(frame: pd.DataFrame):
    if "severity" not in frame:
        return frame

    def colour(column):
        if column.name != "severity":
            return [""] * len(column)
        return [f"background-color: {SEVERITY_BG.get(str(v), '#ffffff')}"
                for v in column]

    return frame.style.apply(colour, axis=0)


# ---------------------------------------------------------------------------
# Bootstrap
try:
    metrics = get_json("/metrics")
    catalog = get_json("/catalog")
    summary_payload = get_json("/summary")
except Exception as exc:  # API is not running
    st.markdown(
        '<div class="dc-empty"><strong>API is not reachable.</strong><br>'
        "Start it with <code>uvicorn backend.app.main:app --reload</code> "
        "and refresh this page.</div>",
        unsafe_allow_html=True,
    )
    st.caption(f"API target: {API} · {exc}")
    st.stop()

temporal_ok = bool(metrics.get("temporal_model_available"))
gnn_ok = bool(metrics.get("gnn_model_available"))

st.markdown(
    f"""
    <div class="dc-hero">
      <div>
        <div class="dc-eyebrow">Demand intelligence platform</div>
        <h1>DemandCast <span class="accent">AI</span></h1>
        <p class="dc-sub">Multi-horizon forecasting · graph attention · market
        signals · supply-chain risk</p>
      </div>
      <div class="dc-status-wrap">
        {chip("API online", True)}
        {chip("TFT-MTL loaded" if temporal_ok else "TFT-MTL fallback",
              temporal_ok, metrics.get("temporal_model_status") or "")}
        {chip("GAT loaded" if gnn_ok else "GAT fallback", gnn_ok,
              metrics.get("gnn_model_status") or "")}
      </div>
    </div>
    """,
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------------
# Sidebar controls
with st.sidebar:
    st.markdown('<div class="dc-section">Forecast controls</div>',
                unsafe_allow_html=True)
    sku = st.selectbox("Product / SKU", catalog["skus"])
    store = st.selectbox("Store", catalog["stores"])
    horizons = st.multiselect("Forecast horizons (days)", HORIZON_OPTIONS,
                              default=[7, 14, 28])
    context_text = st.text_area(
        "News / social context (optional)", height=96,
        placeholder="Example: Viral social post drives a demand surge; "
                    "port strike may delay replenishment.")
    run = st.button("Run forecast", type="primary", width="stretch")

    if run:
        st.session_state.pop("forecast_error", None)
        if not horizons:
            st.session_state["forecast_error"] = "Select at least one horizon."
        else:
            with st.spinner("Scoring demand, graph and text signals…"):
                try:
                    result = post_json(
                        "/forecast",
                        {"sku_id": sku, "store_id": store,
                         "horizons": sorted(horizons),
                         "text": (context_text or "").strip() or None})
                    st.session_state["forecast_payload"] = {
                        "result": result, "sku": sku, "store": store,
                        "horizons": sorted(horizons),
                        "context": (context_text or "").strip(),
                    }
                except Exception as exc:
                    st.session_state["forecast_error"] = str(exc)

    error = st.session_state.get("forecast_error")
    if error:
        st.error(error)

    st.divider()
    st.markdown('<div class="dc-section">Workspace</div>',
                unsafe_allow_html=True)
    st.caption(f"API · {PUBLIC_API}")
    if st.button("Refresh cached data", width="stretch"):
        st.cache_data.clear()
        st.rerun()
    st.link_button("Open API documentation", f"{PUBLIC_API}/docs",
                   width="stretch")
    st.divider()
    st.caption("Graph and text adjustments are bounded and advisory. They "
               "never auto-place purchase orders.")

# ---------------------------------------------------------------------------
# Top-line metrics
kpis = st.columns(5)
kpis[0].metric("Historical rows", f"{metrics.get('rows', 0):,}")
kpis[1].metric("Active SKUs", f"{metrics.get('sku_count', 0):,}")
kpis[2].metric("Stores", f"{metrics.get('store_count', 0):,}")
kpis[3].metric("Graph edges", f"{metrics.get('graph_edges', 0):,}")
kpis[4].metric("Signal documents", f"{metrics.get('signal_documents', 0):,}")

overview_tab, forecast_tab, anomaly_tab, intel_tab, graph_tab, resilience_tab, \
    model_tab = st.tabs([
        "Overview", "Forecast", "Anomalies", "Market intelligence",
        "Product graph", "Resilience", "Model health"])

# ---------------------------------------------------------------------------
# Overview
with overview_tab:
    summary = pd.DataFrame(summary_payload.get("items", []))
    if not summary.empty:
        summary["date"] = pd.to_datetime(summary["date"], errors="coerce")
        try:
            trend = pd.DataFrame(get_json("/trend", days=180).get("items", []))
            trend["date"] = pd.to_datetime(trend["date"], errors="coerce")
        except Exception:
            trend = pd.DataFrame()

        avg_daily = summary["avg_daily_sales_28d"].sum()
        low_stock = (summary["stock_cover_days"]
                     < summary["lead_time_days"]).sum()
        avg_cover = summary["stock_cover_days"].replace(
            [float("inf"), float("-inf")], float("nan")).dropna().mean()
        cards = st.columns(4)
        cards[0].metric("Portfolio demand", f"{avg_daily:,.0f} units/day")
        cards[1].metric("Low-stock positions", f"{int(low_stock):,}",
                        help="Cover below the SKU's supplier lead time.")
        cards[2].metric("Average stock cover",
                        f"{avg_cover:,.1f} days" if pd.notna(avg_cover) else "—")
        cards[3].metric("Categories",
                        f"{summary['category'].nunique() if 'category' in summary else 0:,}")

        if not trend.empty:
            st.markdown('<div class="dc-section">Portfolio demand & '
                        'inventory</div>', unsafe_allow_html=True)
            st.plotly_chart(portfolio_trend_figure(trend), width="stretch",
                            config={"displayModeBar": False})

        left, right = st.columns([1.15, 1])
        with left:
            st.markdown('<div class="dc-section">Demand by category</div>',
                        unsafe_allow_html=True)
            st.plotly_chart(category_figure(summary), width="stretch",
                            config={"displayModeBar": False})
        with right:
            st.markdown('<div class="dc-section">Inventory watchlist</div>',
                        unsafe_allow_html=True)
            watch = summary.sort_values("stock_cover_days").head(12)[
                ["store_id", "sku_id", "category", "inventory",
                 "avg_daily_sales_28d", "stock_cover_days", "lead_time_days"]]
            st.dataframe(
                watch, width="stretch", hide_index=True,
                column_config={
                    "store_id": "Store",
                    "sku_id": "SKU",
                    "category": "Category",
                    "inventory": st.column_config.NumberColumn(
                        "Inventory", format="%d"),
                    "avg_daily_sales_28d": st.column_config.NumberColumn(
                        "28d demand/day", format="%.1f"),
                    "stock_cover_days": st.column_config.ProgressColumn(
                        "Stock cover", format="%.0f d", min_value=0,
                        max_value=90),
                    "lead_time_days": st.column_config.NumberColumn(
                        "Lead time", format="%d d"),
                })
            st.caption("Lowest cover positions first. Validate MOQs, shelf life "
                       "and supplier constraints before ordering.")
    else:
        st.info("No summary data available.")

# ---------------------------------------------------------------------------
# Forecast
with forecast_tab:
    payload = st.session_state.get("forecast_payload")
    if not payload:
        st.markdown(
            '<div class="dc-empty"><strong>No forecast generated yet.</strong>'
            "<br>Choose a SKU, store and horizons in the sidebar, then run a "
            "forecast.</div>",
            unsafe_allow_html=True,
        )
    else:
        result = payload["result"]
        forecast = pd.DataFrame(result["forecasts"]).sort_values("horizon_days")
        primary = forecast[forecast["horizon_days"] == 28]
        if primary.empty:
            primary = forecast.iloc[[-1]]
        primary = primary.iloc[0]
        risk = result.get("disruption_risk", {})
        inventory = result.get("inventory_recommendation", {})
        signal = result.get("market_signals", {})

        st.markdown(
            f'<div class="dc-section">{html.escape(result["sku_id"])} · '
            f'{html.escape(result["store_id"])} · '
            f'{html.escape(str(result.get("category") or "uncategorised"))}'
            f'</div>', unsafe_allow_html=True)
        st.caption(f"As of {result.get('as_of')} · Primary horizon "
                   f"{int(primary['horizon_days'])} days · "
                   f"Current inventory {result.get('current_inventory', 0):,} units")
        st.caption("Horizon values are predicted demand on the horizon day. "
                   "Inventory recommendations convert the horizon nearest the "
                   "supplier lead time into lead-time demand.")

        hero_metrics = st.columns(5)
        hero_metrics[0].metric(
            f"Day-{int(primary['horizon_days'])} demand",
            f"{primary['demand_units']:,.0f} units/day")
        hero_metrics[1].metric(
            "Disruption risk",
            f"{str(risk.get('level', 'low')).title()} · {risk.get('score', 0)}")
        hero_metrics[2].metric("Recommended order",
                               f"{inventory.get('recommended_order_qty', 0):,} units")
        hero_metrics[3].metric("Reorder point",
                               f"{inventory.get('reorder_point', 0):,.0f}")
        hero_metrics[4].metric("Stockout risk",
                               str(inventory.get("stockout_risk", "—")).title())

        try:
            history_payload = get_json(
                f"/history/{result['sku_id']}",
                store_id=result["store_id"], days=120)
            history = pd.DataFrame(history_payload.get("items", []))
        except Exception:
            history = None

        chart_col, gauge_col = st.columns([2.25, 1])
        with chart_col:
            st.plotly_chart(forecast_figure(history, result), width="stretch",
                            config={"displayModeBar": False})
        with gauge_col:
            st.plotly_chart(
                risk_gauge(risk.get("score", 0), risk.get("level", "low")),
                width="stretch", config={"displayModeBar": False})
            st.caption(f"Text signal source: "
                       f"{signal.get('source', 'none')} · "
                       f"Adjustment {signal.get('applied_multiplier_pct', 0):+.2f}%")

        left, right = st.columns([1.2, 1])
        with left:
            st.markdown('<div class="dc-section">Adjustment attribution</div>',
                        unsafe_allow_html=True)
            st.plotly_chart(attribution_figure(forecast), width="stretch",
                            config={"displayModeBar": False})
        with right:
            st.markdown('<div class="dc-section">Risk drivers</div>',
                        unsafe_allow_html=True)
            drivers = risk.get("drivers") or []
            if drivers:
                for driver in drivers:
                    st.markdown(f"- {driver}")
            else:
                st.caption("No recent numeric anomaly drivers.")
            latest = risk.get("latest_anomaly")
            if latest:
                st.caption(
                    f"Latest anomaly {latest.get('date')} · "
                    f"{latest.get('severity')} · {latest.get('reason')}")
            st.caption(f"Recent anomalies: {risk.get('recent_anomaly_count', 0)}")

        display = forecast.rename(columns={
            "horizon_days": "Horizon (d)",
            "demand_units": "Ensemble",
            "baseline_units": "Baseline",
            "graph_adjusted_units": "Graph-adj.",
            "graph_adjustment_pct": "Graph %",
            "temporal_p50_units": "TFT p50",
            "gnn_units": "GAT",
            "baseline_model_horizon": "Baseline model (d)",
            "sentiment_adjustment_pct": "Text %",
            "demand_p10": "p10",
            "demand_p90": "p90",
            "inventory_estimate": "Inventory est.",
            "disruption_risk": "Risk",
        })
        with st.expander("Forecast detail", expanded=True):
            st.dataframe(display, width="stretch", hide_index=True)

        quantiles = result.get("temporal_quantile_forecasts")
        if quantiles:
            with st.expander("TFT-MTL probabilistic bands (p10 / p50 / p90)"):
                st.dataframe(pd.DataFrame(quantiles), width="stretch",
                             hide_index=True)

        attention = result.get("temporal_attention_explanation")
        if attention:
            with st.expander("TFT-MTL attention explanation"):
                c1, c2 = st.columns(2)
                c1.markdown("**Top variables**")
                c1.dataframe(pd.DataFrame(attention.get("top_features", [])),
                             width="stretch", hide_index=True)
                c2.markdown("**Most attended days**")
                c2.dataframe(pd.DataFrame(attention.get("top_dates", [])),
                             width="stretch", hide_index=True)
                if attention.get("temporal_embedding_importance"):
                    st.markdown("**Calendar-embedding importance**")
                    st.dataframe(
                        pd.DataFrame(attention["temporal_embedding_importance"]),
                        width="stretch", hide_index=True)

        with st.expander("Why this forecast? Baseline feature attribution"):
            st.caption("Permutation importance re-scores held-out history after "
                       "shuffling one feature at a time. It explains what the "
                       "baseline model relies on; it is not causal.")
            explain_key = f"explain_{result['sku_id']}_{result['store_id']}"
            if st.button("Compute attribution", key=f"btn_{explain_key}"):
                try:
                    st.session_state[explain_key] = post_json("/explain", {
                        "sku_id": result["sku_id"],
                        "store_id": result["store_id"],
                        "horizon": int(primary["horizon_days"]),
                        "top_k": 10,
                    })
                except Exception as exc:
                    st.error(f"Attribution failed: {exc}")
            explanation = st.session_state.get(explain_key)
            if (explanation
                    and explanation.get("sku_id") == result["sku_id"]
                    and explanation.get("store_id") == result["store_id"]):
                st.caption(
                    f"Horizon {explanation.get('horizon_used')}d · scope "
                    f"{explanation.get('scope')} · {explanation.get('rows')} "
                    f"rows · method {explanation.get('method')} · baseline MAE "
                    f"{explanation.get('baseline_mae')}")
                st.plotly_chart(
                    importance_figure(explanation.get("features", [])),
                    width="stretch", config={"displayModeBar": False})
                st.dataframe(pd.DataFrame(explanation.get("features", [])),
                             width="stretch", hide_index=True)
                for note in explanation.get("notes", []):
                    st.caption(note)

        with st.expander("Graph neighbours & GAT attention"):
            neighbors = result.get("graph_neighbors", [])
            if neighbors:
                st.dataframe(pd.DataFrame(neighbors), width="stretch",
                             hide_index=True)
            else:
                st.caption("No accepted graph neighbours for this SKU.")
            gnn_attention = result.get("gnn_neighbor_attention")
            if gnn_attention:
                st.markdown("**GAT neighbour attention**")
                st.dataframe(pd.DataFrame(gnn_attention), width="stretch",
                             hide_index=True)

        with st.expander("Raw market-signal and risk payload"):
            c1, c2 = st.columns(2)
            c1.markdown("**Market signal**")
            c1.json(signal)
            c2.markdown("**Disruption risk**")
            c2.json(risk)

        st.caption("All graph and text adjustments are bounded and advisory; "
                   "they never auto-place purchase orders.")

# ---------------------------------------------------------------------------
# Anomalies
with anomaly_tab:
    st.markdown('<div class="dc-section">Supply-chain anomaly scan</div>',
                unsafe_allow_html=True)
    c1, c2, c3 = st.columns([1.2, 1, 1])
    lookback = c1.slider("Lookback window (days)", 7, 365, 60, step=7)
    include_normal = c2.toggle("Include normal rows", value=False)
    limit = c3.number_input("Max rows", 10, 500, 100, step=10)

    if st.button("Run anomaly scan", type="primary"):
        try:
            with st.spinner("Scanning robust statistics and Isolation Forest…"):
                st.session_state["anomaly_payload"] = post_json(
                    "/anomalies/scan",
                    params={"days": int(lookback), "limit": int(limit),
                            "include_normal": bool(include_normal)})
        except Exception as exc:
            st.error(str(exc))

    anomaly_payload = st.session_state.get("anomaly_payload")
    if anomaly_payload:
        items = pd.DataFrame(anomaly_payload.get("items", []))
        if items.empty:
            st.success("No anomalies found in the selected window.")
        else:
            if "date" in items:
                items["date"] = pd.to_datetime(items["date"],
                                               errors="coerce")
            counts = items["severity"].value_counts() if "severity" in items \
                else pd.Series(dtype=int)
            cards = st.columns(4)
            cards[0].metric("Flagged records", f"{len(items):,}")
            cards[1].metric("Critical", int(counts.get("critical", 0)))
            cards[2].metric("High", int(counts.get("high", 0)))
            cards[3].metric("Medium", int(counts.get("medium", 0)))

            if "reason" in items:
                reasons = (items["reason"].astype(str).str.split(";")
                           .explode().str.strip().value_counts().head(10))
                reason_fig = go.Figure(go.Bar(
                    x=reasons.values, y=reasons.index, orientation="h",
                    marker_color=PALETTE["rose"],
                    hovertemplate="%{y}<br>%{x} records<extra></extra>"))
                reason_fig.update_layout(xaxis_title="Flagged records",
                                         yaxis_title=None)
                st.plotly_chart(style_figure(reason_fig, height=300,
                                             legend=False),
                                width="stretch",
                                config={"displayModeBar": False})

            st.dataframe(styled_anomalies(items), width="stretch",
                         hide_index=True)

    st.divider()
    st.markdown('<div class="dc-section">SKU disruption risk</div>',
                unsafe_allow_html=True)
    r1, r2, r3 = st.columns([1.4, 1.2, 1])
    risk_sku = r1.selectbox("SKU", catalog["skus"], key="risk_sku")
    risk_store = r2.selectbox("Store", ["All stores", *catalog["stores"]],
                              key="risk_store")
    risk_days = r3.number_input("Risk window (days)", 1, 365, 14)
    if st.button("Assess disruption risk"):
        try:
            params = {"days": int(risk_days)}
            if risk_store != "All stores":
                params["store_id"] = risk_store
            st.session_state["risk_payload"] = get_json(
                f"/anomalies/risk/{risk_sku}", **params)
        except Exception as exc:
            st.error(str(exc))

    risk_payload = st.session_state.get("risk_payload")
    if risk_payload:
        g1, g2 = st.columns([1, 1.6])
        with g1:
            st.plotly_chart(
                risk_gauge(risk_payload.get("score", 0),
                           risk_payload.get("level", "low")),
                width="stretch", config={"displayModeBar": False})
        with g2:
            st.markdown(f"**Level:** "
                        f"{str(risk_payload.get('level', 'low')).title()}")
            st.markdown(f"**Recent anomalies:** "
                        f"{risk_payload.get('recent_anomaly_count', 0)}")
            for driver in risk_payload.get("drivers", []) or []:
                st.markdown(f"- {driver}")
            latest = risk_payload.get("latest_anomaly")
            if latest:
                st.caption(f"Latest: {latest.get('date')} · "
                           f"{latest.get('severity')} · "
                           f"{latest.get('reason')}")

# ---------------------------------------------------------------------------
# Market intelligence
with intel_tab:
    st.markdown('<div class="dc-section">Analyse unstructured market text</div>',
                unsafe_allow_html=True)
    with st.form("intelligence_form"):
        text = st.text_area(
            "News, social post or supplier notice", height=130,
            placeholder="Example: Major port strike causes shipment delays "
                        "and disruption for beverages.")
        f1, f2 = st.columns(2)
        intel_category = f1.selectbox("Attach category (optional)",
                                      ["", *catalog["categories"]])
        intel_source = f2.selectbox("Source", ["news", "social", "supplier",
                                               "dashboard"])
        b1, b2 = st.columns(2)
        analyze_clicked = b1.form_submit_button("Analyze only")
        ingest_clicked = b2.form_submit_button("Analyze & store signal",
                                               type="primary")

    if analyze_clicked or ingest_clicked:
        if not text.strip():
            st.warning("Paste some text first.")
        else:
            try:
                with st.spinner("Analysing with the configured provider…"):
                    if ingest_clicked:
                        response = post_json(
                            "/intelligence/ingest",
                            {"text": text, "category": intel_category or None,
                             "source": intel_source})
                        st.session_state["intel_result"] = response["signal"]
                        fetch_json.clear()
                    else:
                        st.session_state["intel_result"] = post_json(
                            "/intelligence/analyze", {"text": text})
            except Exception as exc:
                st.error(str(exc))

    signal = st.session_state.get("intel_result")
    if signal:
        st.markdown(
            f"**{str(signal.get('sentiment', 'neutral')).title()} signal** · "
            f"`{signal.get('event_type', 'other')}` · "
            f"source `{signal.get('source', 'local')}`")
        m = st.columns(4)
        m[0].metric("Sentiment score", f"{signal.get('score', 0):+.2f}")
        m[1].metric("Disruption probability",
                    f"{signal.get('disruption_probability', 0) * 100:.0f}%")
        m[2].metric("Demand impact",
                    f"{signal.get('demand_impact', 0) * 100:+.0f}%")
        m[3].metric("Confidence",
                    f"{signal.get('confidence', 0) * 100:.0f}%")
        st.progress(min(1.0, max(0.0, float(
            signal.get("disruption_probability", 0)))),
            text="Disruption probability")
        st.write(signal.get("summary", ""))
        signals = signal.get("signals") or []
        if signals:
            st.markdown(" ".join(f"`{item}`" for item in signals))
        entities = signal.get("entities") or {}
        if any(entities.values()):
            st.caption("Entities · "
                       f"SKUs: {', '.join(entities.get('skus', [])) or '—'} · "
                       f"Categories: "
                       f"{', '.join(entities.get('categories', [])) or '—'} · "
                       f"Locations: "
                       f"{', '.join(entities.get('locations', [])) or '—'}")

    st.divider()
    left, right = st.columns([1, 1.35])
    with left:
        st.markdown('<div class="dc-section">Time-decayed aggregate</div>',
                    unsafe_allow_html=True)
        try:
            aggregate = get_json(
                f"/intelligence/signals/{sku}",
                half_life_days=7.0)
            a = st.columns(3)
            a[0].metric("Documents", aggregate.get("documents", 0))
            a[1].metric("Demand impact",
                        f"{aggregate.get('demand_impact', 0) * 100:+.1f}%")
            a[2].metric("Confidence",
                        f"{aggregate.get('confidence', 0) * 100:.0f}%")
            st.caption(f"Source: {aggregate.get('source', 'none')} · "
                       f"disruption probability "
                       f"{aggregate.get('disruption_probability', 0):.2f}")
            terms = aggregate.get("signals") or []
            if terms:
                st.markdown(" ".join(f"`{item}`" for item in terms))
        except Exception as exc:
            st.caption(f"Signal aggregate unavailable: {exc}")

    with right:
        st.markdown('<div class="dc-section">Recent stored signals</div>',
                    unsafe_allow_html=True)
        try:
            stored = get_json("/intelligence/store", limit=25)
            records = pd.DataFrame(stored.get("items", []))
            if records.empty:
                st.caption("No stored signals yet.")
            else:
                records["timestamp"] = pd.to_datetime(records["timestamp"],
                                                      errors="coerce")
                records["sentiment"] = records["signal"].map(
                    lambda item: item.get("sentiment") if isinstance(item, dict)
                    else None)
                records["event_type"] = records["signal"].map(
                    lambda item: item.get("event_type") if isinstance(item, dict)
                    else None)
                records["confidence"] = records["signal"].map(
                    lambda item: item.get("confidence") if isinstance(item, dict)
                    else None)
                records["text"] = records["text"].astype(str).str.slice(0, 90)
                st.dataframe(
                    records[["timestamp", "text", "sentiment", "event_type",
                             "confidence", "category", "source_name"]],
                    width="stretch", hide_index=True,
                    column_config={
                        "timestamp": st.column_config.DatetimeColumn(
                            "When", format="DD MMM YYYY HH:mm"),
                        "text": st.column_config.TextColumn("Text", width="large"),
                        "category": "Category",
                        "source_name": "Source",
                        "confidence": st.column_config.ProgressColumn(
                            "Confidence", format="%.2f", min_value=0,
                            max_value=1),
                    })
        except Exception as exc:
            st.caption(f"Stored signals unavailable: {exc}")

# ---------------------------------------------------------------------------
# Product graph
with graph_tab:
    st.markdown(
        f'<div class="dc-section">Product relationship graph · '
        f'{html.escape(sku)}</div>', unsafe_allow_html=True)
    try:
        graph_payload = get_json(f"/graph/{sku}")
        neighbors = graph_payload.get("neighbors", []) or []
        g1, g2, g3, g4 = st.columns(4)
        g1.metric("Community", graph_payload.get("community", "—"))
        g2.metric("Category", str(graph_payload.get("category") or "—").title())
        g3.metric("Neighbours", len(neighbors))
        g4.metric("GAT attention",
                  len(graph_payload.get("gnn_attention", []) or []))

        left, right = st.columns([1.05, 1.25])
        with left:
            st.plotly_chart(graph_network_figure(graph_payload),
                            width="stretch",
                            config={"displayModeBar": False})
        with right:
            st.markdown("**Related products**")
            if neighbors:
                related = pd.DataFrame(neighbors)
                related["relation"] = related["relation"].map(
                    lambda value: ", ".join(value) if isinstance(value, list)
                    else value)
                st.dataframe(
                    related, width="stretch", hide_index=True,
                    column_config={
                        "sku_id": "SKU",
                        "weight": st.column_config.ProgressColumn(
                            "Edge weight", format="%.3f", min_value=0,
                            max_value=1),
                        "relation": "Evidence",
                    })
            else:
                st.caption("No accepted edges for this SKU.")

            attention = graph_payload.get("gnn_attention") or []
            if attention:
                st.markdown("**Latest GAT neighbour attention**")
                st.dataframe(pd.DataFrame(attention), width="stretch",
                             hide_index=True)
            else:
                st.caption("GAT attention is unavailable without a trained "
                           "checkpoint and an inference pass.")

        st.caption(graph_payload.get("method", ""))
        st.caption("Correlation is not causation. Edges are inferred from "
                   "co-movement, partial correlation and category affinity.")
    except Exception as exc:
        st.error(f"Could not load the product graph: {exc}")

# ---------------------------------------------------------------------------
# Resilience simulator
with resilience_tab:
    st.markdown(
        '<div class="dc-section">Supply-chain resilience simulator</div>',
        unsafe_allow_html=True)
    st.caption("A digital twin of the supplier → distribution centre → store "
               "network derived from the active dataset. Costs, distances and "
               "disruption probabilities are planning assumptions you can "
               "change; they are not a real logistics map.")

    try:
        network_payload = get_json("/resilience/network")
    except Exception as exc:
        network_payload = None
        st.error(f"Could not load the resilience network: {exc}")

    if network_payload:
        nodes = network_payload.get("nodes", []) or []
        edges = network_payload.get("edges", []) or []
        counts = pd.Series([str(node.get("type")) for node in nodes])
        network_metrics = st.columns(4)
        network_metrics[0].metric("Network nodes", len(nodes))
        network_metrics[1].metric("Lanes", len(edges))
        network_metrics[2].metric("Suppliers",
                                  int((counts == "supplier").sum()))
        network_metrics[3].metric("Stores", int((counts == "store").sum()))

        stored = st.session_state.get("resilience_payload")
        risk_map = {item["id"]: item
                    for item in (stored or {}).get("node_risk", [])}
        left, right = st.columns([1.7, 1])
        with left:
            st.plotly_chart(
                resilience_network_figure(network_payload, risk_map),
                width="stretch", config={"displayModeBar": False})
            st.caption(network_payload.get("meta", {}).get(
                "generated_from", ""))
        with right:
            st.markdown("**Scenario controls**")
            delay = st.slider("Edge delay (days)", 0, 14, 4)
            probability = st.slider("Delay probability", 0.0, 1.0, 0.6, 0.05)
            shock = st.slider("Demand shock (%)", -30, 50, 10, 5)
            capacity = st.slider("Capacity reduction (%)", 0, 60, 0, 5)
            carbon_price = st.number_input(
                "Carbon price per kg CO₂e", min_value=0.0, value=0.05,
                step=0.01, format="%.2f")
            runs = st.select_slider("Monte Carlo runs",
                                    options=[50, 100, 250, 500, 1000],
                                    value=250)
            node_labels = {node["id"]: str(node.get("name") or node["id"])
                           for node in nodes}
            disrupted = st.multiselect(
                "Disrupt these nodes", list(node_labels),
                format_func=lambda value: node_labels.get(value, value))
            if st.button("Run resilience simulation", type="primary"):
                try:
                    st.session_state["resilience_payload"] = post_json(
                        "/resilience/simulate", {
                            "scenario": {
                                "delay_days": delay,
                                "delay_probability": probability,
                                "demand_shock_pct": shock,
                                "capacity_reduction_pct": capacity,
                                "carbon_price_per_kg": carbon_price,
                                "disrupted_nodes": disrupted,
                            },
                            "runs": runs,
                            "seed": 42,
                        })
                except Exception as exc:
                    st.error(f"Simulation failed: {exc}")

        result = st.session_state.get("resilience_payload")
        if result:
            scenario = result["scenario"]
            baseline = result["baseline"]
            baseline_service = 1.0 - float(baseline.get("stockout", 0.0))
            service_delta = (scenario["service_level"] - baseline_service) * 100
            metrics_row = st.columns(5)
            metrics_row[0].metric(
                "Resilience score",
                f"{scenario['resilience_score']:.0f} / 100")
            metrics_row[1].metric(
                "Service level", f"{scenario['service_level']:.0%}",
                delta=f"{service_delta:+.1f} pts")
            metrics_row[2].metric(
                "P95 inbound lead time",
                f"{scenario['p95_lead_time']:.1f} d",
                delta=f"{scenario['p95_lead_time'] - baseline['lead_time']:+.1f} d",
                delta_color="inverse")
            metrics_row[3].metric(
                "Daily cost (model units)",
                f"{scenario['expected_cost_per_day']:,.0f}",
                delta=f"{scenario['cost_delta_pct']:+.1f}%",
                delta_color="inverse")
            metrics_row[4].metric(
                "CO₂e per day",
                f"{scenario['expected_co2_kg_per_day']:,.1f} kg",
                delta=f"{scenario['co2_delta_pct']:+.1f}%",
                delta_color="inverse")

            alerts = result.get("alerts", [])
            if alerts:
                icons = {"critical": "🔴", "high": "🟠", "medium": "🟡",
                         "info": "🔵"}
                for alert in alerts[:6]:
                    st.markdown(
                        f"{icons.get(alert.get('severity'), '•')} "
                        f"{alert.get('message')}")

            chart_left, chart_right = st.columns(2)
            with chart_left:
                st.plotly_chart(
                    histogram_figure(result.get("distributions", {}).get(
                        "lead_time", {}), "Inbound lead-time distribution",
                        PALETTE["sky"]),
                    width="stretch", config={"displayModeBar": False})
            with chart_right:
                st.plotly_chart(
                    histogram_figure(result.get("distributions", {}).get(
                        "cost", {}), "Daily cost distribution",
                        PALETTE["amber"]),
                    width="stretch", config={"displayModeBar": False})

            node_risk = pd.DataFrame(result.get("node_risk", []))
            if not node_risk.empty:
                st.markdown("**Node criticality**")
                st.dataframe(
                    node_risk.rename(columns={
                        "id": "Node", "name": "Name", "type": "Type",
                        "centrality": "Betweenness",
                        "disruption_probability": "Disruption p",
                        "risk_score": "Risk score"}),
                    width="stretch", hide_index=True,
                    column_config={
                        "Disruption p": st.column_config.NumberColumn(
                            format="%.2f"),
                        "Betweenness": st.column_config.NumberColumn(
                            format="%.3f"),
                        "Risk score": st.column_config.ProgressColumn(
                            min_value=0, max_value=100, format="%.1f"),
                    })
            for assumption in result.get("assumptions", []):
                st.caption(f"• {assumption}")

        st.markdown('<div class="dc-section">What-if grid</div>',
                    unsafe_allow_html=True)
        st.caption("Evaluate a bounded grid of supplier delays against demand "
                   "shocks and find the most resilient combination.")
        if st.button("Run what-if grid"):
            try:
                st.session_state["whatif_payload"] = post_json(
                    "/resilience/what-if", {
                        "delays": [0, 3, 7, 10],
                        "demand_shocks": [-10, 0, 10, 25],
                        "runs": 40,
                        "seed": 42,
                    })
            except Exception as exc:
                st.error(f"What-if grid failed: {exc}")

        grid = st.session_state.get("whatif_payload")
        if grid:
            rows = pd.DataFrame(grid.get("rows", []))
            if not rows.empty:
                pivot = rows.pivot(index="demand_shock_pct",
                                   columns="delay_days",
                                   values="resilience_score")
                heat = go.Figure(go.Heatmap(
                    z=pivot.values,
                    x=[f"{value:g}d" for value in pivot.columns],
                    y=[f"{value:+g}%" for value in pivot.index],
                    colorscale="RdYlGn", zmin=0, zmax=100,
                    text=pivot.values,
                    texttemplate="%{text:.0f}",
                    colorbar=dict(title="Score")))
                heat.update_layout(
                    xaxis_title="Supplier delay", yaxis_title="Demand shock",
                    title=dict(text="Resilience score (0–100)",
                               x=0.02, font=dict(size=12)))
                st.plotly_chart(style_figure(heat, height=320, legend=False),
                                width="stretch",
                                config={"displayModeBar": False})
                best = grid.get("best", {})
                if best:
                    st.success(
                        f"Best cell: {best.get('delay_days'):g}-day delay, "
                        f"{best.get('demand_shock_pct'):+g}% demand shock → "
                        f"score {best.get('resilience_score'):.0f}, service "
                        f"{best.get('service_level'):.0%}, P95 lead time "
                        f"{best.get('p95_lead_time'):.1f} days.")
                st.dataframe(rows, width="stretch", hide_index=True)

    st.caption("The simulator is advisory decision support. It does not "
               "optimise purchase orders, and its cost/emission constants are "
               "editable planning assumptions, not audited figures.")

# ---------------------------------------------------------------------------
# Model health
with model_tab:
    st.markdown('<div class="dc-section">Model and data health</div>',
                unsafe_allow_html=True)
    h = st.columns(4)
    h[0].metric("Baseline horizons",
                ", ".join(str(item) for item in
                          metrics.get("model_horizons", [])) or "—")
    h[1].metric("TFT-MTL", "Loaded" if temporal_ok else "Unavailable")
    h[2].metric("Graph attention", "Loaded" if gnn_ok else "Unavailable")
    h[3].metric("Graph communities", metrics.get("graph_communities", 0))

    st.caption(f"TFT status: {metrics.get('temporal_model_status') or 'available'} · "
               f"GAT status: {metrics.get('gnn_model_status') or 'available'}")

    evaluation = metrics.get("baseline_evaluation") or {}
    horizons_payload = evaluation.get("horizons", evaluation)
    rows = []
    for horizon, values in horizons_payload.items():
        if not isinstance(values, dict):
            continue
        rows.append({
            "Horizon (d)": int(horizon),
            "MAE": values.get("MAE"),
            "RMSE": values.get("RMSE"),
            "WMAPE (%)": values.get("WMAPE_pct"),
            "Naive MAE": values.get("naive_MAE"),
            "Skill vs naive (%)": values.get("skill_vs_naive_pct"),
            "Rows": values.get("evaluation_rows"),
        })
    left, right = st.columns(2)
    with left:
        st.markdown("**Baseline held-out evaluation**")
        if rows:
            st.dataframe(pd.DataFrame(rows), width="stretch",
                         hide_index=True,
                         column_config={
                             "Horizon (d)": st.column_config.NumberColumn(
                                 format="%d"),
                             "MAE": st.column_config.NumberColumn(format="%.3f"),
                             "RMSE": st.column_config.NumberColumn(format="%.3f"),
                             "WMAPE (%)": st.column_config.NumberColumn(
                                 format="%.2f"),
                             "Naive MAE": st.column_config.NumberColumn(
                                 format="%.3f"),
                             "Skill vs naive (%)": st.column_config.NumberColumn(
                                 format="%.1f"),
                             "Rows": st.column_config.NumberColumn(format="%d"),
                         })
        else:
            st.caption("Run python scripts/train.py to generate evaluation.json.")
        if evaluation.get("benchmark"):
            st.caption(f"Benchmark: {evaluation['benchmark']} · skill is "
                       "relative MAE improvement over that baseline.")
        if evaluation.get("protocol"):
            st.caption(f"Protocol: {evaluation['protocol']} · training cutoff "
                       f"{evaluation.get('training_cutoff', '—')} · "
                       f"{evaluation.get('evaluation_origins', '—')} origins")
    with right:
        st.markdown("**Model cards**")
        st.json(metrics.get("baseline_model_card") or {})

    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**TFT-MTL validation metrics**")
        st.json(metrics.get("temporal_metrics") or
                {"status": metrics.get("temporal_model_status")})
    with c2:
        st.markdown("**GAT validation metrics**")
        st.json(metrics.get("gnn_metrics") or
                {"status": metrics.get("gnn_model_status")})

    with st.expander("Dataset provenance, derived fields and pipeline"):
        provenance = metrics.get("dataset_manifest") or {}
        pipeline = metrics.get("pipeline_manifest") or {}
        if provenance:
            p1, p2, p3, p4 = st.columns(4)
            p1.metric("Source rows", f"{provenance.get('rows', 0):,}")
            p2.metric("Stores", provenance.get("stores", "—"))
            p3.metric("SKUs", provenance.get("skus", "—"))
            p4.metric("Prepared",
                      str(provenance.get("prepared_at") or "—")[:10])
            st.caption(
                f"Source: {provenance.get('source', 'unknown')} · "
                f"{provenance.get('date_start', '—')} → "
                f"{provenance.get('date_end', '—')}")
            if provenance.get("sha256"):
                st.caption(f"Dataset SHA-256: `{provenance['sha256']}`")
            derived = provenance.get("derived_fields") or {}
            if isinstance(derived, list):
                derived = {field: "Derived by the adapter."
                           for field in derived}
            if derived:
                st.markdown("**Derived fields (not observed in the source)**")
                st.dataframe(
                    pd.DataFrame([
                        {"Field": field, "How it is derived": note}
                        for field, note in derived.items()]),
                    width="stretch", hide_index=True)
            for note in provenance.get("notes", []) or []:
                st.caption(f"• {note}")
        if pipeline:
            st.markdown("**Reproducible pipeline manifest**")
            st.json(pipeline)
        if not provenance and not pipeline:
            st.caption("No provenance manifest is available. Run "
                       "scripts/prepare_dataset.py and scripts/train.py.")

    st.info("Synthetic demo data cannot establish real-world accuracy. "
            "Validate on a time-split dataset with rolling-origin backtests "
            "before operational use.")

# ---------------------------------------------------------------------------
st.markdown(
    '<div class="dc-footer">DemandCast AI is a decision-support prototype. '
    "Forecasts, graph edges and text signals are advisory and bounded; they "
    "never execute orders. Validate service levels, costs, lead times, MOQs "
    "and shelf life before operational use.</div>",
    unsafe_allow_html=True,
)
