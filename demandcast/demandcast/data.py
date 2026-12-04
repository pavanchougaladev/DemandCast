"""Synthetic retail panel with the structure the DemandCast spec asks for:
sales history, promotions, holidays, web-search trends, competitor prices,
macro indicator, inventory, unstructured news text, cross-product effects and
injected supply-chain disruptions (ground truth for the anomaly detector).

Swap in real data (e.g. M5, Favorita) with `load_panel_csv` as long as it maps
to the same columns.
"""
import numpy as np
import pandas as pd

from .config import Config

CATS = ["beverages", "snacks", "household"]
HOLIDAYS_MD = [(1, 1), (1, 26), (3, 25), (8, 15), (10, 2), (10, 31), (11, 1), (12, 25)]

PANEL_COLUMNS = [
    "date", "sku_id", "cat_id", "base_price", "price", "promo", "holiday",
    "days_to_holiday", "web_trend", "comp_price", "macro", "news_sentiment",
    "news_disruption", "sales", "inventory", "stockout", "disruption",
]


def holiday_calendar(dates):
    dates = pd.DatetimeIndex(dates)
    hs = []
    for y in range(dates.year.min(), dates.year.max() + 2):
        hs += [pd.Timestamp(year=y, month=m, day=d) for m, d in HOLIDAYS_MD]
    hs = pd.DatetimeIndex(sorted(hs))
    flag = dates.isin(hs)
    pos = np.searchsorted(hs.values, dates.values)
    nxt = hs.values[np.minimum(pos, len(hs) - 1)]
    days = ((nxt - dates.values) / np.timedelta64(1, "D")).astype(int)
    return flag, np.clip(days, 0, 14)


def _ar1(rng, n, phi, sigma):
    e = rng.normal(0, sigma, n)
    x = np.zeros(n)
    for t in range(1, n):
        x[t] = phi * x[t - 1] + e[t]
    return x


_POS = ["Retail sales surge as consumer confidence climbs",
        "Strong festive spending lifts {c} sellers",
        "Record footfall reported at supermarkets, {c} demand set to boost growth"]
_NEG = ["Consumers cut spending amid inflation worries",
        "Weak demand hits {c} sellers as shoppers stay cautious",
        "Spending slump deepens, {c} sales decline"]
_NEU = ["Retailers review quarterly outlook for {c}",
        "Analysts publish routine {c} market update",
        "Store chains announce new {c} product lines"]
_DIS = ["Port strike delays shipments of {c}",
        "Supplier outage disrupts {c} supply chain",
        "Logistics bottleneck causes shortage of {c}"]


def generate(cfg: Config = Config()):
    """Returns (panel, news). Panel is complete: every sku x every date."""
    rng = np.random.default_rng(cfg.seed)
    T, N, C = cfg.n_days, cfg.n_skus, len(CATS)
    dates = pd.date_range(cfg.start_date, periods=T)
    hol, dtn = holiday_calendar(dates)
    dow, doy = dates.day_of_week.values, dates.day_of_year.values
    cat = np.arange(N) % C

    base = rng.uniform(30, 120, N)
    bprice = rng.uniform(2, 12, N)
    elast = rng.uniform(0.9, 1.8, N)
    growth = rng.uniform(-0.1, 0.3, N)
    amp = rng.uniform(0.1, 0.35, C)
    peak = rng.integers(0, 7, C)
    ph = rng.uniform(0, 2 * np.pi, C)

    web_lat = np.stack([_ar1(rng, T, 0.95, 0.25) for _ in range(C)], 1)
    tone = np.stack([_ar1(rng, T, 0.9, 0.3) for _ in range(C)], 1)
    m = np.cumsum(rng.normal(0, 0.4, T // 30 + 2))
    macro = np.repeat(m, 30)[:T]
    macro = (macro - macro.mean()) / (macro.std() + 1e-9)

    promo = np.zeros((T, N))
    depth = np.zeros((T, N))
    for i in range(N):
        t = int(rng.integers(5, 25))
        while t < T:
            dur = int(rng.integers(3, 8))
            promo[t:t + dur, i] = 1
            depth[t:t + dur, i] = rng.uniform(0.1, 0.3)
            t += dur + int(rng.integers(25, 50))
    price = bprice[None] * (1 - depth)
    comp = bprice[None] * (1 + 0.08 * np.stack([_ar1(rng, T, 0.95, 0.2) for _ in range(N)], 1))

    # disruptions: 1 = supply (replenishment blocked), 2 = demand shock
    disr = np.zeros((T, N), int)
    shock = np.ones((T, N))
    starts = {}
    lo_test = cfg.val_end + 3
    for i in range(N):
        ev = [int(rng.integers(60, T - 15)) for _ in range(int(rng.integers(2, 4)))]
        # guarantee some events in the val and test periods
        if i % 2 == 0 and T - 18 > lo_test:
            ev.append(int(rng.integers(lo_test, T - 18)))
        elif cfg.val_end - 15 > cfg.train_end + 3:
            ev.append(int(rng.integers(cfg.train_end + 3, cfg.val_end - 15)))
        for s in ev:
            kind = int(rng.integers(1, 3))
            dur = int(rng.integers(6, 13)) if kind == 1 else int(rng.integers(4, 8))
            e = min(T, s + dur)
            disr[s:e, i] = kind
            if kind == 2:
                shock[s:e, i] = 1.8 if rng.random() < 0.5 else 0.5
            starts.setdefault(int(cat[i]), []).append(s)

    # demand
    t_idx = np.arange(T)
    mu = np.zeros((T, N))
    for i in range(N):
        c = cat[i]
        seas = 1 + amp[c] * np.cos(2 * np.pi * (dow - peak[c]) / 7)
        year = 1 + 0.2 * np.sin(2 * np.pi * doy / 365.25 + ph[c])
        trend = 1 + growth[i] * t_idx / 365
        holm = 1 + 0.25 * hol + 0.10 * ((dtn >= 1) & (dtn <= 3))
        pe = (price[:, i] / bprice[i]) ** (-elast[i])
        web = 1 + 0.10 * web_lat[np.maximum(t_idx - 2, 0), c]
        cm = (comp[:, i] / price[:, i]) ** 0.4
        same = [j for j in range(N) if cat[j] == c and j != i]
        cann = 1 - 0.10 * promo[:, same].mean(1)
        mu[:, i] = (base[i] * seas * year * trend * holm * (1 + 0.15 * promo[:, i]) * pe * web
                    * cm * (1 + 0.06 * macro) * (1 + 0.08 * tone[:, c]) * cann * shock[:, i])
    r = 25.0
    sales = rng.negative_binomial(r, r / (r + mu)).astype(float)

    # inventory: order-up-to policy, supply disruption blocks arrivals
    inv = np.zeros((T, N))
    stockout = np.zeros((T, N))
    for i in range(N):
        stock, pipe = base[i] * 14.0, []
        for t in range(T):
            if disr[t, i] != 1:
                arr = sum(q for a, q in pipe if a <= t)
                pipe = [(a, q) for a, q in pipe if a > t]
                stock += arr
            stockout[t, i] = float(sales[t, i] > stock)
            stock = max(0.0, stock - sales[t, i])
            est = sales[max(0, t - 27):t + 1, i].mean()
            on_order = sum(q for _, q in pipe)
            if stock + on_order <= est * (cfg.lead_time + 4):
                pipe.append((t + cfg.lead_time, est * 14 - stock - on_order))
            inv[t, i] = stock

    # unstructured news (category level) with weak leading disruption signal
    rows = []
    for t in range(T):
        for c in range(C):
            k = tone[t, c]
            tpl = _POS if k > 0.3 else _NEG if k < -0.3 else _NEU
            rows.append((dates[t], CATS[c], tpl[rng.integers(0, 3)].format(c=CATS[c])))
    for c, evs in starts.items():
        for s in evs:
            for t in range(max(0, s - 2), min(T, s + 2)):
                if rng.random() < 0.85:
                    rows.append((dates[t], CATS[c], _DIS[rng.integers(0, 3)].format(c=CATS[c])))
    news = pd.DataFrame(rows, columns=["date", "category", "headline"])

    from .sentiment import daily_news_features
    nf = daily_news_features(news, backend="lexicon")

    web_obs = 50 + 15 * web_lat + rng.normal(0, 3, (T, C))
    out = []
    for i in range(N):
        c = cat[i]
        d = pd.DataFrame({
            "date": dates, "sku_id": i, "cat_id": c, "base_price": bprice[i], "price": price[:, i],
            "promo": promo[:, i], "holiday": hol.astype(float), "days_to_holiday": dtn,
            "web_trend": web_obs[:, c], "comp_price": comp[:, i], "macro": macro,
            "sales": sales[:, i], "inventory": inv[:, i], "stockout": stockout[:, i],
            "disruption": disr[:, i],
        })
        f = nf[nf.category == CATS[c]].set_index("date").reindex(dates)
        d["news_sentiment"] = f["news_sentiment"].fillna(0).values
        d["news_disruption"] = f["news_disruption"].fillna(0).values
        out.append(d)
    panel = pd.concat(out, ignore_index=True)[PANEL_COLUMNS]
    return panel, news


def load_panel_csv(path):
    df = pd.read_csv(path, parse_dates=["date"])
    missing = [c for c in PANEL_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"panel is missing columns: {missing}")
    df = df.sort_values(["sku_id", "date"]).reset_index(drop=True)
    if df.groupby("sku_id").size().nunique() != 1:
        raise ValueError("panel must be complete: every SKU needs every date")
    return df
