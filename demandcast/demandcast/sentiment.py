"""Unstructured text -> numeric features (news / social sentiment, disruption flag).

Backends:
  lexicon : offline, deterministic (default, used for tests and the synthetic data)
  hf      : HuggingFace sentiment-analysis pipeline (needs `transformers`)
  claude  : LLM scoring through the Anthropic API (needs `anthropic` + ANTHROPIC_API_KEY)
"""
import json
import re

import numpy as np
import pandas as pd

POS = {"surge", "climbs", "strong", "record", "boost", "growth", "rise", "optimism", "lifts", "jump"}
NEG = {"cut", "weak", "cautious", "worries", "slump", "decline", "hits", "fall", "drop", "deepens"}
DISR = {"strike", "delays", "disrupts", "shortage", "bottleneck", "outage", "delayed", "disruption"}


def lexicon_score(text):
    toks = re.findall(r"[a-z]+", text.lower())
    p = sum(t in POS for t in toks)
    n = sum(t in NEG for t in toks)
    d = int(any(t in DISR for t in toks))
    return (p - n) / max(1, p + n), d


def _parse_llm_json(raw, n):
    """Parse [{"sentiment": -1..1, "supply_disruption": 0/1}, ...]; raise if malformed."""
    raw = re.sub(r"```json|```", "", raw).strip()
    arr = json.loads(raw)
    if not isinstance(arr, list) or len(arr) != n:
        raise ValueError("LLM returned wrong number of items")
    s = [float(np.clip(a["sentiment"], -1, 1)) for a in arr]
    d = [int(a["supply_disruption"] > 0) for a in arr]
    return s, d


def _score_claude(headlines, model="claude-haiku-5-5", batch=40):
    import anthropic
    client = anthropic.Anthropic()
    sys = ("Score retail news headlines. Reply ONLY with a JSON list, one object per headline, in order: "
           '{"sentiment": float in [-1,1] for consumer demand, "supply_disruption": 0 or 1}.')
    sent, dis = [], []
    for i in range(0, len(headlines), batch):
        chunk = headlines[i:i + batch]
        msg = client.messages.create(model=model, max_tokens=2000, system=sys,
                                     messages=[{"role": "user", "content": json.dumps(chunk)}])
        s, d = _parse_llm_json(msg.content[0].text, len(chunk))
        sent += s
        dis += d
    return sent, dis


def _score_hf(headlines):
    from transformers import pipeline
    clf = pipeline("sentiment-analysis", model="distilbert-base-uncased-finetuned-sst-2-english")
    sent = [(r["score"] if r["label"] == "POSITIVE" else -r["score"]) for r in clf(headlines)]
    return sent, [lexicon_score(h)[1] for h in headlines]


def score_headlines(headlines, backend="lexicon"):
    headlines = list(headlines)
    if backend == "claude":
        try:
            return _score_claude(headlines)
        except Exception as e:  # network / key / parse problems: degrade, don't crash the pipeline
            print(f"[sentiment] claude backend failed ({e}); falling back to lexicon")
    elif backend == "hf":
        try:
            return _score_hf(headlines)
        except Exception as e:
            print(f"[sentiment] hf backend failed ({e}); falling back to lexicon")
    pairs = [lexicon_score(h) for h in headlines]
    return [p[0] for p in pairs], [p[1] for p in pairs]


def daily_news_features(news: pd.DataFrame, backend="lexicon"):
    """news[date, category, headline] -> per (date, category): news_sentiment, news_disruption."""
    s, d = score_headlines(news["headline"].tolist(), backend)
    df = news[["date", "category"]].copy()
    df["s"], df["d"] = s, d
    g = df.groupby(["date", "category"]).agg(news_sentiment=("s", "mean"), news_disruption=("d", "sum"))
    g["news_disruption"] = g["news_disruption"].clip(0, 3)
    return g.reset_index()
