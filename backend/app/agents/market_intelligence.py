"""Unstructured market intelligence with optional LLM providers.

The agent turns free text (news, social posts, supplier notices) into a strict,
bounded signal schema. Providers are tried in order and every failure degrades
to a deterministic, transparent local lexicon:

1. Gemini (``GEMINI_API_KEY``)
2. OpenAI-compatible chat completions (``OPENAI_API_KEY`` and optional
   ``OPENAI_BASE_URL``), which also covers many local gateways
3. Local keyword + negation analyser (no network, no key)

Signals are advisory. ``MarketSignalStore`` and the forecast orchestrator apply
them with explicit confidence and hard caps; they never auto-place orders.
"""
from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass, field

from ..config import (GEMINI_API_KEY, GEMINI_MODEL, LLM_PROVIDER,
                      OPENAI_API_KEY, OPENAI_BASE_URL, OPENAI_MODEL,
                      LLM_TIMEOUT)

# ---------------------------------------------------------------------------
# Local lexicon. Weights are intentionally small and interpretable.
POSITIVE_TERMS = {
    "growth": 1.0, "surge": 1.2, "popular": 0.8, "viral": 1.2,
    "demand": 0.5, "record": 0.8, "strong": 0.6, "recovery": 0.9,
    "expansion": 0.8, "boom": 1.1, "upswing": 0.9, "festival": 0.7,
    "holiday": 0.6, "heatwave": 0.7, "promotion": 0.5, "discount": 0.4,
    "sold": 0.4, "backorder": 0.7, "shortage": 0.5, "stockpiling": 0.8,
}
NEGATIVE_TERMS = {
    "decline": 0.9, "drop": 0.8, "recall": 1.4, "disruption": 1.3,
    "strike": 1.4, "flood": 1.3, "delay": 0.8, "outage": 1.2,
    "fire": 1.2, "hurricane": 1.4, "typhoon": 1.4, "earthquake": 1.5,
    "congestion": 0.9, "tariff": 1.0, "sanctions": 1.1, "bankruptcy": 1.4,
    "insolvency": 1.4, "layoff": 0.9, "contamination": 1.4, "safety": 0.7,
    "lawsuit": 1.0, "boycott": 1.2, "recession": 1.2, "inflation": 0.8,
    "cyberattack": 1.3, "ransomware": 1.3, "closure": 1.0, "shortage": 0.8,
    "backlog": 0.7, "cancellation": 0.9, "default": 1.1,
}
NEGATIONS = {"not", "no", "never", "without", "denies", "denied",
             "unlikely", "avoid", "averted", "resolved", "ended"}
INTENSIFIERS = {"major": 1.5, "severe": 1.6, "massive": 1.6, "critical": 1.5,
                "significant": 1.3, "slight": 0.6, "minor": 0.5,
                "possible": 0.7, "potential": 0.8}

EVENT_TERMS = {
    "supply_disruption": {"strike", "port", "delay", "congestion", "closure",
                          "outage", "disruption", "logistics", "shipment",
                          "supplier", "factory", "warehouse", "shortage"},
    "product_recall": {"recall", "contamination", "safety", "lawsuit",
                       "defect", "fraud", "tampering"},
    "weather": {"hurricane", "flood", "storm", "typhoon", "heatwave",
                "drought", "wildfire", "snowstorm", "earthquake"},
    "policy": {"tariff", "sanction", "sanctions", "regulation", "ban",
               "tax", "quota", "embargo"},
    "demand_shock": {"surge", "viral", "stockpiling", "panic", "boycott",
                     "recession", "collapse", "boom"},
    "promotion": {"promotion", "discount", "campaign", "festival", "holiday"},
    "financial": {"bankruptcy", "insolvency", "layoff", "earnings",
                  "default", "restructuring"},
}
DEMAND_UP = {"surge", "viral", "stockpiling", "panic", "festival", "holiday",
             "heatwave", "promotion", "discount", "boom", "record", "strength"}
DEMAND_DOWN = {"boycott", "recession", "recall", "collapse", "decline",
               "inflation", "closure", "layoff", "default", "tariff"}
CATEGORY_TERMS = {
    "beverages": {"drink", "beverage", "juice", "water", "soda", "coffee", "tea"},
    "snacks": {"snack", "chips", "candy", "cookie", "cracker", "chocolate"},
    "personal_care": {"shampoo", "soap", "lotion", "toothpaste", "deodorant"},
    "household": {"detergent", "cleaner", "paper", "tissue", "household"},
}
ALLOWED_EVENTS = set(EVENT_TERMS) | {"other", "none"}
# Capitalised words that are usually sentence starts or intensifiers, not places.
LOCATION_STOPWORDS = {
    "the", "this", "that", "these", "those", "after", "before", "major",
    "minor", "slight", "severe", "critical", "possible", "potential",
    "significant", "massive", "new", "global", "local", "report", "reports",
    "breaking", "update", "analysis", "market", "supply", "demand", "company",
}


def _tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z][a-z\-']*", (text or "").lower())


def _contains_phrase(text: str, term: str) -> bool:
    if " " in term or "-" in term:
        return term in text
    return bool(re.search(rf"\b{re.escape(term)}\b", text))


def _normalize_signal(data: dict, source: str) -> dict:
    sentiment = str(data.get("sentiment", "neutral")).lower()
    if sentiment not in {"positive", "negative", "neutral"}:
        sentiment = "neutral"

    def bounded(value, low, high, default=0.0):
        try:
            return float(max(low, min(high, float(value))))
        except (TypeError, ValueError):
            return default

    signals = data.get("signals", [])
    if not isinstance(signals, list):
        signals = []
    event_type = str(data.get("event_type", "other")).strip().lower()[:40]
    if event_type not in ALLOWED_EVENTS:
        event_type = "other"
    return {
        "sentiment": sentiment,
        "score": round(bounded(data.get("score", 0.0), -1, 1), 3),
        "signals": [str(s) for s in signals][:12],
        "summary": str(data.get("summary", ""))[:1200],
        "event_type": event_type,
        "disruption_probability": round(
            bounded(data.get("disruption_probability", 0.0), 0, 1), 3),
        "demand_impact": round(bounded(data.get("demand_impact", 0.0), -1, 1), 3),
        "confidence": round(bounded(data.get("confidence", 0.5), 0, 1, 0.5), 3),
        "entities": data.get("entities") if isinstance(data.get("entities"), dict)
        else {"skus": [], "categories": [], "locations": []},
        "source": source,
    }


class MarketIntelligenceAgent:
    """LLM-first text analyser with deterministic local fallback."""

    def __init__(self, provider: str | None = None):
        self.provider = (provider or LLM_PROVIDER or "auto").lower()

    def analyze(self, text: str) -> dict:
        text = (text or "").strip()
        if not text:
            return _normalize_signal({
                "sentiment": "neutral", "score": 0.0, "signals": [],
                "summary": "No market text supplied; no external signal applied.",
                "event_type": "none", "confidence": 0.2,
            }, "local")

        if self.provider in {"auto", "gemini"} and GEMINI_API_KEY:
            result = self._gemini(text)
            if result is not None:
                return result
        if self.provider in {"auto", "openai", "llm"} and OPENAI_API_KEY:
            result = self._openai(text)
            if result is not None:
                return result
        return self._local(text)

    def analyze_batch(self, texts) -> list[dict]:
        return [self.analyze(text) for text in texts]

    # ------------------------------------------------------------------ LLMs
    def _prompt(self, text: str) -> str:
        return (
            "You are a supply-chain risk analyst. Analyse the text and return "
            "ONLY a JSON object with keys: sentiment (positive|negative|neutral), "
            "score (-1..1), signals (array of short strings), summary (<=50 words), "
            "event_type (supply_disruption|product_recall|weather|policy|"
            "demand_shock|promotion|financial|other), disruption_probability "
            "(0..1), demand_impact (-1..1, expected change in demand), confidence "
            "(0..1), entities {skus:[], categories:[], locations:[]}. "
            "Do not invent facts. Text:\n" + text[:8000]
        )

    def _parse_json(self, content: str):
        match = re.search(r"\{.*\}", content or "", re.S)
        if not match:
            return None
        try:
            return json.loads(match.group())
        except json.JSONDecodeError:
            return None

    def _gemini(self, text: str):
        try:
            import google.generativeai as genai
            genai.configure(api_key=GEMINI_API_KEY)
            model = genai.GenerativeModel(GEMINI_MODEL)
            response = model.generate_content(self._prompt(text))
            parsed = self._parse_json(getattr(response, "text", ""))
            if parsed is not None:
                return _normalize_signal(parsed, "gemini")
        except Exception:
            return None
        return None

    def _openai(self, text: str):
        try:
            import requests
            base = (OPENAI_BASE_URL or "https://api.openai.com/v1").rstrip("/")
            response = requests.post(
                f"{base}/chat/completions",
                headers={"Authorization": f"Bearer {OPENAI_API_KEY}",
                         "Content-Type": "application/json"},
                json={
                    "model": OPENAI_MODEL,
                    "temperature": 0.0,
                    "response_format": {"type": "json_object"},
                    "messages": [
                        {"role": "system",
                         "content": "Return only valid JSON. No markdown."},
                        {"role": "user", "content": self._prompt(text)},
                    ],
                }, timeout=LLM_TIMEOUT)
            response.raise_for_status()
            content = response.json()["choices"][0]["message"]["content"]
            parsed = self._parse_json(content)
            if parsed is not None:
                return _normalize_signal(parsed, "openai")
        except Exception:
            return None
        return None

    # ----------------------------------------------------------------- local
    def _local(self, text: str) -> dict:
        lowered = text.lower()
        tokens = _tokenize(text)
        token_set = set(tokens)
        weighted_hits = []
        positive_score = 0.0
        negative_score = 0.0

        for term, weight in POSITIVE_TERMS.items():
            if _contains_phrase(lowered, term):
                multiplier = 1.0
                for intensifier, value in INTENSIFIERS.items():
                    if (_contains_phrase(lowered, f"{intensifier} {term}")
                            or (intensifier in token_set and term in token_set)):
                        multiplier = value
                        break
                negated = self._negated(tokens, term)
                signed = -1.0 if negated else 1.0
                positive_score += weight * multiplier * signed
                weighted_hits.append((term, signed))
        for term, weight in NEGATIVE_TERMS.items():
            if _contains_phrase(lowered, term):
                multiplier = 1.0
                for intensifier, value in INTENSIFIERS.items():
                    if (_contains_phrase(lowered, f"{intensifier} {term}")
                            or (intensifier in token_set and term in token_set)):
                        multiplier = value
                        break
                negated = self._negated(tokens, term)
                signed = -1.0 if negated else 1.0
                negative_score += weight * multiplier * signed
                weighted_hits.append((term, -signed))

        total = positive_score + negative_score
        score = (positive_score - negative_score) / max(total, 1.0)
        # Neutral band; short posts are less reliable.
        if abs(score) < 0.15:
            sentiment = "neutral"
        else:
            sentiment = "positive" if score > 0 else "negative"

        events = [event for event, terms in EVENT_TERMS.items()
                  if terms & token_set]
        event_type = events[0] if events else "other"
        if "supply_disruption" in events:
            event_type = "supply_disruption"
        elif "product_recall" in events:
            event_type = "product_recall"
        elif "weather" in events:
            event_type = "weather"

        disruption_terms = EVENT_TERMS["supply_disruption"] | {
            "recall", "fire", "flood", "hurricane", "typhoon", "earthquake",
            "cyberattack", "ransomware", "bankruptcy", "embargo", "strike"}
        hit_count = len(disruption_terms & token_set)
        disruption = min(0.95, 0.08 + 0.16 * hit_count
                         + 0.35 * max(-score, 0.0))
        if any(word in token_set for word in ("minor", "slight", "resolved",
                                              "averted", "ended")):
            disruption *= 0.5

        up = len(DEMAND_UP & token_set)
        down = len(DEMAND_DOWN & token_set)
        demand_impact = (up - down) / max(up + down, 1)
        if event_type == "supply_disruption" and demand_impact == 0:
            # Short-term stockpiling is common but highly context dependent.
            demand_impact = 0.15
        demand_impact = max(-1.0, min(1.0, demand_impact))

        categories = sorted({
            category for category, terms in CATEGORY_TERMS.items()
            if terms & token_set})
        skus = sorted(set(re.findall(r"\bSKU\d{3,}\b", text.upper())))
        locations = sorted({
            token for token in re.findall(r"\b[A-Z][a-z]{2,}\b", text)
            if token.lower() not in LOCATION_STOPWORDS
        })[:5]

        confidence = min(0.85, 0.3 + 0.05 * len(weighted_hits)
                         + min(0.2, len(tokens) / 200))
        signals = sorted({term for term, _ in weighted_hits})
        summary = (
            f"Local lexicon detected {len(signals)} signal(s); event="
            f"{event_type}. Treat as weak evidence and verify the source."
        )
        return _normalize_signal({
            "sentiment": sentiment,
            "score": score,
            "signals": signals,
            "summary": summary,
            "event_type": event_type,
            "disruption_probability": disruption,
            "demand_impact": demand_impact,
            "confidence": confidence,
            "entities": {"skus": skus, "categories": categories,
                         "locations": locations},
        }, "local")

    @staticmethod
    def _negated(tokens: list[str], term: str) -> bool:
        try:
            index = tokens.index(term)
        except ValueError:
            return False
        window = tokens[max(0, index - 3):index]
        return any(token in NEGATIONS for token in window)


# ---------------------------------------------------------------------------
# Store and time-decayed aggregation
@dataclass
class SignalRecord:
    timestamp: str
    text: str
    signal: dict
    sku_id: str | None = None
    category: str | None = None
    source_name: str = "news"
    metadata: dict = field(default_factory=dict)


class MarketSignalStore:
    """In-memory (optionally JSONL-persisted) unstructured-signal store."""

    def __init__(self, agent: MarketIntelligenceAgent | None = None,
                 path: str | None = None):
        self.agent = agent or MarketIntelligenceAgent()
        self.records: list[SignalRecord] = []
        self.path = path
        if path:
            self._load()

    def _load(self):
        from pathlib import Path
        path = Path(self.path)
        if not path.exists():
            return
        try:
            lines = path.read_text(encoding="utf-8").splitlines()
        except Exception:
            return
        for line in lines:
            if not line.strip():
                continue
            try:
                self.records.append(SignalRecord(**json.loads(line)))
            except Exception:
                # Keep valid records even if one persisted line is corrupted.
                continue

    def _persist(self, record: SignalRecord):
        if not self.path:
            return
        from pathlib import Path
        path = Path(self.path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record.__dict__, ensure_ascii=False) + "\n")

    def ingest(self, text: str, sku_id: str | None = None,
               category: str | None = None, source: str = "news",
               timestamp=None, metadata: dict | None = None) -> dict:
        import pandas as pd
        signal = self.agent.analyze(text)
        if not sku_id and signal["entities"].get("skus"):
            sku_id = signal["entities"]["skus"][0]
        if not category and signal["entities"].get("categories"):
            category = signal["entities"]["categories"][0]
        try:
            stamp = (pd.Timestamp.now(tz="UTC") if timestamp is None
                     else pd.Timestamp(timestamp))
        except Exception as exc:
            raise ValueError(f"Invalid timestamp: {timestamp!r}") from exc
        record = SignalRecord(
            timestamp=stamp.isoformat(), text=text, signal=signal,
            sku_id=sku_id, category=category, source_name=source,
            metadata=metadata or {})
        self.records.append(record)
        self._persist(record)
        return {"record": record.__dict__, "signal": signal}

    def aggregate(self, sku_id: str | None = None,
                  category: str | None = None, half_life_days: float = 7.0,
                  as_of=None) -> dict:
        """Confidence- and recency-weighted aggregate signal."""
        import math
        import pandas as pd
        if not self.records:
            return {"documents": 0, "sentiment_score": 0.0,
                    "disruption_probability": 0.0, "demand_impact": 0.0,
                    "confidence": 0.0, "signals": [], "source": "none"}
        def as_utc(value):
            stamp = pd.Timestamp(value)
            return (stamp.tz_localize("UTC") if stamp.tzinfo is None
                    else stamp.tz_convert("UTC"))

        now = as_utc(pd.Timestamp.now(tz="UTC") if as_of is None else as_of)
        total_weight = 0.0
        score = disruption = impact = 0.0
        documents = 0
        signals: set[str] = set()
        for record in self.records:
            if sku_id and record.sku_id and record.sku_id != sku_id:
                continue
            if category and record.category and record.category != category:
                continue
            try:
                age_days = max(0.0, (now - as_utc(record.timestamp))
                               .total_seconds() / 86400.0)
            except Exception:
                age_days = 0.0
            recency = math.pow(0.5, age_days / max(half_life_days, 0.1))
            confidence = max(0.1, float(record.signal.get("confidence", 0.3)))
            weight = recency * confidence
            total_weight += weight
            score += weight * float(record.signal.get("score", 0.0))
            disruption += weight * float(
                record.signal.get("disruption_probability", 0.0))
            impact += weight * float(record.signal.get("demand_impact", 0.0))
            documents += 1
            signals.update(record.signal.get("signals", [])[:6])
        if total_weight <= 0:
            return {"documents": documents, "sentiment_score": 0.0,
                    "disruption_probability": 0.0, "demand_impact": 0.0,
                    "confidence": 0.0, "signals": [], "source": "local"}
        return {
            "documents": documents,
            "sentiment_score": round(score / total_weight, 4),
            "disruption_probability": round(disruption / total_weight, 4),
            "demand_impact": round(impact / total_weight, 4),
            "confidence": round(min(1.0, total_weight / max(documents, 1)), 4),
            "signals": sorted(signals)[:12],
            "source": "aggregated",
        }
