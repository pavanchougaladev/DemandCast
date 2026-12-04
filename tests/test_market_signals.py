from backend.app.agents.market_intelligence import (MarketIntelligenceAgent,
                                                    MarketSignalStore)


def test_structured_local_signal():
    signal = MarketIntelligenceAgent(provider="local").analyze(
        "Major port strike causes shipment delays and disruption")
    assert signal["source"] == "local"
    assert signal["sentiment"] == "negative"
    assert 0 <= signal["disruption_probability"] <= 1
    assert -1 <= signal["demand_impact"] <= 1
    assert signal["event_type"] == "supply_disruption"
    assert "strike" in signal["signals"]


def test_negation_reduces_negative_signal():
    agent = MarketIntelligenceAgent(provider="local")
    negative = agent.analyze("Factory fire causes severe disruption")
    negated = agent.analyze("No disruption; the delay was resolved")
    assert negated["sentiment"] != "negative" or negated["score"] > negative["score"]


def test_signal_store_time_decay_aggregation():
    store = MarketSignalStore(MarketIntelligenceAgent(provider="local"))
    store.ingest("Viral social post drives demand surge for beverages",
                 category="beverages", source="social")
    aggregate = store.aggregate(category="beverages")
    assert aggregate["documents"] == 1
    assert aggregate["demand_impact"] > 0
    assert aggregate["confidence"] > 0
    assert aggregate["source"] == "aggregated"
