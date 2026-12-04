from backend.app.agents.market_intelligence import MarketIntelligenceAgent
def test_local_market_agent():
    r=MarketIntelligenceAgent().analyze("Port strike causes shipment delays and disruption")
    assert r["source"] == "local"
    assert r["sentiment"] == "negative"
