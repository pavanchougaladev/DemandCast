from backend.app.services.inventory_policy import recommend_replenishment
def test_inventory_recommendation_nonnegative():
    r=recommend_replenishment(10,300,50,7)
    assert r["recommended_order_qty"] >= 0
    assert r["reorder_point"] > 0
def test_no_order_when_stock_sufficient():
    r=recommend_replenishment(1,2,1000,2)
    assert r["recommended_order_qty"] == 0
