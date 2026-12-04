import pandas as pd
from backend.app.models.features import prepare_history
def test_feature_generation():
    n=40
    d=pd.DataFrame({"date":pd.date_range("2025-01-01",periods=n),
      "store_id":"S1","sku_id":"A","category":"food","sales":range(n),
      "price":10,"promotion":0,"holiday":0,"web_trend":0,
      "competitor_price":10,"inventory":100,"lead_time_days":3})
    f=prepare_history(d)
    assert "lag_28" in f and f.iloc[-1].lag_28 == 11
