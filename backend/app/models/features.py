import pandas as pd
import numpy as np

BASE_FEATURES = [
    "lag_1", "lag_7", "lag_14", "lag_28",
    "roll_mean_7", "roll_mean_28", "roll_std_28",
    "price", "promotion", "holiday", "web_trend",
    "competitor_price", "dayofweek", "month", "dayofyear",
    "lead_time_days", "sku_id", "store_id", "category"
]
CAT_FEATURES = ["sku_id", "store_id", "category"]

def _calendar_part(dates, new_name: str, old_name: str):
    """Use the modern pandas accessor when available (pandas 2.2+)."""
    value = getattr(dates, new_name, None)
    return value if value is not None else getattr(dates, old_name)


def prepare_history(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values(["store_id", "sku_id", "date"])
    group = df.groupby(["store_id", "sku_id"], sort=False)["sales"]
    for lag in (1, 7, 14, 28):
        df[f"lag_{lag}"] = group.shift(lag)
    df["roll_mean_7"] = group.transform(lambda s: s.shift(1).rolling(7, min_periods=2).mean())
    df["roll_mean_28"] = group.transform(lambda s: s.shift(1).rolling(28, min_periods=7).mean())
    df["roll_std_28"] = group.transform(lambda s: s.shift(1).rolling(28, min_periods=7).std())
    calendar = df["date"].dt
    df["dayofweek"] = _calendar_part(calendar, "day_of_week", "dayofweek")
    df["month"] = calendar.month
    df["dayofyear"] = _calendar_part(calendar, "day_of_year", "dayofyear")
    df["web_trend"] = df["web_trend"].fillna(0)
    df["competitor_price"] = df["competitor_price"].fillna(df["price"])
    df["roll_std_28"] = df["roll_std_28"].fillna(0)
    return df

def model_matrix(frame: pd.DataFrame):
    x = frame[BASE_FEATURES].copy()
    for c in CAT_FEATURES:
        x[c] = x[c].astype("category").cat.codes
    return x.replace([np.inf, -np.inf], np.nan).fillna(0)
