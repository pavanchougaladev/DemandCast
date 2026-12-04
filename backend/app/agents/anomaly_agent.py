"""Supply-chain disruption and anomaly detection.

Two complementary detectors are combined:

* robust per-series statistics (rolling median/MAD z-scores, level-shift CUSUM,
  stock-cover rules) that are interpretable and work on short history;
* a multivariate Isolation Forest over sales, inventory, price, web trend and
  engineered gap/volatility features when enough rows are available.

Outputs are ranked, classified (demand spike/collapse, stockout, inventory glut,
price shock, level shift) and turned into bounded disruption risk for the
forecast orchestrator.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest

CORE_COLUMNS = ["sales", "inventory", "price", "web_trend"]
FEATURE_COLUMNS = [
    "sales", "inventory", "price", "web_trend",
    "z_sales", "z_inventory", "z_price", "z_web_trend",
    "stock_cover_days", "demand_gap", "inventory_change",
    "volatility_ratio", "sales_cusum_7",
]

SEVERITY_ORDER = {"critical": 4, "high": 3, "medium": 2, "low": 1, "normal": 0}


class SupplyAnomalyAgent:
    def __init__(self, contamination: float = 0.025, random_state: int = 42,
                 threshold: float = 3.5):
        self.model = None
        self.contamination = contamination
        self.random_state = random_state
        self.threshold = threshold
        self._cache_key = None
        self._cached_scan = None

    # ------------------------------------------------------------- features
    def _engineer(self, df: pd.DataFrame) -> pd.DataFrame:
        frame = df.copy()
        frame["date"] = pd.to_datetime(frame["date"])
        for column in CORE_COLUMNS + ["lead_time_days"]:
            if column not in frame:
                frame[column] = 0.0
            frame[column] = pd.to_numeric(frame[column], errors="coerce").fillna(0.0)
        frame = frame.sort_values(["store_id", "sku_id", "date"]).reset_index(drop=True)
        group = frame.groupby(["store_id", "sku_id"], sort=False)

        def past_stat(column, method, window=28, minimum=5):
            return group[column].transform(
                lambda s: getattr(s.shift(1).rolling(window, min_periods=minimum),
                                  method)())

        medians = {column: past_stat(column, "median")
                   for column in CORE_COLUMNS}
        for column in CORE_COLUMNS:
            median = medians[column]
            abs_dev = (frame[column] - median).abs()
            mad = abs_dev.groupby(
                [frame["store_id"], frame["sku_id"]], sort=False).transform(
                lambda s: s.shift(1).rolling(28, min_periods=5).median())
            std = past_stat(column, "std")
            scale = np.maximum(
                1.4826 * mad.abs().fillna(0.0),
                np.maximum(0.1 * std.fillna(0.0),
                           np.maximum(0.05 * median.abs().fillna(0.0), 0.1)))
            frame[f"z_{column}"] = (
                (frame[column] - median) / scale
            ).replace([np.inf, -np.inf], 0.0).clip(-10, 10).fillna(0.0)

        group = frame.groupby(["store_id", "sku_id"], sort=False)
        roll_mean = group["sales"].transform(
            lambda s: s.rolling(7, min_periods=3).mean())
        roll_std_7 = group["sales"].transform(
            lambda s: s.rolling(7, min_periods=3).std()).fillna(0.0)
        roll_std_28 = group["sales"].transform(
            lambda s: s.rolling(28, min_periods=7).std()).fillna(0.0)
        frame["stock_cover_days"] = (
            frame["inventory"] / (roll_mean + 1.0)).clip(0, 365)
        frame["demand_gap"] = (frame["sales"] - roll_mean).fillna(0.0)
        frame["inventory_change"] = (
            group["inventory"].transform(lambda s: s.pct_change())
            .replace([np.inf, -np.inf], 0.0).clip(-2, 2).fillna(0.0))
        frame["volatility_ratio"] = (
            roll_std_7 / (roll_std_28 + 1e-6)).clip(0, 10)
        frame["sales_cusum_7"] = (
            group["z_sales"].transform(
                lambda s: s.clip(-5, 5).rolling(7, min_periods=3).sum())
            .fillna(0.0))
        return frame

    @staticmethod
    def _matrix(frame: pd.DataFrame) -> np.ndarray:
        return np.nan_to_num(
            frame[FEATURE_COLUMNS].to_numpy(dtype=np.float64),
            nan=0.0, posinf=0.0, neginf=0.0)

    def fit(self, df: pd.DataFrame):
        if df is None or len(df) == 0:
            return self
        features = self._engineer(df)
        matrix = self._matrix(features)
        if len(matrix) >= 30:
            self.model = IsolationForest(
                n_estimators=150, contamination=self.contamination,
                random_state=self.random_state, n_jobs=-1).fit(matrix)
        return self

    # --------------------------------------------------------------- scoring
    def _score(self, frame: pd.DataFrame):
        matrix = self._matrix(frame)
        if self.model is not None:
            raw = -self.model.decision_function(matrix)
            # Map to a stable 0..1 percentile so scores stay comparable.
            scores = pd.Series(raw).rank(pct=True).to_numpy()
            flags = self.model.predict(matrix) == -1
        else:
            scores = np.zeros(len(frame))
            flags = np.zeros(len(frame), dtype=bool)
        z_columns = ["z_sales", "z_inventory", "z_price", "z_web_trend"]
        zmax = np.nanmax(np.abs(frame[z_columns].to_numpy(dtype=float)), axis=1)
        stockout = (frame["inventory"].to_numpy() <= 0) & (
            frame["sales"].to_numpy() > 0)
        overstock = frame["stock_cover_days"].to_numpy() > 45
        level_shift = np.abs(frame["sales_cusum_7"].to_numpy()) > 6
        anomaly_score = (zmax + 0.75 * flags + 2.0 * stockout
                         + 0.35 * scores)
        is_anomaly = ((zmax >= self.threshold)
                      | (flags & (zmax >= 2.2))
                      | stockout | (level_shift & (zmax >= 2.2))
                      | (overstock & (zmax >= 3.0)))
        return zmax, anomaly_score, is_anomaly, flags, scores

    @staticmethod
    def _classify(row) -> tuple[str, str, str]:
        reasons, signals = [], []
        z_sales = float(row.get("z_sales", 0.0))
        z_inventory = float(row.get("z_inventory", 0.0))
        z_price = float(row.get("z_price", 0.0))
        z_web = float(row.get("z_web_trend", 0.0))
        stock_cover = float(row.get("stock_cover_days", 0.0))
        cusum = float(row.get("sales_cusum_7", 0.0))
        if row.get("inventory", 0) <= 0 and row.get("sales", 0) > 0:
            reasons.append("stockout")
            signals.append("inventory_at_zero")
        if stock_cover > 45:
            reasons.append("inventory_glut")
            signals.append(f"stock_cover={stock_cover:.1f}d")
        if z_sales >= 4:
            reasons.append("demand_spike")
            signals.append(f"z_sales={z_sales:.1f}")
        elif z_sales <= -4:
            reasons.append("demand_collapse")
            signals.append(f"z_sales={z_sales:.1f}")
        if z_inventory <= -3:
            reasons.append("inventory_drawdown")
            signals.append(f"z_inventory={z_inventory:.1f}")
        elif z_inventory >= 4:
            reasons.append("inventory_buildup")
            signals.append(f"z_inventory={z_inventory:.1f}")
        if abs(z_price) >= 3:
            reasons.append("price_shock")
            signals.append(f"z_price={z_price:.1f}")
        if z_web >= 3:
            reasons.append("demand_signal_spike")
            signals.append(f"z_web={z_web:.1f}")
        if abs(cusum) > 6:
            reasons.append("level_shift")
            signals.append(f"cusum={cusum:.1f}")
        if not reasons:
            reasons.append("multivariate_outlier")
            signals.append("isolation_forest")
        reasons = list(dict.fromkeys(reasons))
        if "stockout" in reasons or "demand_collapse" in reasons:
            action = "Expedite replenishment and review lost-sales exposure."
        elif "demand_spike" in reasons:
            action = "Review safety stock and expedite open purchase orders."
        elif "inventory_glut" in reasons or "inventory_buildup" in reasons:
            action = "Defer purchase orders and rebalance inventory across stores."
        elif "price_shock" in reasons:
            action = "Validate price data and review elasticity assumptions."
        elif "level_shift" in reasons:
            action = "Refresh baseline; a structural level change may be present."
        else:
            action = "Review with the category manager; verify source data quality."
        return "; ".join(reasons), "; ".join(signals), action

    @staticmethod
    def _severity(score: float, zmax: float) -> str:
        if score >= 18 or zmax >= 10:
            return "critical"
        if score >= 12 or zmax >= 7:
            return "high"
        if score >= 8 or zmax >= 5:
            return "medium"
        return "low"

    def scan(self, df: pd.DataFrame, since=None, include_normal=False,
             limit: int | None = None) -> pd.DataFrame:
        key = (len(df), str(df["date"].min()), str(df["date"].max()))
        if key != self._cache_key or self._cached_scan is None:
            self._cached_scan = self._scan_uncached(df)
            self._cache_key = key
        result = self._cached_scan.copy()
        if since is not None:
            result = result[result["date"] >= pd.Timestamp(since)]
        if not include_normal:
            result = result[result["is_anomaly"]]
        result = result.sort_values(["anomaly_score", "date"],
                                    ascending=[False, False])
        if limit is not None:
            result = result.head(limit)
        return result.reset_index(drop=True)

    def _scan_uncached(self, df: pd.DataFrame) -> pd.DataFrame:
        frame = self._engineer(df)
        zmax, scores, is_anomaly, flags, if_scores = self._score(frame)
        result = frame[["date", "store_id", "sku_id", "sales", "inventory",
                        "price", "web_trend", "stock_cover_days",
                        "z_sales", "z_inventory", "z_price", "z_web_trend",
                        "sales_cusum_7"]].copy()
        result["anomaly_score"] = np.round(scores, 3)
        result["iforest_score"] = np.round(if_scores, 3)
        result["is_anomaly"] = is_anomaly
        result["severity"] = [
            self._severity(score, z) if flag else "normal"
            for score, z, flag in zip(scores, zmax, is_anomaly)]
        classifications = [
            self._classify(row) if flag else
            ("normal", "", "No action required.")
            for row, flag in zip(result.to_dict("records"), is_anomaly)]
        result["reason"] = [item[0] for item in classifications]
        result["signals"] = [item[1] for item in classifications]
        result["recommended_action"] = [item[2] for item in classifications]
        result["severity_rank"] = result["severity"].map(SEVERITY_ORDER)
        return result

    # ---------------------------------------------------------- risk adapter
    def disruption_risk(self, df: pd.DataFrame, sku_id: str | None = None,
                        store_id: str | None = None, days: int = 14) -> dict:
        """Bounded 0-100 disruption risk used by the forecast response."""
        try:
            scanned = self.scan(df)
        except Exception as exc:
            return {"score": 0.0, "level": "low", "drivers": [],
                    "error": type(exc).__name__}
        if scanned.empty:
            return {"score": 0.0, "level": "low", "drivers": [],
                    "latest_anomaly": None, "recent_anomaly_count": 0}
        # Measure recency from the latest observation, not from the latest
        # anomaly. Otherwise a stale anomaly can look recent indefinitely.
        data_max = pd.to_datetime(df["date"]).max()
        cutoff = data_max - pd.Timedelta(days=days)
        recent = scanned[scanned["date"] >= cutoff]
        if sku_id:
            recent = recent[recent["sku_id"].astype(str) == str(sku_id)]
        if store_id:
            recent = recent[recent["store_id"].astype(str) == str(store_id)]
        if recent.empty:
            return {"score": 0.0, "level": "low", "drivers": [],
                    "latest_anomaly": None, "recent_anomaly_count": 0}
        top = recent.sort_values("anomaly_score", ascending=False).iloc[0]
        score = float(min(100.0, top["anomaly_score"] * 10.0))
        level = ("critical" if score >= 70 else "high" if score >= 50
                 else "medium" if score >= 30 else "low")
        latest = {
            "date": str(pd.Timestamp(top["date"]).date()),
            "reason": top["reason"],
            "severity": top["severity"],
            "anomaly_score": float(top["anomaly_score"]),
            "recommended_action": top["recommended_action"],
        }
        return {
            "score": round(score, 1),
            "level": level,
            "drivers": [part.strip() for part in str(top["reason"]).split(";")],
            "latest_anomaly": latest,
            "recent_anomaly_count": int(len(recent)),
        }
