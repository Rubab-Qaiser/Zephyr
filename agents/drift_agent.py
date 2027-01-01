"""Lightweight drift detector and audit writer."""
import uuid
from datetime import datetime, timezone

import pandas as pd

from storage import save_drift_log


def drift_agent(state):
    features = state.get("drift_features")
    drift_rows = []

    if features is not None:
        for metric in ("temperature", "humidity", "wind_speed", "aqi", "pm2_5", "pm10"):
            if metric not in features:
                continue
            series = features[metric].dropna()
            if len(series) < 48:
                continue
            recent = series.tail(24)
            baseline = series.iloc[:-24]
            threshold = max(float(baseline.std()), 1e-6) * 3
            score = abs(float(recent.mean() - baseline.mean()))
            if score > threshold:
                drift_rows.append({
                    "event_id": str(uuid.uuid4()),
                    "timestamp": datetime.now(timezone.utc),
                    "metric": metric,
                    "drift_type": "mean_shift",
                    "score": score,
                    "threshold": threshold,
                    "action": "monitor",
                })

    state["drift_events"] = drift_rows
    state["drift_log_storage"] = save_drift_log(pd.DataFrame(drift_rows))
    return state
