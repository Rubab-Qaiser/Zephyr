"""Standalone drift tests using synthetic data."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from agents.drift_agent import check_data_drift
from agents.drift_rules import compute_psi


def main():
    rng = np.random.default_rng(42)
    same = rng.normal(20, 2, 1000)
    drifted = rng.normal(30, 2, 1000)
    print("PSI same:", round(compute_psi(same, same.copy()), 6))
    print("PSI drift:", round(compute_psi(same, drifted), 6))

    import pandas as pd

    recent_end = pd.Timestamp("2027-01-01", tz="UTC")
    recent = pd.DataFrame({
        "timestamp": pd.date_range(recent_end - pd.Timedelta(hours=71), recent_end, freq="h"),
        "temperature": drifted[-72:],
        "humidity": rng.normal(60, 5, 72),
        "wind_speed": rng.normal(5, 1, 72),
        "aqi": rng.normal(80, 10, 72),
        "pm2_5": rng.normal(30, 5, 72),
        "pm10": rng.normal(40, 8, 72),
        "uv_index": rng.normal(4, 1, 72),
    })
    reference = recent.copy()
    reference["timestamp"] = reference["timestamp"] - pd.Timedelta(days=365)
    reference["temperature"] = same[-72:]
    reference["humidity"] = rng.normal(60, 5, 72)
    reference["wind_speed"] = rng.normal(5, 1, 72)
    reference["aqi"] = rng.normal(80, 10, 72)
    reference["pm2_5"] = rng.normal(30, 5, 72)
    reference["pm10"] = rng.normal(40, 8, 72)
    reference["uv_index"] = rng.normal(4, 1, 72)
    reference = pd.concat([reference, recent], ignore_index=True)
    events = check_data_drift(reference, recent)
    print("check_data_drift:")
    for event in events:
        print(event)


if __name__ == "__main__":
    main()
