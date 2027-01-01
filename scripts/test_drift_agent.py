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

    reference = pd.DataFrame({
        "temperature": same,
        "humidity": rng.normal(60, 5, 1000),
        "wind_speed": rng.normal(5, 1, 1000),
        "aqi": rng.normal(80, 10, 1000),
        "pm2_5": rng.normal(30, 5, 1000),
        "pm10": rng.normal(40, 8, 1000),
        "uv_index": rng.normal(4, 1, 1000),
    })
    recent = reference.iloc[-72:].copy()
    recent["temperature"] = drifted[-72:]
    events = check_data_drift(reference, recent)
    print("check_data_drift:")
    for event in events:
        print(event)


if __name__ == "__main__":
    main()
