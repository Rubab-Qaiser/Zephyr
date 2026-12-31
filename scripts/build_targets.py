"""Build 24h-ahead targets from the feature group and store them."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
from storage import get_feature_group_df, save_targets

TARGET_COLUMNS = [
    "temperature", "humidity", "wind_speed",
    "precipitation_amount",
    "uv_index", "aqi", "pm2_5", "pm10",
]

def build_targets():
    df = get_feature_group_df("lahore_weather_features", version=3)
    df = df.sort_values("timestamp").reset_index(drop=True)

    targets = df[["timestamp"]].copy()
    for col in TARGET_COLUMNS:
        targets[f"{col}_24h_ahead"] = df[col].shift(-24)

    wind_direction = df["wind_direction"].shift(-24)
    wind_direction_radians = np.deg2rad(wind_direction)
    targets["wind_direction_sin_24h_ahead"] = np.sin(wind_direction_radians)
    targets["wind_direction_cos_24h_ahead"] = np.cos(wind_direction_radians)

    precipitation_amount = targets["precipitation_amount_24h_ahead"]
    targets["precipitation_occurred_24h_ahead"] = (
        (precipitation_amount > 0).where(precipitation_amount.notna())
    ).astype("Int8")

    # Drop the last 24 rows (they have no target yet)
    targets = targets.dropna(subset=[
        f"{c}_24h_ahead" for c in TARGET_COLUMNS
    ] + [
        "wind_direction_sin_24h_ahead",
        "wind_direction_cos_24h_ahead",
        "precipitation_occurred_24h_ahead",
    ], how="all")

    return targets

if __name__ == "__main__":
    targets = build_targets()
    print(f"Target rows: {len(targets)}")
    print(f"Range: {targets['timestamp'].min()} → {targets['timestamp'].max()}")
    print(targets.tail(3).to_string())
    result = save_targets(targets, name="lahore_weather_targets", version=2)
    print("Storage result:", result)
    if result.get("backend") != "hopsworks":
        raise RuntimeError(f"Target storage did not reach Hopsworks: {result}")