"""Build 24h-ahead targets from the feature group and store them."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd
from storage import get_feature_group_df, save_targets

TARGET_COLUMNS = [
    "temperature", "humidity", "wind_speed", "wind_direction",
    "precipitation_amount", "precipitation_probability",
    "uv_index", "aqi", "pm2_5", "pm10",
]

def build_targets():
    df = get_feature_group_df("lahore_weather_features", version=3)
    df = df.sort_values("timestamp").reset_index(drop=True)

    targets = df[["timestamp"]].copy()
    for col in TARGET_COLUMNS:
        targets[f"{col}_24h_ahead"] = df[col].shift(-24)

    # Drop the last 24 rows (they have no target yet)
    targets = targets.dropna(subset=[f"{c}_24h_ahead" for c in TARGET_COLUMNS], how="all")

    return targets

if __name__ == "__main__":
    targets = build_targets()
    print(f"Target rows: {len(targets)}")
    print(f"Range: {targets['timestamp'].min()} → {targets['timestamp'].max()}")
    print(targets.tail(3).to_string())
    result = save_targets(targets, name="lahore_weather_targets", version=1)
    print("Storage result:", result)
    if result.get("backend") != "hopsworks":
        raise RuntimeError(f"Target storage did not reach Hopsworks: {result}")