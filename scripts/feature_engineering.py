"""Shared feature engineering for training and agent inference."""
import numpy as np
import pandas as pd


FEATURE_BASE = [
    "temperature", "humidity", "wind_speed", "wind_direction",
    "precipitation_amount", "precipitation_probability", "uv_index",
    "aqi", "pm2_5", "pm10",
]


def add_circular_wind_features(df: pd.DataFrame) -> pd.DataFrame:
    result = df.copy()
    radians = np.deg2rad(result["wind_direction"])
    result["wind_direction_sin"] = np.sin(radians)
    result["wind_direction_cos"] = np.cos(radians)
    return result


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    result = add_circular_wind_features(df)
    for col in FEATURE_BASE:
        if col in result:
            result[f"{col}_lag_24h"] = result[col].shift(24)
            result[f"{col}_lag_48h"] = result[col].shift(48)
            result[f"{col}_lag_168h"] = result[col].shift(168)

    for col in ("wind_direction_sin", "wind_direction_cos"):
        result[f"{col}_lag_24h"] = result[col].shift(24)
        result[f"{col}_lag_48h"] = result[col].shift(48)
        result[f"{col}_lag_168h"] = result[col].shift(168)

    result["temperature_rolling_mean_24h"] = result["temperature"].rolling(24).mean()
    result["aqi_rolling_mean_24h"] = result["aqi"].rolling(24).mean()
    result["pm2_5_rolling_mean_24h"] = result["pm2_5"].rolling(24).mean()
    result["hour"] = result["timestamp"].dt.hour
    result["day_of_week"] = result["timestamp"].dt.dayofweek
    result["month"] = result["timestamp"].dt.month
    return result
