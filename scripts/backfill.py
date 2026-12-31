"""Backfill historical hourly features from Open-Meteo (weather + air quality)."""
import os
import sys
from pathlib import Path

import pandas as pd
import requests

if __package__:
    from storage import save_features
else:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from storage import save_features

LAT = 31.5497
LON = 74.3436
PAST_DAYS = 60  # Open-Meteo supports up to 92; start with 60 to keep the first run fast
START_DATE = "2024-12-31"
END_DATE = "2026-12-30"

def fetch_openmeteo_history_weather(past_days=PAST_DAYS):
    # Weather backfill: Open-Meteo Historical Weather API
    url = (
    "https://archive-api.open-meteo.com/v1/archive"
    f"?latitude={LAT}&longitude={LON}"
    f"&start_date={START_DATE}&end_date={END_DATE}"
    "&hourly=temperature_2m,relative_humidity_2m,wind_speed_10m,wind_direction_10m,"
    "precipitation,precipitation_probability,uv_index"
    "&timezone=UTC"
    )
    r = requests.get(url, timeout=60)
    r.raise_for_status()
    return r.json()

def fetch_openmeteo_history_air(past_days=PAST_DAYS):
    url = (
        "https://air-quality-api.open-meteo.com/v1/air-quality"
        f"?latitude={LAT}&longitude={LON}"
        f"&start_date={START_DATE}&end_date={END_DATE}"
        "&hourly=us_aqi,pm2_5,pm10,uv_index"
        "&domains=cams_global"
        "&timezone=UTC"
    )
    r = requests.get(url, timeout=60)
    r.raise_for_status()
    return r.json()

def build_history_df():
    w = fetch_openmeteo_history_weather()
    a = fetch_openmeteo_history_air()

    wh = w["hourly"]
    ah = a["hourly"]

    df_w = pd.DataFrame({
        "timestamp": pd.to_datetime(wh["time"], utc=True),
        "temperature": wh["temperature_2m"],
        "humidity": wh["relative_humidity_2m"],
        "wind_speed": wh["wind_speed_10m"],
        "wind_direction": wh["wind_direction_10m"],
        "precipitation_amount": wh["precipitation"],
    })

    df_a = pd.DataFrame({
        "timestamp": pd.to_datetime(ah["time"], utc=True),
        "aqi": ah["us_aqi"],
        "pm2_5": ah["pm2_5"],
        "pm10": ah["pm10"],
        "uv_index": ah["uv_index"],
    })

    df = df_w.merge(df_a, on="timestamp", how="outer").sort_values("timestamp")

    # Metadata columns matching live ingestion schema
    df["data_origin"] = "backfill_openmeteo_archive"
    df["precipitation_probability"] = pd.Series(index=df.index, dtype="float64")
    df["aqi_observed_at"] = df["timestamp"]
    df["aqi_ow"] = pd.Series(index=df.index, dtype="float64")
    df["source_weather"] = "open-meteo-history"
    df["source_aqi"] = "open-meteo-air-quality-history"
    df["source_uv"] = "open-meteo-air-quality-history"

    return df

if __name__ == "__main__":
    df = build_history_df()
    print(f"Backfill rows: {len(df)}, range: {df['timestamp'].min()} → {df['timestamp'].max()}")
    print(df.tail(3).to_string())
    # Coverage
    required = ["temperature", "humidity", "wind_speed", "wind_direction",
            "precipitation_amount", "precipitation_probability", "uv_index",
            "aqi", "pm2_5", "pm10"]
    for col in required:
        missing_pct = df[col].isna().mean() * 100
        print(f"{col}: {missing_pct:.1f}% missing")

    # Sanity
    assert (df["humidity"].dropna() <= 100).all(), "humidity > 100"
    assert (df["wind_speed"].dropna() >= 0).all(), "negative wind speed"
    assert (df["aqi"].dropna() >= 0).all(), "negative AQI"
    result = save_features(df, name="lahore_weather_features")
    print("Storage result:", result)
    if result.get("backend") != "hopsworks":
        raise RuntimeError("Backfill was not saved to Hopsworks")