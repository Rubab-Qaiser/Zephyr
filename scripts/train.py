"""
Training pipeline for Lahore weather forecasting.
Stage 1-4: load, join, lag features, time split, naive baseline.
"""
import json
import numpy as np
import pandas as pd
from pathlib import Path
from dotenv import load_dotenv
load_dotenv(Path(__file__).resolve().parent.parent / ".env") 
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from storage import get_feature_group_df

# ---------- Config ----------
CONTINUOUS_TARGETS = [
    "temperature_24h_ahead",
    "humidity_24h_ahead",
    "wind_speed_24h_ahead",
    "wind_direction_sin_24h_ahead",
    "wind_direction_cos_24h_ahead",
    "precipitation_amount_24h_ahead",
    "uv_index_24h_ahead",
    "aqi_24h_ahead",
    "pm2_5_24h_ahead",
    "pm10_24h_ahead",
]
BINARY_TARGET = "precipitation_occurred_24h_ahead"

FEATURE_BASE = [
    "temperature", "humidity", "wind_speed", "wind_direction",
    "precipitation_amount", "precipitation_probability", "uv_index",
    "aqi", "pm2_5", "pm10",
]

def add_circular_wind_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    radians = np.deg2rad(df["wind_direction"])
    df["wind_direction_sin"] = np.sin(radians)
    df["wind_direction_cos"] = np.cos(radians)
    return df

def load_and_join():
    features = get_feature_group_df("lahore_weather_features", version=3)
    targets = get_feature_group_df("lahore_weather_targets", version=2)
    df = features.merge(targets, on="timestamp", how="inner")
    df = df.sort_values("timestamp").reset_index(drop=True)
    return df

def add_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df = add_circular_wind_features(df)
    for col in FEATURE_BASE:
        if col in df.columns:
            df[f"{col}_lag_24h"] = df[col].shift(24)
            df[f"{col}_lag_48h"] = df[col].shift(48)
            df[f"{col}_lag_168h"] = df[col].shift(168)

    for col in ("wind_direction_sin", "wind_direction_cos"):
        df[f"{col}_lag_24h"] = df[col].shift(24)
        df[f"{col}_lag_48h"] = df[col].shift(48)
        df[f"{col}_lag_168h"] = df[col].shift(168)

    df["temperature_rolling_mean_24h"] = df["temperature"].rolling(24).mean()
    df["aqi_rolling_mean_24h"] = df["aqi"].rolling(24).mean()
    df["pm2_5_rolling_mean_24h"] = df["pm2_5"].rolling(24).mean()

    df["hour"] = df["timestamp"].dt.hour
    df["day_of_week"] = df["timestamp"].dt.dayofweek
    df["month"] = df["timestamp"].dt.month
    return df

def evaluate(y_true, y_pred):
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    mask = ~(pd.isna(y_true) | pd.isna(y_pred))
    y_true, y_pred = y_true[mask], y_pred[mask]
    if len(y_true) == 0:
        return {"rmse": None, "mae": None, "r2": None, "n": 0}
    return {
        "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "r2": float(r2_score(y_true, y_pred)),
        "n": int(len(y_true)),
    }

if __name__ == "__main__":
    print("Loading features + targets...")
    df = load_and_join()
    print(f"Joined rows: {len(df)}, range: {df['timestamp'].min()} -> {df['timestamp'].max()}")

    df = add_features(df)

    split_idx = int(len(df) * 0.8)
    train_df = df.iloc[:split_idx].copy()
    val_df = df.iloc[split_idx:].copy()
    print(f"Train rows: {len(train_df)} ({train_df['timestamp'].min()} -> {train_df['timestamp'].max()})")
    print(f"Val rows:   {len(val_df)} ({val_df['timestamp'].min()} -> {val_df['timestamp'].max()})")

    # Naive baseline: prediction = value from 24h ago
    naive_results = {}
    for target in CONTINUOUS_TARGETS:
        base = target.replace("_24h_ahead", "")
        lag_col = f"{base}_lag_24h"
        if lag_col not in val_df.columns:
            print(f"WARN: missing lag column {lag_col}")
            continue
        naive_results[target] = evaluate(val_df[target], val_df[lag_col])

    # Binary target class balance
    binary_balance = val_df[BINARY_TARGET].value_counts(dropna=False).to_dict()

    out = {"naive_baseline": naive_results, "binary_class_balance_val": binary_balance}
    with open("naive_baseline.json", "w") as f:
        json.dump(out, f, indent=2, default=str)

    print("\n--- Naive baseline (validation) ---")
    for k, v in naive_results.items():
        print(f"{k:40s} RMSE={v['rmse']:.3f} MAE={v['mae']:.3f} R2={v['r2']:.3f} n={v['n']}")
    print("\nBinary class balance (validation):", binary_balance)