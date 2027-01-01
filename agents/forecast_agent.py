"""Build 24-hour forecasts using the same features as training."""
import json
import os
import sys
from pathlib import Path

import joblib
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.feature_engineering import add_features
from storage import (
    get_feature_group_df,
    get_recent_feature_group_df,
    save_forecast_ledger,
)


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


def _load_champion_map():
    path = Path("training_results.json")
    if path.exists():
        results = json.loads(path.read_text())
        if "champions" in results:
            return {
                target: details["model"]
                for target, details in results["champions"].items()
            }
        model_sections = {
            "ridge": results.get("ridge", {}),
            "rf": results.get("rf", {}),
            "lstm": results.get("lstm", {}),
        }
        champions = {}
        for target in CONTINUOUS_TARGETS:
            candidates = []
            for name, metrics in model_sections.items():
                value = metrics.get(target, {}).get("rmse")
                if value is not None:
                    candidates.append((value, name))
            if candidates:
                champions[target] = min(candidates)[1]
        if champions:
            return champions

    fg = get_feature_group_df("lahore_model_champions", version=1)
    return dict(zip(fg["target"], fg["champion_model"]))


def _load_model(champion):
    path = Path(f"models/{champion}_multioutput.joblib")
    if path.exists():
        return joblib.load(path)

    registry_name = f"{champion}_multioutput"
    import hopsworks

    project = hopsworks.login(api_key_value=os.getenv("HOPSWORKS_API_KEY"))
    mr = project.get_model_registry()
    model = mr.get_model(name=registry_name, version=1)
    if model is None:
        raise RuntimeError(f"Model not found: {registry_name}")
    model_dir = model.download()
    return joblib.load(Path(model_dir) / f"{registry_name}.joblib")


def forecast_agent(state):
    features = get_recent_feature_group_df("lahore_weather_features", version=3)
    features = features.sort_values("timestamp").tail(168).copy()
    engineered = add_features(features)
    latest = engineered.iloc[-1:].copy()

    champions = _load_champion_map()
    forecasts = {}
    model_used = {}
    models = {}
    for target in CONTINUOUS_TARGETS:
        champion = champions.get(target)
        if not champion:
            raise RuntimeError(f"No champion configured for {target}")
        if champion not in models:
            models[champion] = _load_model(champion)
        model = models[champion]
        feature_cols = getattr(model, "feature_names_in_", None)
        if feature_cols is None:
            raise RuntimeError(f"{champion} model has no saved feature schema")
        X = latest[list(feature_cols)].fillna(0)
        prediction = model.predict(X)
        index = CONTINUOUS_TARGETS.index(target)
        value = float(prediction[0][index])
        forecasts[target] = value
        model_used[target] = champion

    run_id = state.get("run_id") or pd.Timestamp.now(tz="UTC").isoformat()
    timestamp = latest["timestamp"].iloc[0]
    ledger_rows = [
        {
            "timestamp": timestamp,
            "target": target,
            "forecast_value": value,
            "model_used": model_used[target],
            "run_id": run_id,
        }
        for target, value in forecasts.items()
    ]
    state["forecast_timestamp"] = timestamp.isoformat()
    state["forecasts"] = forecasts
    state["model_used"] = model_used
    state["forecast_ledger_rows"] = ledger_rows
    state["run_id"] = run_id
    state["drift_features"] = features
    state["forecast_storage"] = save_forecast_ledger(
        pd.DataFrame(ledger_rows)
    )
    return state
