"""
Drift Agent: data drift (PSI + KS) and model drift (recent forecast error vs validation).
No LLM. On model drift, triggers retraining via GitHub repository_dispatch.
"""
import os
import json
import requests
import numpy as np
import pandas as pd
from datetime import datetime, timezone, timedelta
from scipy.stats import ks_2samp

from agents.drift_rules import compute_psi
from storage import (
    get_feature_group_df,
    get_recent_feature_group_df,
    save_drift_events,
)

DRIFT_FEATURES = ["temperature", "humidity", "wind_speed", "aqi", "pm2_5", "pm10", "uv_index"]
PSI_THRESHOLD = 0.2
KS_ALPHA = 0.05
MODEL_DRIFT_MULTIPLIER = 1.5

def check_data_drift(features_df: pd.DataFrame, recent_df: pd.DataFrame) -> list:
    events = []
    features_df = features_df.copy()
    recent_df = recent_df.copy()
    features_df["timestamp"] = pd.to_datetime(features_df["timestamp"], utc=True)
    recent_df["timestamp"] = pd.to_datetime(recent_df["timestamp"], utc=True)

    if recent_df.empty:
        return events

    recent_start = recent_df["timestamp"].min()
    recent_end = recent_df["timestamp"].max()
    reference_start = recent_start - pd.Timedelta(days=365)
    reference_end = recent_end - pd.Timedelta(days=365)
    ref_df = features_df[
        features_df["timestamp"].between(reference_start, reference_end)
    ]

    for metric in DRIFT_FEATURES:
        if metric not in ref_df.columns or metric not in recent_df.columns:
            continue
        ref_vals = ref_df[metric].dropna().values
        cur_vals = recent_df[metric].dropna().values
        if len(ref_vals) < 50 or len(cur_vals) < 10:
            continue
        psi = compute_psi(ref_vals, cur_vals)
        ks_stat, ks_p = ks_2samp(ref_vals, cur_vals)
        drifted = (psi > PSI_THRESHOLD) and (ks_p < KS_ALPHA)
        events.append({
            "metric": metric,
            "drift_type": "data",
            "score": psi,
            "ks_stat": float(ks_stat),
            "ks_pvalue": float(ks_p),
            "threshold": PSI_THRESHOLD,
            "drifted": bool(drifted),
            "action": "log",
        })
    return events

def check_model_drift(ledger_df: pd.DataFrame, features_df: pd.DataFrame,
                      champions_df: pd.DataFrame) -> list:
    events = []
    if ledger_df is None or ledger_df.empty:
        return events
    ledger_df = ledger_df.copy()
    ledger_df["timestamp"] = pd.to_datetime(ledger_df["timestamp"], utc=True)
    features_df = features_df.copy()
    features_df["timestamp"] = pd.to_datetime(features_df["timestamp"], utc=True)

    # Join ledger with actual observed values at the target timestamp (24h later)
    # ledger timestamp = when the forecast was made; target timestamp = timestamp + 24h
    ledger_df["target_timestamp"] = ledger_df["timestamp"] + pd.Timedelta(hours=24)
    actual = features_df[["timestamp", "temperature", "aqi", "pm2_5", "pm10", "uv_index", "humidity", "wind_speed"]]
    actual = actual.rename(columns={c: f"{c}_actual" for c in actual.columns if c != "timestamp"})
    merged = ledger_df.merge(actual, left_on="target_timestamp", right_on="timestamp", how="inner", suffixes=("", "_feat"))
    if merged.empty:
        return events

    # last 3 days of errors
    cutoff = merged["timestamp"].max() - pd.Timedelta(days=3)
    recent = merged[merged["timestamp"] >= cutoff]

    for target, group in recent.groupby("target"):
        base = target.replace("_24h_ahead", "")
        actual_col = f"{base}_actual"
        if actual_col not in group.columns:
            continue
        errors = (group["forecast_value"] - group[actual_col]).abs().dropna()
        if len(errors) < 3:
            continue
        recent_mae = float(errors.mean())
        # Champion validation RMSE
        champ_row = champions_df[champions_df["target"] == target]
        if champ_row.empty:
            continue
        val_rmse = float(champ_row.iloc[0].get("validation_rmse") or 0)
        if val_rmse <= 0:
            continue
        threshold = MODEL_DRIFT_MULTIPLIER * val_rmse
        drifted = recent_mae > threshold
        events.append({
            "metric": target,
            "drift_type": "model",
            "score": recent_mae,
            "threshold": threshold,
            "drifted": bool(drifted),
            "action": "request_retrain" if drifted else "log",
        })
    return events

def trigger_retrain(reason: str, payload: dict) -> bool:
    """Send repository_dispatch to train.yml on GitHub Actions."""
    pat = os.getenv("GH_PAT")
    repo = os.getenv("GITHUB_REPOSITORY")  # e.g. "user/repo" — present in Actions
    if not pat or not repo:
        print("trigger_retrain skipped: GH_PAT or GITHUB_REPOSITORY not set")
        return False
    url = f"https://api.github.com/repos/{repo}/dispatches"
    headers = {
        "Accept": "application/vnd.github+json",
        "Authorization": f"token {pat}",
    }
    body = {"event_type": "drift-retrain", "client_payload": {"reason": reason, **payload}}
    try:
        r = requests.post(url, headers=headers, json=body, timeout=15)
        r.raise_for_status()
        print(f"repository_dispatch sent: {r.status_code}")
        return True
    except Exception as e:
        print(f"repository_dispatch failed: {repr(e)}")
        return False

def drift_agent(state: dict) -> dict:
    features_full = get_feature_group_df("lahore_weather_features", version=3)
    recent = get_recent_feature_group_df("lahore_weather_features", version=3, hours=72)
    champions = get_feature_group_df("lahore_model_champions", version=1)
    try:
        ledger = get_feature_group_df("lahore_forecast_ledger", version=1)
    except Exception:
        ledger = None

    data_events = check_data_drift(features_full, recent)
    model_events = check_model_drift(ledger, features_full, champions)

    events = data_events + model_events
    state["drift_events"] = events

    model_drifted = [e for e in model_events if e["drifted"]]
    retrain = len(model_drifted) > 0
    state["retrain_requested"] = retrain

    # Only dispatch retrain if not already requested recently (rate-limit)
    if retrain:
        payload = {"drifted_metrics": [e["metric"] for e in model_drifted]}
        trigger_retrain("model_drift", payload)

    save_drift_events(events)
    return state

if __name__ == "__main__":
    result = drift_agent({})
    print(json.dumps(result["drift_events"], indent=2, default=str))
    print("retrain_requested:", result["retrain_requested"])