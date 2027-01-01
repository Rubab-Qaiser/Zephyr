"""Storage configuration and helpers."""
import logging
import os
import json
import time
import pandas as pd
from pathlib import Path
from scripts.feature_schema import EVENT_TIME, FEATURE_COLUMNS, PRIMARY_KEY

LOCAL_FALLBACK_DIR = Path("local_storage")
LOCAL_FALLBACK_DIR.mkdir(exist_ok=True)

def _hopsworks_available():
    try:
        import hopsworks
        return True
    except ImportError:
        return False

def save_features(df: pd.DataFrame, name: str = "lahore_weather_features"):
    """Write features to Hopsworks; on failure, downgrade to local Parquet."""
    features = df.reindex(columns=FEATURE_COLUMNS).copy()
    if features["timestamp"].isna().any():
        raise ValueError("Feature rows must include a valid timestamp")
    features["timestamp"] = pd.to_datetime(features["timestamp"], utc=True)
    if "aqi_observed_at" in features:
        features["aqi_observed_at"] = pd.to_datetime(
            features["aqi_observed_at"], utc=True
        )

    if _hopsworks_available() and os.getenv("HOPSWORKS_API_KEY"):
        try:
            import hopsworks
            project = hopsworks.login(api_key_value=os.getenv("HOPSWORKS_API_KEY"))
            fs = project.get_feature_store()
            fg = fs.get_or_create_feature_group(
                name=name, version=3, primary_key=PRIMARY_KEY,
                event_time=EVENT_TIME,
                description=f"Features for {name}"
            )
            fg.insert(features)
            return {"status": "ok", "backend": "hopsworks"}
        except Exception as e:
            reason = repr(e)
            api_key = os.getenv("HOPSWORKS_API_KEY")
            if api_key:
                reason = reason.replace(api_key, "[REDACTED]")
            log_degradation("hopsworks", reason)
            logging.warning("Hopsworks storage failed: %s", reason)

    path = LOCAL_FALLBACK_DIR / f"{name}.parquet"
    features.to_parquet(path, index=False)
    return {"status": "degraded", "backend": "local_parquet", "path": str(path)}

def log_degradation(service: str, reason: str):
    """Log degradation events to local JSONL for dashboard display."""
    log_path = LOCAL_FALLBACK_DIR / "degradation_log.jsonl"
    with open(log_path, "a") as f:
        f.write(json.dumps({"service": service, "reason": reason, "timestamp": pd.Timestamp.now().isoformat()}) + "\n")
def get_feature_group_df(name: str, version: int):
    """Read a feature group from Hopsworks into a DataFrame."""
    import hopsworks
    project = hopsworks.login(api_key_value=os.getenv("HOPSWORKS_API_KEY"))
    fs = project.get_feature_store()
    fg = fs.get_feature_group(name=name, version=version)
    return fg.read()

def get_recent_feature_group_df(name: str, version: int, hours: int = 168):
    """Read only the latest hourly rows needed for agent inference."""
    import hopsworks
    import pandas as pd

    attempts = 3
    delay_seconds = 5
    last_error = None

    for attempt in range(1, attempts + 1):
        project = None
        try:
            project = hopsworks.login(
                api_key_value=os.getenv("HOPSWORKS_API_KEY")
            )
            fs = project.get_feature_store()
            fg = fs.get_feature_group(name=name, version=version)
            end = pd.Timestamp.now(tz="UTC").floor("h")
            start = end - pd.Timedelta(hours=hours - 1)
            return fg.filter(fg.timestamp >= start).read()
        except Exception as exc:
            last_error = exc
            logging.warning(
                "Recent feature read attempt %d/%d failed: %r",
                attempt,
                attempts,
                exc,
            )
            if attempt < attempts:
                time.sleep(delay_seconds)

    raise RuntimeError(
        f"Failed to read recent feature group after {attempts} attempts"
    ) from last_error

def save_targets(df: pd.DataFrame, name: str, version: int = 1):
    """Write targets to Hopsworks; local fallback on failure."""
    if _hopsworks_available() and os.getenv("HOPSWORKS_API_KEY"):
        try:
            import hopsworks
            project = hopsworks.login(api_key_value=os.getenv("HOPSWORKS_API_KEY"))
            fs = project.get_feature_store()
            fg = fs.get_or_create_feature_group(
                name=name, version=version,
                primary_key=["timestamp"], event_time="timestamp",
                description="24h-ahead targets for Lahore weather",
                online_enabled=False,
            )
            fg.insert(df, write_options={"wait_for_job": True})
            return {"status": "ok", "backend": "hopsworks"}
        except Exception as e:
            log_degradation("hopsworks_targets", repr(e))
    path = LOCAL_FALLBACK_DIR / f"{name}_v{version}.parquet"
    df.to_parquet(path, index=False)
    return {"status": "degraded", "backend": "local_parquet", "path": str(path)}

def save_feature_group_records(df: pd.DataFrame, name: str, version: int,
                               primary_key: list, event_time: str,
                               description: str):
    """Insert agent records into a versioned Hopsworks feature group."""
    if _hopsworks_available() and os.getenv("HOPSWORKS_API_KEY"):
        try:
            import hopsworks

            project = hopsworks.login(api_key_value=os.getenv("HOPSWORKS_API_KEY"))
            fs = project.get_feature_store()
            fg = fs.get_or_create_feature_group(
                name=name,
                version=version,
                primary_key=primary_key,
                event_time=event_time,
                description=description,
                online_enabled=False,
            )
            fg.insert(df, write_options={"wait_for_job": True})
            return {"status": "ok", "backend": "hopsworks"}
        except Exception as exc:
            log_degradation(f"hopsworks_{name}", repr(exc))

    path = LOCAL_FALLBACK_DIR / f"{name}_v{version}.parquet"
    df.to_parquet(path, index=False)
    return {"status": "degraded", "backend": "local_parquet", "path": str(path)}

def save_forecast_ledger(df: pd.DataFrame):
    return save_feature_group_records(
        df,
        name="lahore_forecast_ledger",
        version=1,
        primary_key=["timestamp", "target"],
        event_time="timestamp",
        description="24-hour forecast ledger",
    )

def save_agent_call_log(df: pd.DataFrame):
    return save_feature_group_records(
        df,
        name="lahore_agent_call_log",
        version=1,
        primary_key=["call_id"],
        event_time="timestamp",
        description="Agent LLM call audit log",
    )

def save_alerts(alerts):
    import pandas as pd
    import uuid

    df = pd.DataFrame(alerts)
    if df.empty:
        df = pd.DataFrame(columns=[
            "metric", "value", "level", "audience", "threshold", "message"
        ])
    df["timestamp"] = pd.Timestamp.now(tz="UTC")
    df["alert_id"] = [str(uuid.uuid4()) for _ in range(len(df))]
    return save_feature_group_records(
        df,
        name="lahore_alert_log",
        version=1,
        primary_key=["alert_id"],
        event_time="timestamp",
        description="Rule-based weather alerts",
    )

def log_agent_call(agent, llm, latency_ms=None, alert_metric=None, **extra):
    import pandas as pd
    import uuid

    row = {
        "call_id": str(uuid.uuid4()),
        "timestamp": pd.Timestamp.now(tz="UTC"),
        "agent": agent,
        "status": llm["status"],
        "latency_ms": latency_ms or 0,
        "prompt_hash": llm["prompt_hash"],
        "response_preview": llm.get("text", "")[:500],
        "error": llm.get("error"),
    }
    if alert_metric:
        row["response_preview"] = (
            f"{alert_metric}: {row['response_preview']}"
        )[:500]
    row.update(extra)
    return save_agent_call_log(pd.DataFrame([row]))

def save_drift_log(df: pd.DataFrame):
    return save_feature_group_records(
        df,
        name="lahore_drift_log",
        version=1,
        primary_key=["event_id"],
        event_time="timestamp",
        description="Weather feature drift events",
    )

def save_drift_events(events):
    import pandas as pd
    import uuid

    df = pd.DataFrame(events)
    if df.empty:
        df = pd.DataFrame(columns=[
            "metric", "drift_type", "score", "threshold", "drifted", "action"
        ])
    df["event_id"] = [str(uuid.uuid4()) for _ in range(len(df))]
    df["timestamp"] = pd.Timestamp.now(tz="UTC")
    return save_feature_group_records(
        df,
        name="lahore_drift_log",
        version=1,
        primary_key=["event_id"],
        event_time="timestamp",
        description="Data and model drift events",
    )

def save_model(model, name: str, metrics: dict, version: int = 1, local_path: str = None):
    """Upload a local model artifact to Hopsworks Model Registry."""
    import joblib
    if local_path is None:
        os.makedirs("models", exist_ok=True)
        local_path = f"models/{name}_v{version}.joblib"
        joblib.dump(model, local_path)

    if _hopsworks_available() and os.getenv("HOPSWORKS_API_KEY"):
        try:
            import hopsworks
            project = hopsworks.login(api_key_value=os.getenv("HOPSWORKS_API_KEY"))
            mr = project.get_model_registry()
            hm = mr.python.create_model(
                name=name,
                metrics=metrics,
                description=f"Lahore weather model: {name}",
            )
            hm.save(local_path)
            return {"status": "ok", "backend": "hopsworks", "local": local_path}
        except Exception as e:
            log_degradation("hopsworks_model_registry", repr(e))
            return {
                "status": "degraded",
                "backend": "local_joblib",
                "local": local_path,
                "error": repr(e),
            }
    return {
        "status": "degraded",
        "backend": "local_joblib",
        "local": local_path,
        "error": "Hopsworks is unavailable or HOPSWORKS_API_KEY is unset",
    }