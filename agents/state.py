from typing import TypedDict, Optional

class AgentState(TypedDict, total=False):
    run_id: str
    timestamp: str
    forecasts: dict
    forecast: dict
    alerts: list
    weather_report: str
    drift_events: list
    retrain_requested: bool
    errors: list