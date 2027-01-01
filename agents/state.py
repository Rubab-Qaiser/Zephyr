"""Typed state for the LangGraph agent pipeline."""
from typing import Any, Dict, List, Optional


class AgentState(Dict[str, Any]):
    run_id: Optional[str]
    timestamp: Optional[str]
    forecasts: Dict[str, float]
    alerts: List[Dict[str, Any]]
    report: Optional[str]
    drift_features: Optional[Any]
    drift_events: List[Dict[str, Any]]
    forecast_ledger_rows: List[Dict[str, Any]]
    agent_call_log: List[Dict[str, Any]]
