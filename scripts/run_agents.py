"""
LangGraph agent orchestration: Forecast → Alert → Report, and Forecast → Alert → Drift.
Shared state: AgentState dict persisted via Forecast Ledger.
"""
import json
import uuid
import sys
from pathlib import Path
from datetime import datetime, timezone
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from langgraph.graph import StateGraph, END
from agents.state import AgentState
from agents.forecast_agent import forecast_agent
from agents.alert_agent import alert_agent
from agents.report_agent import report_agent
from agents.drift_agent import drift_agent

def build_graph():
    graph = StateGraph(AgentState)
    graph.add_node("forecast", forecast_agent)
    graph.add_node("alert", alert_agent)
    graph.add_node("report", report_agent)
    graph.add_node("drift", drift_agent)

    graph.set_entry_point("forecast")
    graph.add_edge("forecast", "alert")
    graph.add_edge("alert", "report")
    graph.add_edge("report", "drift")
    graph.add_edge("drift", END)

    return graph.compile()

def run():
    app = build_graph()
    run_id = str(uuid.uuid4())
    now = datetime.now(timezone.utc).isoformat()
    initial_state = {
        "run_id": run_id,
        "timestamp": now,
    }
    result = app.invoke(initial_state)

    # Summarize
    print("=" * 60)
    print(f"Agent run {run_id}")
    print(f"Forecast targets: {len(result.get('forecasts', result.get('forecast', {})))}")
    print(f"Alerts: {len(result.get('alerts', []))}")
    print(f"Drift events: {len(result.get('drift_events', []))}")
    print(f"Retrain requested: {result.get('retrain_requested', False)}")
    print(f"Weather report length: {len(result.get('weather_report', ''))} chars")
    print("=" * 60)

    return result

if __name__ == "__main__":
    result = run()
    with open("agent_run_result.json", "w") as f:
        json.dump(result, f, indent=2, default=str)
    print("Saved agent_run_result.json")