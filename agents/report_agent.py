"""Generate a human-readable weather report."""
from datetime import datetime, timezone
from agents.llm_client import generate_text


def report_agent(state):
    forecasts = state.get("forecasts", {})
    alerts = state.get("alerts", [])
    prompt = (
        "Create a concise 24-hour Lahore weather operations report. "
        f"Forecasts: {forecasts}. Alerts: {alerts}. "
        "Use only supplied values."
    )
    llm = generate_text(prompt, "You are a concise weather report writer.")
    state["report"] = llm["text"]
    state["report_generated_at"] = datetime.now(timezone.utc).isoformat()
    state["report_llm_status"] = llm["status"]
    return state
