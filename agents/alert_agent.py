"""Rule-based alert evaluation with optional LLM prose."""
import time
import uuid
from datetime import datetime, timezone

from agents.llm_client import generate_text
from storage import save_agent_call_log


RULES = [
    ("temperature_24h_ahead", "high_temperature", 35.0, ">"),
    ("uv_index_24h_ahead", "high_uv", 8.0, ">"),
    ("aqi_24h_ahead", "high_aqi", 150.0, ">"),
    ("pm2_5_24h_ahead", "high_pm2_5", 35.0, ">"),
    ("pm10_24h_ahead", "high_pm10", 50.0, ">"),
    ("precipitation_amount_24h_ahead", "heavy_rain", 10.0, ">"),
]


def alert_agent(state):
    started = time.monotonic()
    forecasts = state.get("forecasts", {})
    alerts = []
    for target, alert_type, threshold, operator in RULES:
        value = forecasts.get(target)
        if value is None:
            continue
        triggered = value > threshold if operator == ">" else value < threshold
        if triggered:
            alerts.append({
                "target": target,
                "type": alert_type,
                "value": value,
                "threshold": threshold,
            })

    prompt = (
        "Summarize these weather alerts in two concise sentences. "
        f"Alerts: {alerts}. "
        "Do not invent alerts or measurements."
    )
    llm = generate_text(prompt, "You are a weather operations assistant.")
    call_id = str(uuid.uuid4())
    latency_ms = int((time.monotonic() - started) * 1000)
    log_row = {
        "call_id": call_id,
        "timestamp": datetime.now(timezone.utc),
        "agent": "alert_agent",
        "status": llm["status"],
        "latency_ms": latency_ms,
        "prompt_hash": llm["prompt_hash"],
        "response_preview": llm["text"][:500],
        "error": llm["error"],
    }
    state["alerts"] = alerts
    state["alert_summary"] = llm["text"]
    state["agent_call_log"] = [log_row]
    state["agent_call_log_storage"] = save_agent_call_log(
        __import__("pandas").DataFrame([log_row])
    )
    return state
