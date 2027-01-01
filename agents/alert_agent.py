"""Rule-based alert evaluation with optional LLM prose."""
import time

from agents.alert_rules import AUDIENCE_MESSAGES, evaluate_metric
from agents.llm_client import generate_text
from storage import log_agent_call, save_alerts


def alert_agent(state):
    started = time.monotonic()
    alerts = []
    for metric, value in state.get("forecasts", {}).items():
        if value is None:
            continue
        result = evaluate_metric(metric, value)
        if result["level"] == "none":
            continue
        for audience in result["affected_audiences"]:
            alerts.append({
                "metric": metric,
                "value": value,
                "level": result["level"],
                "audience": audience,
                "threshold": result["threshold"],
            })

    llm_status = "skipped"
    for alert in alerts:
        prompt = (
            f"Write one short advisory for {alert['audience']} in Lahore. "
            f"{alert['metric']}={alert['value']:.1f}; severity={alert['level']}."
        )
        llm = generate_text(prompt, "You are a public health advisories writer.")
        llm_status = llm["status"]
        alert["message"] = (
            llm["text"].strip()
            if llm["status"] == "ok"
            else AUDIENCE_MESSAGES[alert["level"]].format(
                audience=alert["audience"],
                metric=alert["metric"],
            )
        )
        log_agent_call(
            "alert_agent",
            llm,
            latency_ms=int((time.monotonic() - started) * 1000),
            alert_metric=alert["metric"],
        )

    state["alerts"] = alerts
    state["alert_llm_status"] = llm_status
    state["alert_storage"] = save_alerts(alerts)
    return state
