"""Weather Report Agent with LLM and deterministic fallback."""
from agents.llm_client import generate_text
from storage import log_agent_call


SYSTEM_PROMPT = (
    "Write exactly three paragraphs for a Lahore weather news report. "
    "Paragraph 1 covers temperature and humidity. Paragraph 2 covers AQI "
    "and health alerts. Paragraph 3 covers wind, precipitation, and UV."
)


def _build_prompt(forecast, alerts):
    return "\n".join([
        f"Temperature: {forecast.get('temperature_24h_ahead')} C",
        f"Humidity: {forecast.get('humidity_24h_ahead')} %",
        f"Wind speed: {forecast.get('wind_speed_24h_ahead')} m/s",
        f"Precipitation: {forecast.get('precipitation_amount_24h_ahead')} mm",
        f"UV: {forecast.get('uv_index_24h_ahead')}",
        f"AQI: {forecast.get('aqi_24h_ahead')}",
        f"PM2.5: {forecast.get('pm2_5_24h_ahead')} ug/m3",
        f"PM10: {forecast.get('pm10_24h_ahead')} ug/m3",
        f"Alerts: {alerts}",
    ])


def _fallback_report(forecast, alerts):
    p1 = (
        f"Lahore is expected to see temperatures around "
        f"{forecast['temperature_24h_ahead']:.1f} C over the next 24 hours, "
        f"with humidity near {forecast['humidity_24h_ahead']:.0f}%."
    )
    p2 = (
        f"Air quality is forecast at AQI {forecast['aqi_24h_ahead']:.0f}, "
        f"with PM2.5 at {forecast['pm2_5_24h_ahead']:.1f} ug/m3. "
        f"{len(alerts)} advisory alert(s) are active."
    )
    p3 = (
        f"Winds will be around {forecast['wind_speed_24h_ahead']:.1f} m/s, "
        f"precipitation near {forecast['precipitation_amount_24h_ahead']:.2f} mm, "
        f"and the UV index at {forecast['uv_index_24h_ahead']:.1f}."
    )
    return "\n\n".join([p1, p2, p3])


def report_agent(state):
    forecast = state.get("forecasts", state.get("forecast", {}))
    alerts = state.get("alerts", [])
    llm = generate_text(_build_prompt(forecast, alerts), SYSTEM_PROMPT)
    report = (
        llm["text"].strip()
        if llm["status"] == "ok"
        else _fallback_report(forecast, alerts)
    )
    state["weather_report"] = report
    state["report_llm_status"] = llm["status"]
    log_agent_call("report_agent", llm)
    return state
