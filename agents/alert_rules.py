"""Deterministic alert rules for 24-hour forecast values."""

AQI_LEVELS = [
    (50, "good", "All groups"),
    (100, "moderate", "Sensitive groups"),
    (150, "unhealthy_sensitive", "Sensitive groups"),
    (200, "unhealthy", "General public"),
    (300, "very_unhealthy", "All groups"),
    (float("inf"), "hazardous", "All groups"),
]

AUDIENCE_MESSAGES = {
    "good": "Air quality is good for {audience}. No action needed.",
    "moderate": "Air quality is moderate. {audience} should be aware that {metric} is elevated.",
    "unhealthy_sensitive": "{audience}: {metric} is unhealthy. Reduce time outdoors.",
    "unhealthy": "{audience}: {metric} is unhealthy. Limit outdoor exertion.",
    "very_unhealthy": "{audience}: {metric} is very unhealthy. Avoid outdoor activity.",
    "hazardous": "{audience}: {metric} is hazardous. Stay indoors.",
}


def evaluate_metric(metric, value):
    if metric == "aqi_24h_ahead":
        for threshold, level, audience in AQI_LEVELS:
            if value <= threshold:
                return {
                    "level": level,
                    "threshold": threshold,
                    "affected_audiences": [audience],
                }
    if metric == "pm2_5_24h_ahead":
        if value >= 55:
            return {
                "level": "unhealthy",
                "threshold": 55,
                "affected_audiences": [
                    "Sensitive groups",
                    "Outdoor workers",
                ],
            }
        if value >= 35:
            return {
                "level": "unhealthy_sensitive",
                "threshold": 35,
                "affected_audiences": [
                    "Sensitive groups",
                    "Outdoor workers",
                ],
            }
    return {
        "level": "none",
        "threshold": None,
        "affected_audiences": [],
    }
