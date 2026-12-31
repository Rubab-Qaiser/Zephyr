"""Data ingestion entry point for Lahore."""
import logging
import os
import sys
from pathlib import Path

import pandas as pd
import requests
from dotenv import load_dotenv

if __package__:
    from .feature_schema import FEATURE_COLUMNS
else:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from feature_schema import FEATURE_COLUMNS

from storage import save_features

load_dotenv()

CITY = "Lahore"
LAT = 31.5497
LON = 74.3436


def _get_json(service: str, url: str, params: dict) -> dict:
    try:
        response = requests.get(url, params=params, timeout=15)
    except requests.RequestException:
        raise RuntimeError(f"{service} request failed") from None

    try:
        response.raise_for_status()
    except requests.RequestException:
        raise RuntimeError(
            f"{service} request failed with HTTP {response.status_code}"
        ) from None

    try:
        return response.json()
    except ValueError:
        raise RuntimeError(f"{service} returned invalid JSON") from None


# ---------- OpenWeather (free tier only) ----------
def fetch_weather(city: str = CITY):
    key = os.getenv("OPENWEATHER_API_KEY")
    if not key:
        raise RuntimeError("OPENWEATHER_API_KEY is not set")
    return _get_json(
        "OpenWeather",
        "https://api.openweathermap.org/data/2.5/weather",
        {"q": city, "appid": key, "units": "metric"},
    )


def fetch_openweather_aqi(lat: float = LAT, lon: float = LON):
    """Fetch the auxiliary OpenWeather AQI; Open-Meteo remains the primary AQI."""
    key = os.getenv("OPENWEATHER_API_KEY")
    if not key:
        raise RuntimeError("OPENWEATHER_API_KEY is not set")
    return _get_json(
        "OpenWeather Air Pollution",
        "https://api.openweathermap.org/data/2.5/air_pollution",
        {"lat": lat, "lon": lon, "appid": key},
    )


# ---------- Optional legacy AQICN fetcher ----------
def fetch_aqi(city: str = CITY):
    """Optional legacy AQICN fetcher; the ingestion flow does not call it."""
    key = os.getenv("AQICN_API_KEY")
    if not key:
        raise RuntimeError("AQICN_API_KEY is not set")
    return _get_json(
        "AQICN",
        f"https://api.waqi.info/feed/{city}/",
        {"token": key},
    )


# ---------- Open-Meteo (free, no key) ----------
def fetch_openmeteo(lat: float = LAT, lon: float = LON):
    """Fetch UV index and precipitation probability without an API key."""
    return _get_json(
        "Open-Meteo",
        "https://api.open-meteo.com/v1/forecast",
        {
            "latitude": lat,
            "longitude": lon,
            "current": "uv_index,precipitation_probability",
            "timezone": "Asia/Karachi",
        },
    )

def fetch_openmeteo_air_quality(lat: float = LAT, lon: float = LON):
    """Fetch hourly US AQI and particulate matter for Lahore."""
    return _get_json(
        "Open-Meteo Air Quality",
        "https://air-quality-api.open-meteo.com/v1/air-quality",
        {
            "latitude": lat,
            "longitude": lon,
            "hourly": "us_aqi,pm2_5,pm10",
            "timezone": "UTC",
            "forecast_days": 1,
        },
    )


def _select_current_hour_air_quality(
    response: dict, current_hour: pd.Timestamp
) -> dict:
    hourly = response.get("hourly")
    if not isinstance(hourly, dict):
        raise RuntimeError("Open-Meteo Air Quality response is missing hourly data")

    raw_times = hourly.get("time")
    if not isinstance(raw_times, list):
        raise RuntimeError("Open-Meteo Air Quality response is missing hourly times")

    hourly_times = pd.to_datetime(raw_times, utc=True, errors="coerce")
    index = next(
        (
            i
            for i, time in enumerate(hourly_times)
            if not pd.isna(time) and time == current_hour
        ),
        None,
    )
    if index is None:
        raise RuntimeError(
            "Open-Meteo Air Quality response has no value for the current UTC hour"
        )

    selected = {"aqi_observed_at": hourly_times[index]}
    for name, response_name in (
        ("aqi", "us_aqi"),
        ("pm2_5", "pm2_5"),
        ("pm10", "pm10"),
    ):
        values = hourly.get(response_name)
        if not isinstance(values, list) or len(values) != len(raw_times):
            raise RuntimeError(
                f"Open-Meteo Air Quality response has invalid {response_name} data"
            )
        selected[name] = values[index]
    return selected


def ingest() -> pd.DataFrame:
    """Fetch current conditions, persist one feature row, and return it."""
    ingestion_hour = pd.Timestamp.now(tz="UTC").floor("h")
    weather = fetch_weather()
    om = fetch_openmeteo()
    air_quality = fetch_openmeteo_air_quality()

    weather_main = weather.get("main") or {}
    wind = weather.get("wind") or {}
    rain = weather.get("rain") or {}
    openmeteo_current = om.get("current") or {}
    air_quality_current = _select_current_hour_air_quality(
        air_quality, ingestion_hour
    )

    try:
        openweather_air_quality = fetch_openweather_aqi()
        openweather_list = openweather_air_quality.get("list")
        if (
            not isinstance(openweather_list, list)
            or not openweather_list
            or not isinstance(openweather_list[0], dict)
        ):
            raise RuntimeError("OpenWeather auxiliary AQI response is incomplete")
        openweather_main = openweather_list[0].get("main")
        if not isinstance(openweather_main, dict) or openweather_main.get("aqi") is None:
            raise RuntimeError("OpenWeather auxiliary AQI response is incomplete")
        aqi_ow = openweather_main["aqi"]
    except RuntimeError as exc:
        logging.warning(
            "OpenWeather auxiliary AQI unavailable (%s)", type(exc).__name__
        )
        aqi_ow = None

    metrics = {
        "temperature": weather_main.get("temp"),
        "humidity": weather_main.get("humidity"),
        "uv_index": openmeteo_current.get("uv_index"),
        "wind_speed": wind.get("speed"),
        "wind_direction": wind.get("deg"),
        "precipitation_amount": rain.get("1h", 0),
        "precipitation_probability": openmeteo_current.get(
            "precipitation_probability"
        ),
        **air_quality_current,
    }
    missing = [name for name, value in metrics.items() if value is None]
    if missing:
        raise RuntimeError(f"Missing required metrics: {', '.join(missing)}")

    row = {
        "timestamp": ingestion_hour,
        "data_origin": "live_openmeteo",
        **metrics,
        "aqi_ow": aqi_ow,
        "source_weather": "openweather",
        "source_aqi": "open-meteo",
        "source_uv": "open-meteo",
    }
    df = pd.DataFrame([row], columns=FEATURE_COLUMNS)
    storage_result = save_features(df)
    print(f"Storage result: {storage_result}")
    return df


if __name__ == "__main__":
    df=ingest()
    print(df.to_string())