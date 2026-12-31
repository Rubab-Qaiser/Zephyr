"""Unified feature schema for the Lahore weather pipeline."""

FEATURE_COLUMNS = [
    "timestamp",                  # UTC hour, primary key
    "data_origin",                # live or historical data source
    "temperature",                # °C, OpenWeather
    "humidity",                   # %, OpenWeather
    "wind_speed",                 # m/s, OpenWeather
    "wind_direction",             # degrees, OpenWeather
    "precipitation_amount",       # mm, Open-Meteo
    "precipitation_probability",  # 0-100, Open-Meteo
    "uv_index",                   # 0-11+, Open-Meteo
    "aqi",                        # US AQI, Open-Meteo Air Quality
    "pm2_5",                      # ug/m3, Open-Meteo Air Quality
    "pm10",                       # ug/m3, Open-Meteo Air Quality
    "aqi_observed_at",            # Open-Meteo hourly observation time, UTC
    "aqi_ow",                     # 1-5, OpenWeather Air Pollution (auxiliary)
    "source_weather",             # "openweather" | None
    "source_aqi",                 # "open-meteo" | None
    "source_uv",                  # "open-meteo" | None
]

PRIMARY_KEY = ["timestamp"]
EVENT_TIME = "timestamp"