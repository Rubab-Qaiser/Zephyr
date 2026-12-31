# Zephyr

## Ingesting weather and air-quality data

Install the dependencies with `pip install -r requirements.txt`. The ingestion script reads the OpenWeather API key from a `.env` file in the
project root. Create one with the following entry, replacing the placeholder
with your own API key:

```text
OPENWEATHER_API_KEY=your_openweathermap_key
```

The `.env` file is ignored by Git. Obtain the OpenWeather key from OpenWeather.

Call the ingestion function from the project root to fetch the readings:

```python
from scripts.ingest import ingest

features = ingest()
```

It saves and returns a single-row pandas DataFrame. Its `timestamp` is the
ingestion time rounded down to the current UTC hour. Primary AQI, PM2.5, PM10,
and `aqi_observed_at` come from Open-Meteo's hourly Air Quality API; AQICN is
retained only as an optional fetcher and is not called during ingestion.
Temperature, humidity, wind speed/direction, and one-hour precipitation amount
come from OpenWeather 2.5; its Air Pollution AQI is retained separately in the
auxiliary `aqi_ow` column. UV index and precipitation probability come from
Open-Meteo, which does not require a key. Missing OpenWeather rain data is
treated as zero precipitation. The `data_origin` column distinguishes
`live_openmeteo` rows from `backfill_openmeteo_archive` historical rows.
Feature group version 3 includes this provenance column.
The historical backfill gets AQI, particulate matter, and UV from Open-Meteo's
CAMS Global air-quality archive. Historical precipitation probability is not
available and remains null.
