"""Open-Meteo weather API integration with no fabricated weather values."""

from datetime import datetime
from typing import Any, Dict, Iterable, List, Optional

import requests


FORECAST_URL = "https://api.open-meteo.com/v1/forecast"
GEOCODING_URL = "https://geocoding-api.open-meteo.com/v1/search"
SOURCE_URL = "https://open-meteo.com/"


class WeatherServiceError(Exception):
    """A safe, user-readable weather service failure."""


WMO_CODES = {
    0: ("Clear sky", "☀️"),
    1: ("Mainly clear", "🌤️"),
    2: ("Partly cloudy", "⛅"),
    3: ("Overcast", "☁️"),
    45: ("Fog", "🌫️"),
    48: ("Depositing rime fog", "🌫️"),
    51: ("Light drizzle", "🌦️"),
    53: ("Moderate drizzle", "🌦️"),
    55: ("Dense drizzle", "🌧️"),
    56: ("Light freezing drizzle", "🌧️"),
    57: ("Dense freezing drizzle", "🌧️"),
    61: ("Slight rain", "🌦️"),
    63: ("Moderate rain", "🌧️"),
    65: ("Heavy rain", "🌧️"),
    66: ("Light freezing rain", "🌧️"),
    67: ("Heavy freezing rain", "🌧️"),
    71: ("Slight snowfall", "🌨️"),
    73: ("Moderate snowfall", "🌨️"),
    75: ("Heavy snowfall", "❄️"),
    77: ("Snow grains", "🌨️"),
    80: ("Slight rain showers", "🌦️"),
    81: ("Moderate rain showers", "🌧️"),
    82: ("Violent rain showers", "⛈️"),
    85: ("Slight snow showers", "🌨️"),
    86: ("Heavy snow showers", "❄️"),
    95: ("Thunderstorm", "⛈️"),
    96: ("Thunderstorm with slight hail", "⛈️"),
    99: ("Thunderstorm with heavy hail", "⛈️"),
}


def interpret_weather_code(code: Optional[int]) -> Dict[str, str]:
    if code is None:
        return {"description": "Unavailable", "icon": "—"}
    description, icon = WMO_CODES.get(code, ("Unknown weather condition", "❓"))
    return {"description": description, "icon": icon}


def _request_json(url: str, params: Dict[str, Any]) -> Dict[str, Any]:
    try:
        response = requests.get(url, params=params, timeout=12)
    except requests.Timeout as error:
        raise WeatherServiceError("The weather service timed out. Please try again.") from error
    except requests.ConnectionError as error:
        raise WeatherServiceError("No internet connection or the weather service is unreachable.") from error
    except requests.RequestException as error:
        raise WeatherServiceError("The weather request could not be completed.") from error

    if response.status_code == 429:
        raise WeatherServiceError("The weather service is rate-limited. Please wait and try again.")
    if response.status_code == 400:
        raise WeatherServiceError("The weather request was invalid.")
    if response.status_code >= 500:
        raise WeatherServiceError("The weather service is temporarily unavailable.")
    try:
        response.raise_for_status()
    except requests.HTTPError as error:
        raise WeatherServiceError(
            f"The weather service returned HTTP status {response.status_code}."
        ) from error

    try:
        payload = response.json()
    except requests.exceptions.JSONDecodeError as error:
        raise WeatherServiceError("The weather service returned invalid JSON.") from error
    if not isinstance(payload, dict):
        raise WeatherServiceError("The weather service returned an invalid response.")
    if payload.get("error"):
        reason = payload.get("reason") or "The weather provider rejected the request."
        raise WeatherServiceError(str(reason))
    return payload


def search_locations(query: str, count: int = 5) -> List[Dict[str, Any]]:
    query = query.strip()
    if not query:
        return []
    payload = _request_json(
        GEOCODING_URL,
        {"name": query, "count": count, "language": "en", "format": "json"},
    )
    results = payload.get("results")
    if results is None:
        return []
    if not isinstance(results, list):
        raise WeatherServiceError("The location search returned invalid results.")

    valid = []
    for item in results:
        if not isinstance(item, dict):
            continue
        if item.get("latitude") is None or item.get("longitude") is None:
            continue
        valid.append(item)
    return valid


def geocode_city(city: str) -> List[Dict[str, Any]]:
    """Backward-compatible alias for existing callers."""
    return search_locations(city)


def get_weather_data(
    latitude: float,
    longitude: float,
    forecast_days: int = 7,
) -> Dict[str, Any]:
    if not -90 <= latitude <= 90 or not -180 <= longitude <= 180:
        raise WeatherServiceError("The selected location coordinates are invalid.")
    forecast_days = max(1, min(16, int(forecast_days)))
    payload = _request_json(
        FORECAST_URL,
        {
            "latitude": latitude,
            "longitude": longitude,
            "current": (
                "temperature_2m,relative_humidity_2m,apparent_temperature,"
                "is_day,precipitation,rain,showers,weather_code,cloud_cover,"
                "wind_speed_10m,wind_direction_10m,wind_gusts_10m"
            ),
            "hourly": (
                "temperature_2m,relative_humidity_2m,"
                "precipitation_probability,precipitation,rain,showers,"
                "weather_code,wind_speed_10m"
            ),
            "daily": (
                "weather_code,temperature_2m_max,temperature_2m_min,"
                "precipitation_sum,precipitation_probability_max,"
                "wind_speed_10m_max,sunrise,sunset"
            ),
            "timezone": "auto",
            "forecast_days": forecast_days,
        },
    )
    if not isinstance(payload.get("current"), dict):
        raise WeatherServiceError("The weather response did not include valid current conditions.")
    if not isinstance(payload.get("hourly"), dict):
        raise WeatherServiceError("The weather response did not include hourly forecast data.")
    if not isinstance(payload.get("daily"), dict):
        raise WeatherServiceError("The weather response did not include daily forecast data.")
    if payload.get("timezone") is None:
        raise WeatherServiceError("The weather response did not include a timezone.")
    if payload.get("latitude") is None or payload.get("longitude") is None:
        raise WeatherServiceError("The weather response did not include forecast-grid coordinates.")

    retrieved_at = datetime.now().astimezone().isoformat(timespec="seconds")
    return {
        **payload,
        "retrieved_at": retrieved_at,
        "provider": "Open-Meteo",
        "source_url": SOURCE_URL,
        "forecast_days": forecast_days,
    }


def get_current_weather(weather: Dict[str, Any]) -> Dict[str, Any]:
    return weather.get("current", {})


def get_hourly_forecast(weather: Dict[str, Any]) -> List[Dict[str, Any]]:
    hourly = weather.get("hourly", {})
    times = hourly.get("time")
    if not isinstance(times, list):
        return []
    keys = (
        "temperature_2m",
        "relative_humidity_2m",
        "precipitation_probability",
        "precipitation",
        "rain",
        "showers",
        "weather_code",
        "wind_speed_10m",
    )
    rows = []
    for index, time in enumerate(times):
        row = {"time": time}
        for key in keys:
            values = hourly.get(key)
            row[key] = values[index] if isinstance(values, list) and index < len(values) else None
        row.update(interpret_weather_code(row["weather_code"]))
        rows.append(row)
    return rows


def get_daily_forecast(weather: Dict[str, Any]) -> List[Dict[str, Any]]:
    daily = weather.get("daily", {})
    dates = daily.get("time")
    if not isinstance(dates, list):
        return []
    keys = (
        "weather_code",
        "temperature_2m_max",
        "temperature_2m_min",
        "precipitation_sum",
        "precipitation_probability_max",
        "wind_speed_10m_max",
        "sunrise",
        "sunset",
    )
    rows = []
    for index, date in enumerate(dates):
        row = {"date": date}
        for key in keys:
            values = daily.get(key)
            row[key] = values[index] if isinstance(values, list) and index < len(values) else None
        row.update(interpret_weather_code(row["weather_code"]))
        rows.append(row)
    return rows


def format_local_time(value: Optional[str]) -> str:
    if value is None:
        return "Unavailable"
    try:
        parsed = datetime.fromisoformat(str(value))
        return parsed.strftime("%d %b %Y, %H:%M")
    except ValueError:
        return str(value)


def build_weather_advisory(
    weather: Dict[str, Any],
    crop: str,
    region: str,
    growth_stage: str,
) -> Dict[str, str]:
    """Build clearly limited educational observations, never disease prescriptions."""
    current = weather.get("current", {})
    hourly = get_hourly_forecast(weather)
    rain_probs = [
        row["precipitation_probability"]
        for row in hourly[:24]
        if row["precipitation_probability"] is not None
    ]
    rain_amounts = [
        row["precipitation"]
        for row in hourly[:24]
        if row["precipitation"] is not None
    ]
    max_probability = max(rain_probs) if rain_probs else None
    total_rain = sum(rain_amounts) if rain_amounts else None
    temperature = current.get("temperature_2m")
    humidity = current.get("relative_humidity_2m")
    wind = current.get("wind_speed_10m")

    rain_text = "Rain probability and expected amount are unavailable."
    if max_probability is not None:
        amount_text = f"Forecast precipitation sum: {total_rain:.1f} mm." if total_rain is not None else ""
        rain_text = f"Highest rain probability in the next 24 hours: {max_probability:.0f}%. {amount_text}".strip()

    irrigation_text = "Use rainfall and soil conditions together; this advisory does not calculate irrigation needs."
    if total_rain is not None:
        if total_rain >= 10:
            irrigation_text = "Substantial rain is forecast. Review whether planned irrigation is necessary and account for soil drainage."
        elif total_rain > 0:
            irrigation_text = "Some rain is forecast. Compare it with soil moisture and crop field conditions before irrigation decisions."
        else:
            irrigation_text = "No measurable rain is shown in the available hourly forecast. Check soil moisture and local guidance."

    return {
        "rain_outlook": rain_text,
        "irrigation_context": irrigation_text,
        "temperature_outlook": (
            f"Current model temperature is {temperature:.1f} °C." if temperature is not None
            else "Current temperature is unavailable."
        ),
        "humidity_outlook": (
            f"Current relative humidity is {humidity:.0f}%; humidity alone does not confirm a disease."
            if humidity is not None else "Relative humidity is unavailable."
        ),
        "wind_outlook": (
            f"Current model wind speed is {wind:.1f} km/h."
            if wind is not None else "Wind speed is unavailable."
        ),
        "scope": (
            f"Educational context for {crop or 'the selected crop'} in {region or 'the selected region'}, "
            f"{growth_stage or 'selected growth stage'}."
        ),
        "metadata_source": "Open-Meteo forecast data + general educational guidance",
        "metadata_review": "Automatically generated; not expert-reviewed",
        "metadata_language": "English",
    }


def fetch_weather(latitude: float, longitude: float) -> Dict[str, Any]:
    """Backward-compatible alias returning the full weather response."""
    return get_weather_data(latitude, longitude)
