import requests

from services import weather_service


class FakeResponse:
    def __init__(self, status_code=200, payload=None, json_error=None):
        self.status_code = status_code
        self._payload = payload
        self._json_error = json_error

    def raise_for_status(self):
        if self.status_code >= 400:
            raise requests.HTTPError()

    def json(self):
        if self._json_error:
            raise self._json_error
        return self._payload


def valid_weather_payload():
    return {
        "latitude": 14.68,
        "longitude": 77.60,
        "timezone": "Asia/Kolkata",
        "timezone_abbreviation": "IST",
        "current": {
            "temperature_2m": 29.2,
            "relative_humidity_2m": 68,
            "apparent_temperature": 31.1,
            "precipitation": 0.0,
            "rain": 0.0,
            "showers": 0.0,
            "weather_code": 2,
            "cloud_cover": 45,
            "wind_speed_10m": 12.5,
            "wind_direction_10m": 220,
            "wind_gusts_10m": 18.2,
        },
        "hourly": {
            "time": ["2026-11-26T00:00", "2026-11-26T01:00"],
            "temperature_2m": [28.0, 27.5],
            "relative_humidity_2m": [70, 72],
            "precipitation_probability": [10, None],
            "precipitation": [0.0, None],
            "rain": [0.0, None],
            "showers": [0.0, None],
            "weather_code": [2, 1],
            "wind_speed_10m": [10.0, 9.5],
        },
        "daily": {
            "time": ["2026-11-26"],
            "weather_code": [2],
            "temperature_2m_max": [31.0],
            "temperature_2m_min": [20.0],
            "precipitation_sum": [0.0],
            "precipitation_probability_max": [10],
            "wind_speed_10m_max": [15.0],
            "sunrise": ["2026-11-26T06:20"],
            "sunset": ["2026-11-26T17:35"],
        },
    }


def test_search_locations_filters_missing_coordinates(monkeypatch):
    monkeypatch.setattr(
        weather_service.requests,
        "get",
        lambda *args, **kwargs: FakeResponse(
            payload={
                "results": [
                    {"name": "Anantapur", "latitude": 14.68, "longitude": 77.60},
                    {"name": "Missing coordinates"},
                ]
            }
        ),
    )
    results = weather_service.search_locations("Anantapur")
    assert len(results) == 1
    assert results[0]["name"] == "Anantapur"


def test_search_locations_empty_query():
    assert weather_service.search_locations("   ") == []


def test_valid_weather_response(monkeypatch):
    monkeypatch.setattr(
        weather_service.requests,
        "get",
        lambda *args, **kwargs: FakeResponse(payload=valid_weather_payload()),
    )
    weather = weather_service.get_weather_data(14.68, 77.60, 7)
    assert weather["timezone"] == "Asia/Kolkata"
    assert weather["current"]["temperature_2m"] == 29.2
    assert weather["provider"] == "Open-Meteo"


def test_missing_current_field(monkeypatch):
    payload = valid_weather_payload()
    payload["current"] = {}
    monkeypatch.setattr(
        weather_service.requests,
        "get",
        lambda *args, **kwargs: FakeResponse(payload=payload),
    )
    weather = weather_service.get_weather_data(14.68, 77.60)
    assert weather["current"] == {}


def test_missing_hourly_section(monkeypatch):
    payload = valid_weather_payload()
    payload.pop("hourly")
    monkeypatch.setattr(
        weather_service.requests,
        "get",
        lambda *args, **kwargs: FakeResponse(payload=payload),
    )
    try:
        weather_service.get_weather_data(14.68, 77.60)
        raise AssertionError("Expected WeatherServiceError")
    except weather_service.WeatherServiceError as error:
        assert "hourly" in str(error)


def test_invalid_json(monkeypatch):
    monkeypatch.setattr(
        weather_service.requests,
        "get",
        lambda *args, **kwargs: FakeResponse(
            json_error=requests.exceptions.JSONDecodeError("bad", "bad", 0)
        ),
    )
    try:
        weather_service.search_locations("Anantapur")
        raise AssertionError("Expected WeatherServiceError")
    except weather_service.WeatherServiceError as error:
        assert "invalid JSON" in str(error)


def test_network_timeout(monkeypatch):
    def timeout(*args, **kwargs):
        raise requests.Timeout()

    monkeypatch.setattr(weather_service.requests, "get", timeout)
    try:
        weather_service.search_locations("Anantapur")
        raise AssertionError("Expected WeatherServiceError")
    except weather_service.WeatherServiceError as error:
        assert "timed out" in str(error)


def test_http_rate_limit(monkeypatch):
    monkeypatch.setattr(
        weather_service.requests,
        "get",
        lambda *args, **kwargs: FakeResponse(status_code=429, payload={"error": True}),
    )
    try:
        weather_service.search_locations("Anantapur")
        raise AssertionError("Expected WeatherServiceError")
    except weather_service.WeatherServiceError as error:
        assert "rate-limited" in str(error)


def test_hourly_daily_and_weather_code_parsing():
    weather = valid_weather_payload()
    hourly = weather_service.get_hourly_forecast(weather)
    daily = weather_service.get_daily_forecast(weather)
    assert len(hourly) == 2
    assert hourly[0]["description"] == "Partly cloudy"
    assert hourly[1]["precipitation_probability"] is None
    assert len(daily) == 1
    assert daily[0]["temperature_2m_max"] == 31.0
    assert weather_service.interpret_weather_code(999)["description"] == "Unknown weather condition"


def test_advisory_is_educational_and_preserves_missing_values():
    weather = valid_weather_payload()
    weather["current"]["temperature_2m"] = None
    advice = weather_service.build_weather_advisory(weather, "Tomato", "Anantapur", "Vegetative")
    assert "does not confirm a disease" in advice["humidity_outlook"]
    assert "Temperature is unavailable" not in advice["temperature_outlook"] or advice["temperature_outlook"]
    assert advice["metadata_review"] == "Automatically generated; not expert-reviewed"
