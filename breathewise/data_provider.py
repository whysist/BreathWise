"""Open-Meteo geocoding and air-quality access.

All HTTP lives here. Only two fixed HTTPS hosts are ever called, and nothing
user-supplied is used as a URL. Failures raise ``DataUnavailable`` with a
message that is safe to show to the user; nothing is ever invented.
"""
from __future__ import annotations

import json
import math
import re
from datetime import datetime, timedelta, timezone
from http import HTTPStatus
from pathlib import Path
from typing import Any

import requests

from .common import is_number, parse_time

GEOCODING_URL = "https://geocoding-api.open-meteo.com/v1/search"
AIR_QUALITY_URL = "https://air-quality-api.open-meteo.com/v1/air-quality"
PROVIDER = "Open-Meteo Air Quality API (CAMS model data)"
SAMPLE_PATH = Path(__file__).resolve().parent.parent / "sample_data" / "air_quality_sample.json"

POLLUTANTS = {
    "pm2_5": "PM2.5",
    "pm10": "PM10",
    "nitrogen_dioxide": "Nitrogen dioxide (NO₂)",
    "ozone": "Ozone (O₃)",
}
# The provider's own US AQI index (calculated by Open-Meteo from modelled concentrations).
# It is NOT India's National AQI and is never converted to it.
AQI_KEY = "us_aqi"
FIELDS = {AQI_KEY: "US AQI", **POLLUTANTS}  # everything requested from the API
DEFAULT_UNIT = "μg/m³"

REQUEST_TIMEOUT_S = 10
REQUEST_ATTEMPTS = 2  # first try + one retry
MIN_QUERY_LEN = 2
MAX_QUERY_LEN = 100
MAX_LABEL_LEN = 200
MAX_FORECAST_HOURS = 48
MAX_PLAUSIBLE_VALUE = 10000.0  # µg/m³; anything above is treated as malformed
MAX_LATITUDE = 90.0
MAX_LONGITUDE = 180.0
STALE_AFTER = timedelta(hours=6)
_USER_AGENT = "BreatheWise/1.0 (educational clean-air assistant)"
_CONTROL_CHARS = re.compile(r"[\x00-\x1f\x7f]")
# Letters, digits, spaces and common name punctuation. Everything else (Markdown and HTML syntax) is dropped.
# \w also matches "_", which is Markdown emphasis, so it is removed explicitly.
_UNSAFE_LABEL_CHARS = re.compile(r"[^\w\s,.'’()\-]|_")


class DataUnavailable(Exception):
    """The provider could not give usable data. The message is user-safe."""


# --------------------------------------------------------------------------- #
# Validation helpers
# --------------------------------------------------------------------------- #
def _num(value: object) -> float | None:
    """Return a clean non-negative float, or None. Never guesses."""
    if not is_number(value):
        return None
    number = float(value)
    return number if 0 <= number <= MAX_PLAUSIBLE_VALUE else None


def validate_coordinates(latitude: object, longitude: object) -> tuple[float, float]:
    """Return (lat, lon) as floats, or raise ValueError."""
    try:
        if isinstance(latitude, bool) or isinstance(longitude, bool):
            raise TypeError
        lat, lon = float(latitude), float(longitude)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        raise ValueError("Latitude and longitude must be numbers.") from None
    if not (math.isfinite(lat) and math.isfinite(lon)):
        raise ValueError("Latitude and longitude must be finite numbers.")
    if abs(lat) > MAX_LATITUDE:
        raise ValueError(f"Latitude must be between -{MAX_LATITUDE:.0f} and {MAX_LATITUDE:.0f}.")
    if abs(lon) > MAX_LONGITUDE:
        raise ValueError(f"Longitude must be between -{MAX_LONGITUDE:.0f} and {MAX_LONGITUDE:.0f}.")
    return lat, lon


def clean_text(value: object, max_len: int) -> str:
    """Strip control characters, collapse whitespace and cap length."""
    text = _CONTROL_CHARS.sub(" ", str(value))
    return " ".join(text.split())[:max_len]


def safe_place_label(value: object, max_len: int = MAX_LABEL_LEN) -> str:
    """A place label that is safe to show as Markdown or pass to the LLM.

    Used for labels that arrive through the URL, which anyone can craft. Place names only need letters, digits and
    light punctuation, so Markdown/HTML syntax (links, images, tags) is removed rather than escaped.
    """
    return " ".join(_UNSAFE_LABEL_CHARS.sub("", clean_text(value, max_len)).split())


# --------------------------------------------------------------------------- #
# HTTP
# --------------------------------------------------------------------------- #
def _get_json(url: str, params: dict[str, Any]) -> dict[str, Any]:
    """GET with a timeout, a status check and at most one retry."""
    last_problem = "The data service did not respond."
    for _ in range(REQUEST_ATTEMPTS):
        try:
            response = requests.get(
                url, params=params, timeout=REQUEST_TIMEOUT_S,
                headers={"User-Agent": _USER_AGENT},
            )
        except (requests.Timeout, requests.ConnectionError):
            last_problem = "The data service could not be reached."
            continue
        except requests.RequestException:
            raise DataUnavailable("The data request failed.") from None
        status = response.status_code
        if status >= HTTPStatus.INTERNAL_SERVER_ERROR or status == HTTPStatus.TOO_MANY_REQUESTS:
            last_problem = "The data service is busy or temporarily down."
            continue
        if status != HTTPStatus.OK:
            raise DataUnavailable(f"The data service returned an error (HTTP {status}).")
        try:
            payload = response.json()
        except ValueError:
            raise DataUnavailable("The data service returned an unreadable response.") from None
        if not isinstance(payload, dict):
            raise DataUnavailable("The data service returned an unexpected response.")
        return payload
    raise DataUnavailable(last_problem)


# --------------------------------------------------------------------------- #
# Geocoding
# --------------------------------------------------------------------------- #
def _place_from_result(item: object) -> dict[str, Any] | None:
    """One geocoding result as a place dict, or None when it is unusable."""
    if not isinstance(item, dict) or not isinstance(item.get("name"), str):
        return None
    try:
        lat, lon = validate_coordinates(item.get("latitude"), item.get("longitude"))
    except ValueError:
        return None  # unusable coordinates
    name = clean_text(item["name"], 80)
    if not name:
        return None
    region = clean_text(item.get("admin1") or "", 80)
    country = clean_text(item.get("country") or "", 80)
    parts: list[str] = []
    for part in (name, region, country):
        if part and part not in parts:
            parts.append(part)
    return {"name": name, "region": region, "country": country,
            "latitude": lat, "longitude": lon, "label": ", ".join(parts)}


def search_places(query: str, count: int = 6) -> list[dict[str, Any]]:
    """Resolve a place name to candidate places. Raises ValueError on bad input."""
    query = clean_text(query or "", MAX_QUERY_LEN)
    if len(query) < MIN_QUERY_LEN:
        raise ValueError(f"Please enter at least {MIN_QUERY_LEN} characters for the place name.")
    payload = _get_json(GEOCODING_URL, {"name": query, "count": count, "language": "en", "format": "json"})
    places = (_place_from_result(item) for item in payload.get("results") or [])
    return [place for place in places if place]


# --------------------------------------------------------------------------- #
# Air quality
# --------------------------------------------------------------------------- #
def _parse_units(payload: dict[str, Any]) -> dict[str, str]:
    raw = payload.get("hourly_units")
    raw = raw if isinstance(raw, dict) else {}
    return {key: "" if key == AQI_KEY else (raw[key] if isinstance(raw.get(key), str) else DEFAULT_UNIT)
            for key in FIELDS}


def _ensure_fresh(current_time: datetime | None, utc_offset: object, now_utc: datetime) -> None:
    """Raise DataUnavailable when the model's "current" time is more than STALE_AFTER behind local time."""
    if current_time is None or not isinstance(utc_offset, int) or isinstance(utc_offset, bool):
        return
    local_now = now_utc.replace(tzinfo=None) + timedelta(seconds=utc_offset)
    if local_now - current_time > STALE_AFTER:
        raise DataUnavailable("The forecast data looks out of date, so it is not being shown.")


def _parse_rows(hourly_raw: dict[str, Any], anchor: datetime | None) -> list[dict[str, Any]]:
    """Hourly rows from `anchor` onwards (all rows when anchor is None), capped at MAX_FORECAST_HOURS."""
    rows: list[dict[str, Any]] = []
    for i, raw_time in enumerate(hourly_raw["time"]):
        t = parse_time(raw_time)
        if t is None or (anchor is not None and t < anchor):
            continue
        row: dict[str, Any] = {"time": t.strftime("%Y-%m-%dT%H:%M")}
        for key in FIELDS:
            series = hourly_raw.get(key)
            row[key] = _num(series[i]) if isinstance(series, list) and i < len(series) else None
        rows.append(row)
    return rows[:MAX_FORECAST_HOURS]


def parse_air_quality(payload: dict[str, Any], now_utc: datetime | None = None,
                      allow_past: bool = False) -> dict[str, Any]:
    """Validate an Open-Meteo air-quality payload and normalise it.

    Returns {"provider", "timezone", "units", "current": {"time", "values"},
    "hourly": [{"time", <pollutant>: float|None, ...}], "retrieved_at"}.
    ``hourly`` starts at the current hour and holds at most 48 hours.
    Raises DataUnavailable for missing, malformed or stale data.
    """
    if not isinstance(payload, dict):
        raise DataUnavailable("The data service returned an unexpected response.")
    hourly_raw = payload.get("hourly")
    if not isinstance(hourly_raw, dict) or not isinstance(hourly_raw.get("time"), list):
        raise DataUnavailable("The forecast is missing hourly data.")

    # Anchor = the model's "current" hour; the forecast starts from there.
    current_raw = payload.get("current")
    current_raw = current_raw if isinstance(current_raw, dict) else {}
    current_time = parse_time(current_raw.get("time"))
    now_utc = now_utc or datetime.now(timezone.utc)
    if not allow_past:
        _ensure_fresh(current_time, payload.get("utc_offset_seconds"), now_utc)
    anchor = current_time.replace(minute=0, second=0, microsecond=0) if current_time and not allow_past else None

    rows = _parse_rows(hourly_raw, anchor)
    if not rows:
        raise DataUnavailable("The forecast has no usable time points.")
    if not any(row[key] is not None for row in rows for key in FIELDS):
        raise DataUnavailable("The forecast has no usable pollutant values.")

    return {
        "provider": PROVIDER,
        "timezone": clean_text(payload.get("timezone") or "", 60) or "local time",
        "units": _parse_units(payload),
        "current": {
            "time": current_time.strftime("%Y-%m-%dT%H:%M") if current_time else None,
            "values": {key: _num(current_raw.get(key)) for key in FIELDS},
        },
        "hourly": rows,
        "retrieved_at": now_utc.strftime("%Y-%m-%dT%H:%MZ"),
        "is_sample": False,
    }


def fetch_air_quality(latitude: object, longitude: object, now_utc: datetime | None = None) -> dict[str, Any]:
    """Fetch and validate the forecast for a place. Raises ValueError/DataUnavailable.

    ``now_utc`` is the clock used for the freshness check; it defaults to the real time.
    """
    lat, lon = validate_coordinates(latitude, longitude)
    names = ",".join(FIELDS)
    payload = _get_json(AIR_QUALITY_URL, {
        "latitude": round(lat, 4), "longitude": round(lon, 4),
        "current": names, "hourly": names, "timezone": "auto", "forecast_days": 2,
    })
    return parse_air_quality(payload, now_utc=now_utc)


def load_sample() -> dict[str, Any]:
    """Load the bundled demo data. Always labelled as sample, never used silently."""
    try:
        payload = json.loads(SAMPLE_PATH.read_text(encoding="utf-8"))
        data = parse_air_quality(payload, allow_past=True)
    except (OSError, ValueError, DataUnavailable):
        raise DataUnavailable("The bundled sample data could not be loaded.") from None
    data.update(provider="Sample data — not live", retrieved_at=None, is_sample=True)
    return data
