"""
Real climate data via Open-Meteo's free historical-weather API (no key
needed). Given a destination's coordinates and a month, this pulls actual
past daily temperatures/precipitation for that month across the last few
years and averages them into a short climate summary.

This replaces relying on hand-written "climate:" tag blurbs (which only
existed for the 8 seed destinations and were sometimes just wrong/outdated)
or the LLM's own guess at a place's weather (which turned out to default to
stereotypes -- see destination_matcher.py history). Any destination with
coordinates, seeded or live-fetched, can now get a real climate summary.
"""
from __future__ import annotations

import calendar
import datetime
from statistics import mean

import requests

ARCHIVE_API_URL = "https://archive-api.open-meteo.com/v1/archive"

MONTH_NAMES = {name.lower(): i for i, name in enumerate(calendar.month_name) if name}
MONTH_ABBR = {name.lower(): i for i, name in enumerate(calendar.month_abbr) if name}

YEARS_OF_HISTORY = 3


class WeatherLookupError(Exception):
    pass


def parse_month(month_text: str) -> int | None:
    """
    Parse a month out of free text ("March", "mar", "2027-03", "in december")
    into a 1-12 int. Returns None if nothing recognizable is found.
    """
    if not month_text:
        return None
    text = month_text.strip().lower()

    # "2027-03" / "2027/03" style.
    for sep in ("-", "/"):
        if sep in text:
            parts = text.split(sep)
            for p in parts:
                if p.isdigit() and 1 <= int(p) <= 12 and len(p) <= 2:
                    return int(p)

    for name, num in {**MONTH_NAMES, **MONTH_ABBR}.items():
        if name and name in text:
            return num

    return None


def _past_date_range(month: int, year: int) -> tuple[str, str]:
    last_day = calendar.monthrange(year, month)[1]
    start = f"{year:04d}-{month:02d}-01"
    end = f"{year:04d}-{month:02d}-{last_day:02d}"
    return start, end


def get_climate_summary(lat: float, lon: float, month: int, timeout: int = 15) -> dict:
    """
    Returns a dict:
      {"avg_high_c": float, "avg_low_c": float, "rainy_day_fraction": float,
       "summary": "<one-line human description>"}
    Averaged over the same calendar month across the last few years.
    Raises WeatherLookupError if the API can't be reached or returns nothing.
    """
    current_year = datetime.date.today().year
    # Use the last YEARS_OF_HISTORY *complete* years so we don't ask for a
    # partial/future month in the current year.
    years = list(range(current_year - YEARS_OF_HISTORY, current_year))

    all_highs: list[float] = []
    all_lows: list[float] = []
    all_precip: list[float] = []

    for year in years:
        start, end = _past_date_range(month, year)
        try:
            resp = requests.get(
                ARCHIVE_API_URL,
                params={
                    "latitude": lat,
                    "longitude": lon,
                    "start_date": start,
                    "end_date": end,
                    "daily": "temperature_2m_max,temperature_2m_min,precipitation_sum",
                    "timezone": "auto",
                },
                timeout=timeout,
            )
            resp.raise_for_status()
            data = resp.json()
        except requests.RequestException as e:
            raise WeatherLookupError(f"Open-Meteo request failed: {e}") from e

        daily = data.get("daily", {})
        highs = [v for v in daily.get("temperature_2m_max", []) if v is not None]
        lows = [v for v in daily.get("temperature_2m_min", []) if v is not None]
        precip = [v for v in daily.get("precipitation_sum", []) if v is not None]
        all_highs.extend(highs)
        all_lows.extend(lows)
        all_precip.extend(precip)

    if not all_highs or not all_lows:
        raise WeatherLookupError("Open-Meteo returned no usable data for this location/month.")

    avg_high = round(mean(all_highs), 1)
    avg_low = round(mean(all_lows), 1)
    rainy_fraction = (
        round(sum(1 for p in all_precip if p >= 1.0) / len(all_precip), 2)
        if all_precip
        else 0.0
    )

    month_name = calendar.month_name[month]
    rain_desc = (
        "frequent rain"
        if rainy_fraction >= 0.5
        else "occasional rain"
        if rainy_fraction >= 0.2
        else "mostly dry"
    )
    summary = (
        f"Typically {avg_low}-{avg_high}°C in {month_name} (based on the last "
        f"{YEARS_OF_HISTORY} years), {rain_desc}."
    )

    return {
        "avg_high_c": avg_high,
        "avg_low_c": avg_low,
        "rainy_day_fraction": rainy_fraction,
        "summary": summary,
    }


# Simple in-process cache so a vague query checking every known destination's
# climate for the same month doesn't re-fetch per request within one process
# lifetime. Not persisted to disk -- fine for a demo; a real deployment would
# want this cached properly (see README "where to take this next").
_cache: dict[tuple[float, float, int], dict] = {}


def get_climate_summary_cached(lat: float, lon: float, month: int) -> dict | None:
    key = (round(lat, 2), round(lon, 2), month)
    if key in _cache:
        return _cache[key]
    try:
        result = get_climate_summary(lat, lon, month)
    except WeatherLookupError:
        return None
    _cache[key] = result
    return result
