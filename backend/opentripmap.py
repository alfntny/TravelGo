"""
OpenTripMap integration: the "fan favourite / popular spots" signal.

OpenTripMap scores points of interest with a `rate` field (roughly: how
notable/important the place is, derived from Wikipedia data quality and
presence) -- this is our external popularity signal, independent of
whatever the Wikivoyage prose happens to emphasize. Free API key, no
billing account required: https://opentripmap.io/product

Like wikivoyage_api.py, this makes a real outbound HTTPS call and will be
blocked by a sandboxed egress proxy that only allowlists package
registries -- that's an environment restriction, not a code issue.
"""
from __future__ import annotations

import os

import requests

BASE_URL = "https://api.opentripmap.com/0.1/en/places"

# OpenTripMap's `rate` field uses these string buckets, roughly ascending
# in notability. We treat anything 2 and above as "worth surfacing".
RATE_ORDER = {"0": 0, "1": 1, "2": 2, "3": 3, "1h": 4, "2h": 5, "3h": 6, "7": 7}


class OpenTripMapError(Exception):
    pass


def _get_api_key() -> str:
    key = os.environ.get("OPENTRIPMAP_API_KEY")
    if not key:
        raise OpenTripMapError(
            "No OPENTRIPMAP_API_KEY set. Get a free key at https://opentripmap.io/product "
            "(no billing/card required) and set it as an env var."
        )
    return key


def geocode(city_name: str, timeout: int = 15) -> tuple[float, float] | None:
    """Look up a city's coordinates by name, for destinations with no
    coordinates from Wikivoyage."""
    api_key = _get_api_key()
    try:
        resp = requests.get(
            f"{BASE_URL}/geoname",
            params={"name": city_name, "apikey": api_key},
            timeout=timeout,
        )
        resp.raise_for_status()
        data = resp.json()
        if "lat" in data and "lon" in data:
            return (data["lat"], data["lon"])
    except requests.RequestException as e:
        raise OpenTripMapError(f"Geocoding request failed: {e}") from e
    return None


def get_popular_spots(
    lat: float, lon: float, radius_m: int = 8000, limit: int = 10, timeout: int = 15
) -> list[dict]:
    """
    Fetch tourist POIs near (lat, lon), ranked by OpenTripMap's importance
    score, most notable first. Returns a list of {name, rate, kinds, distance_m}.
    """
    api_key = _get_api_key()
    try:
        resp = requests.get(
            f"{BASE_URL}/radius",
            params={
                "radius": radius_m,
                "lon": lon,
                "lat": lat,
                "kinds": "interesting_places,tourist_facilities,cultural,historic,natural",
                "format": "json",
                "limit": limit * 3,  # over-fetch, then sort/trim by rate ourselves
                "apikey": api_key,
            },
            timeout=timeout,
        )
        resp.raise_for_status()
        results = resp.json()
    except requests.RequestException as e:
        raise OpenTripMapError(f"Popular-spots request failed: {e}") from e

    spots = []
    for r in results:
        name = r.get("name")
        if not name:
            continue  # unnamed points aren't useful as "spots to visit"
        spots.append(
            {
                "name": name,
                "rate": r.get("rate"),
                "kinds": r.get("kinds", ""),
                "distance_m": round(r.get("dist", 0)),
            }
        )

    spots.sort(key=lambda s: RATE_ORDER.get(str(s["rate"]), 0), reverse=True)
    return spots[:limit]
