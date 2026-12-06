"""
Registry of destinations known to the system: display name, the slug used
as metadata/filename, and coordinates (needed for OpenTripMap POI lookups).

Seed destinations are pre-ingested at startup from data/raw/*.md. Anything
else gets added here dynamically the first time it's looked up via the
Wikivoyage API + OpenTripMap geocoder (see wikivoyage_api.py), so this
registry grows across a session (and persists to disk so restarts don't
lose it).
"""
from __future__ import annotations

import json
from pathlib import Path

REGISTRY_PATH = Path(__file__).parent.parent / "data" / "destinations_registry.json"

# Seed destinations: display name -> (slug matching data/raw/<slug>.md, lat, lon)
SEED_DESTINATIONS = {
    "Lisbon": ("lisbon", 38.7223, -9.1393),
    "Kyoto": ("kyoto", 35.0116, 135.7681),
    "Reykjavik": ("reykjavik", 64.1466, -21.9426),
    "Marrakesh": ("marrakesh", 31.6295, -7.9811),
    "Bangkok": ("bangkok", 13.7563, 100.5018),
    "Buenos Aires": ("buenos_aires", -34.6037, -58.3816),
    "Cape Town": ("cape_town", -33.9249, 18.4241),
    "New Orleans": ("new_orleans", 29.9511, -90.0715),
}


def _load_registry() -> dict:
    if REGISTRY_PATH.exists():
        return json.loads(REGISTRY_PATH.read_text())
    return {}


def _save_registry(registry: dict) -> None:
    REGISTRY_PATH.parent.mkdir(parents=True, exist_ok=True)
    REGISTRY_PATH.write_text(json.dumps(registry, indent=2))


class DestinationRegistry:
    """
    Tracks every destination the system knows about: its slug (for vector
    store metadata), coordinates (for OpenTripMap), tags text (for matching
    vague queries), and whether it's been ingested into the vector store yet.
    """

    def __init__(self):
        self._data = _load_registry()
        # Seed on first run / merge in any new seeds.
        for name, (slug, lat, lon) in SEED_DESTINATIONS.items():
            if name not in self._data:
                self._data[name] = {
                    "slug": slug,
                    "lat": lat,
                    "lon": lon,
                    "tags_text": "",
                    "ingested": False,
                }
        _save_registry(self._data)

    def get(self, name: str) -> dict | None:
        return self._data.get(name)

    def all(self) -> dict:
        return self._data

    def upsert(self, name: str, slug: str, lat: float, lon: float, tags_text: str = "", ingested: bool = False):
        existing = self._data.get(name, {})
        existing.update(
            {
                "slug": slug,
                "lat": lat,
                "lon": lon,
                "tags_text": tags_text or existing.get("tags_text", ""),
                "ingested": ingested or existing.get("ingested", False),
            }
        )
        self._data[name] = existing
        _save_registry(self._data)

    def mark_ingested(self, name: str):
        if name in self._data:
            self._data[name]["ingested"] = True
            _save_registry(self._data)

    def set_tags_text(self, name: str, tags_text: str):
        if name in self._data:
            self._data[name]["tags_text"] = tags_text
            _save_registry(self._data)
