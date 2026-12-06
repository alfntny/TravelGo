"""
Stage: destination matching for vague queries ("somewhere warm and cheap
in December" with no city named).

With only a handful of seeded destinations, hand-rolled scoring rules
would be brittle and wouldn't generalize if more destinations get added
later. Instead this hands the LLM the extracted constraints plus each
known destination's short tags blurb and asks it to pick the best 2-3
matches with a one-line reason each -- simple, and scales as the registry
grows without rule maintenance.

Climate is handled separately from the hand-written tags blurb: when a
month is given, each candidate also gets a real Open-Meteo climate summary
(see weather.py) appended to its blurb. This is what lets a live-fetched
destination (which has no hand-written tags_text at all) still compete on
equal footing for a "somewhere warm in March"-style query -- all it needs
is coordinates, which every registry entry has.
"""
from __future__ import annotations

import json
import re

from destinations import DestinationRegistry
from llm_client import LLMNotConfiguredError, generate
from weather import get_climate_summary_cached, parse_month

SYSTEM_PROMPT = """You match a traveler's constraints to the best-fitting
destinations from a fixed list. You will be given the constraints and a list
of destinations, each with a blurb (tags like budget level, mobility,
family-friendliness, what it's best for -- plus a real climate summary for
the stated month, when one is available).

If the traveler gave a month and a climate preference (e.g. "warm"), weigh
each destination's actual climate summary for that month over any general
reputation it might have -- a destination with no climate summary available
should be judged on its other tags only, not excluded for that reason alone.

Respond with ONLY a JSON array of 2-3 matches, most relevant first:
[{"destination": "<name from the list, exactly as given>", "reason": "<one short sentence on why this fits>"}]

Only pick destinations that genuinely fit the stated constraints. If
fewer than 2 destinations fit reasonably well, return fewer -- don't force
weak matches."""


def _strip_code_fences(text: str) -> str:
    match = re.search(r"```(?:json)?\s*(.*?)\s*```", text, re.DOTALL)
    return match.group(1) if match else text


def _build_candidate_blurb(name: str, entry: dict, month: int | None) -> str:
    parts = []
    if entry.get("tags_text"):
        parts.append(entry["tags_text"])

    lat, lon = entry.get("lat"), entry.get("lon")
    if month and lat is not None and lon is not None:
        climate = get_climate_summary_cached(lat, lon, month)
        if climate:
            parts.append(f"climate this month: {climate['summary']}")

    return "; ".join(parts) if parts else "(no details available)"


def match_destinations(constraints: dict, registry: DestinationRegistry) -> list[dict]:
    month = parse_month(constraints.get("season_or_dates") or "")

    # Any registry entry with coordinates is a candidate now, not just ones
    # with a hand-written tags_text -- climate data alone is enough to judge
    # a live-fetched destination against a seasonal query.
    candidates = {
        name: _build_candidate_blurb(name, entry, month)
        for name, entry in registry.all().items()
        if entry.get("lat") is not None and entry.get("lon") is not None
    }

    if not candidates:
        return []

    listing = "\n\n".join(f"- {name}: {blurb}" for name, blurb in candidates.items())
    user_prompt = (
        f"Constraints:\n{json.dumps(constraints, indent=2)}\n\n"
        f"Known destinations:\n{listing}"
    )

    try:
        raw_text = generate(SYSTEM_PROMPT, user_prompt, max_output_tokens=512)
    except LLMNotConfiguredError:
        # Degraded fallback: no key -> just return the known destinations
        # untouched by matching logic.
        return [{"destination": name, "reason": None} for name in list(candidates)[:3]]

    cleaned = _strip_code_fences(raw_text).strip()

    try:
        matches = json.loads(cleaned)
        if isinstance(matches, list):
            return matches
    except json.JSONDecodeError:
        pass

    return [{"destination": name, "reason": None} for name in list(candidates)[:3]]
