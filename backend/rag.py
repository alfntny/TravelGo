"""
Orchestration: ties constraint extraction, destination indexing, popular-
spot lookup, retrieval, and generation into the two user-facing flows:

  - Named destination -> full day-by-day itinerary, with a popular-spots
    highlight reel up front and citations back to the Wikivoyage sections
    that informed each part of the plan.
  - No destination named -> 2-3 suggested destinations (matched against
    the stated constraints), each with its own popular-spots highlight,
    so the user can pick one and re-ask.
"""
from __future__ import annotations

import json
import re

from constraints import extract_constraints
from corpus_manager import DestinationNotFoundError, ensure_destination_indexed
from destination_matcher import match_destinations
from destinations import DestinationRegistry
from llm_client import LLMNotConfiguredError, generate
from opentripmap import OpenTripMapError, geocode, get_popular_spots
from vector_store import VectorStore
from weather import get_climate_summary_cached, parse_month

# Event "type" values the frontend knows how to render with a matching icon.
# Mirrors the Wikivoyage section names the old bracket-citation style used
# (e.g. "[Eat]"), just as a closed enum now instead of free text, so the
# flowchart-style itinerary UI can render one node per event reliably.
EVENT_TYPES = [
    "sleep", "eat", "drink", "see", "do", "get_around", "buy", "stay_safe", "go_next",
]

ITINERARY_SYSTEM_PROMPT = """You are a travel planning assistant. Build a
day-by-day itinerary using ONLY the context excerpts provided (Wikivoyage
sections and a list of popular/notable spots). Respect every stated
constraint: trip length, budget level, mobility/family needs, interests,
and season/dates.

Respond with ONLY a JSON object, no other text, matching this schema. Use
plain straight double-quote characters (") for all JSON structure -- never
typographic/smart quotes (" " ' '), which break JSON parsing:

{
  "intro": "<one short sentence framing the trip -- budget, climate, etc.>",
  "days": [
    {
      "day": 1,
      "label": "<short title for the day, e.g. 'Arrival & Station Dining'>",
      "events": [
        {"type": "<one of: sleep, eat, drink, see, do, get_around, buy, stay_safe, go_next>",
         "text": "<one concrete, specific action -- a single sentence>"}
      ]
    }
  ]
}

Rules:
- "type" must be exactly one of the listed values -- this maps to an icon in
  the UI, so don't invent new ones. Use "stay_safe" for any safety/mobility
  flag relevant to this traveler, and "go_next" for a trip extension/next-stop
  suggestion.
- The "days" array MUST have exactly as many entries as the stated trip
  length -- not fewer, not more.
- Every "sleep" and "eat" event MUST be grounded in an option from that
  tier in the [Sleep]/[Eat] context excerpts matching the stated budget
  level -- do not default to a different tier, and do not invent a venue
  that isn't in the given context.
- If the context doesn't cover something (e.g. no budget-tier info for a
  requested activity), say so plainly in that event's "text" rather than
  inventing specifics or silently picking a different tier.
- Weave in 2-3 of the popular/notable spots from the provided list where
  they fit naturally into the plan, as their own events.
- Include at least one "stay_safe" event if the context has anything
  relevant to this traveler's stated mobility/family needs or general safety.
- Each day should have 3-6 events, roughly chronological.
- Keep each event's "text" concise: one sentence, no sub-bullets.
"""

_EMPTY_ITINERARY: dict = {"intro": None, "days": []}


def _strip_code_fences(text: str) -> str:
    match = re.search(r"```(?:json)?\s*(.*?)\s*```", text, re.DOTALL)
    return match.group(1) if match else text


# Gemini occasionally "prettifies" its own JSON output by swapping straight
# quotes for typographic/smart quotes (e.g. "like this" instead of "like
# this") -- harmless-looking, but json.loads requires straight double quotes
# as structural delimiters, so this alone was enough to break parsing and
# fall through to the raw-text fallback (the whole JSON blob dumped as one
# giant event, which is what was happening here).
_SMART_QUOTE_MAP = str.maketrans({
    "“": '"', "”": '"',  # “ ”
    "‘": "'", "’": "'",  # ‘ ’
})


def _normalize_smart_quotes(text: str) -> str:
    return text.translate(_SMART_QUOTE_MAP)


def _parse_itinerary_json(raw_text: str) -> dict:
    """
    Parses the model's response into the {"intro", "days": [...]} shape.
    Falls back to wrapping the raw text as a single note-event rather than
    failing the whole request if the model didn't return valid JSON --
    same degrade-gracefully approach as destination_matcher.py.
    """
    cleaned = _normalize_smart_quotes(_strip_code_fences(raw_text).strip())
    try:
        parsed = json.loads(cleaned)
    except json.JSONDecodeError:
        return {
            "intro": None,
            "days": [
                {
                    "day": 1,
                    "label": "Itinerary",
                    "events": [{"type": "see", "text": raw_text.strip() or "(no itinerary generated)"}],
                }
            ],
        }

    parsed.setdefault("intro", None)
    parsed.setdefault("days", [])
    # Guard against an event with a type the frontend doesn't know -- fall
    # back it to "see" rather than letting a bad icon lookup break rendering.
    for day in parsed["days"]:
        for event in day.get("events", []):
            if event.get("type") not in EVENT_TYPES:
                event["type"] = "see"
    return parsed


def _get_popular_spots_safe(lat: float | None, lon: float | None, destination_name: str) -> tuple[list[dict], str | None]:
    """Returns (spots, warning). Never raises -- popularity data is a nice-to-have,
    not a hard dependency for the rest of the pipeline."""
    if lat is None or lon is None:
        try:
            coords = geocode(destination_name)
        except OpenTripMapError as e:
            return [], str(e)
        if not coords:
            return [], f"Could not geocode '{destination_name}' for popular-spots lookup."
        lat, lon = coords
    try:
        return get_popular_spots(lat, lon), None
    except OpenTripMapError as e:
        return [], str(e)


def _retrieve_for_itinerary(store: VectorStore, destination: str, constraints: dict) -> list[dict]:
    interests = constraints.get("interests") or []
    query_text = f"Trip planning for interests: {', '.join(interests) if interests else 'general sightseeing'}"
    hits = store.query(query_text, destination=destination, top_k=6)

    # Always pull in logistics-critical sections regardless of semantic match,
    # since a query about "food and nightlife" shouldn't accidentally drop
    # safety/mobility info the traveler needs.
    #
    # "Sleep" and "Eat" are forced in too -- these are where Wikivoyage
    # articles actually split options by budget tier (Budget/Mid-range/
    # Splurge). Without forcing them in, the stated budget level never had
    # any budget-tiered venue data behind it -- it was just a label sitting
    # in the prompt with nothing for the model to ground it against, which
    # is why cheap/mid/posh runs ended up reading almost identically.
    for forced_section in ("Stay safe", "Get around", "Sleep", "Eat"):
        existing_sections = {h["section"] for h in hits}
        if forced_section not in existing_sections:
            top_k = 2 if forced_section in ("Sleep", "Eat") else 1
            hits.extend(store.query_section(destination, forced_section, top_k=top_k))

    return hits


_BUDGET_LABELS = {
    "low": "cheap / budget-conscious",
    "medium": "mid-range",
    "high": "posh / splurge",
}


def _build_requirements_block(constraints: dict, destination: str) -> str:
    """
    Plain, explicit statement of what the traveler actually asked for --
    deliberately NOT a Python dict dump (the old f"Constraints: {constraints}"
    approach). A raw dict repr is easy for the model to skim past; stating
    each requirement as its own line, including an explicit instruction to
    match it, makes each one much harder to silently ignore.
    """
    days = constraints.get("days")
    budget = constraints.get("budget")
    mobility = constraints.get("mobility_needs")
    interests = constraints.get("interests") or []
    season = constraints.get("season_or_dates")

    lines = [f"Destination: {destination}"]
    lines.append(f"Trip length: exactly {days} days" if days else "Trip length: not specified -- use your judgment, default to 3 days")
    if budget:
        lines.append(
            f"Budget level: {_BUDGET_LABELS.get(budget, budget)} -- every Sleep/Eat choice below "
            f"MUST be pulled from this tier in the context excerpts, not a different tier"
        )
    if mobility:
        lines.append(f"Mobility/family needs: {mobility}")
    if interests:
        lines.append(f"Stated interests: {', '.join(interests)}")
    if season:
        lines.append(f"Travel month: {season}")

    return "\n".join(lines)


def _build_itinerary_prompt(
    constraints: dict, destination: str, hits: list[dict], popular_spots: list[dict], climate: dict | None
) -> str:
    context_blocks = [f"[{h['section']}]\n{h['text']}" for h in hits]
    context = "\n\n---\n\n".join(context_blocks) if context_blocks else "(no matching content found)"

    spots_block = (
        "\n".join(f"- {s['name']} (notability: {s['rate']})" for s in popular_spots)
        if popular_spots
        else "(no popular-spots data available)"
    )

    climate_block = (
        f"Real expected weather for the stated travel month: {climate['summary']}\n\n"
        if climate
        else ""
    )

    requirements = _build_requirements_block(constraints, destination)

    return (
        f"{requirements}\n\n"
        f"{climate_block}"
        f"Popular/notable spots (external ranking):\n{spots_block}\n\n"
        f"Wikivoyage context excerpts (note: the [Sleep] and [Eat] sections below often list "
        f"several options across different budget tiers -- pick ONLY the ones matching the "
        f"stated budget level above):\n\n{context}"
    )


def plan_named_destination(user_text: str, constraints: dict, store: VectorStore, registry: DestinationRegistry) -> dict:
    requested_name = constraints["destination"]
    try:
        canonical = ensure_destination_indexed(requested_name, store, registry)
    except DestinationNotFoundError as e:
        return {"mode": "error", "message": str(e)}

    entry = registry.get(canonical) or {}
    lat, lon = entry.get("lat"), entry.get("lon")
    popular_spots, spots_warning = _get_popular_spots_safe(lat, lon, canonical)

    climate = None
    month = parse_month(constraints.get("season_or_dates") or "")
    if month and lat is not None and lon is not None:
        climate = get_climate_summary_cached(lat, lon, month)

    hits = _retrieve_for_itinerary(store, canonical, constraints)

    prompt = _build_itinerary_prompt(constraints, canonical, hits, popular_spots, climate)
    try:
        raw_text = generate(ITINERARY_SYSTEM_PROMPT, prompt, max_output_tokens=3000)
        itinerary = _parse_itinerary_json(raw_text)
    except LLMNotConfiguredError as e:
        itinerary = {
            "intro": f"{e} Here are the raw retrieved sections and popular spots instead.",
            "days": [],
        }

    return {
        "mode": "itinerary",
        "destination": canonical,
        "itinerary": itinerary,
        "popular_spots": popular_spots,
        "spots_warning": spots_warning,
        "climate": climate,
        "sources": hits,
    }


def plan_vague_query(constraints: dict, store: VectorStore, registry: DestinationRegistry) -> dict:
    matches = match_destinations(constraints, registry)
    month = parse_month(constraints.get("season_or_dates") or "")

    suggestions = []
    for m in matches:
        name = m.get("destination")
        if not name:
            continue
        try:
            canonical = ensure_destination_indexed(name, store, registry)
        except DestinationNotFoundError:
            continue
        entry = registry.get(canonical) or {}
        lat, lon = entry.get("lat"), entry.get("lon")
        popular_spots, spots_warning = _get_popular_spots_safe(lat, lon, canonical)
        climate = get_climate_summary_cached(lat, lon, month) if (month and lat is not None and lon is not None) else None
        suggestions.append(
            {
                "destination": canonical,
                "reason": m.get("reason"),
                "popular_spots": popular_spots,
                "spots_warning": spots_warning,
                "climate": climate,
            }
        )

    return {"mode": "suggestions", "constraints": constraints, "suggestions": suggestions}


def plan_from_constraints(constraints: dict, store: VectorStore, registry: DestinationRegistry) -> dict:
    """
    Entry point for a constraints dict that's already structured -- i.e. built
    directly from the form fields (place/days/budget/month) rather than
    extracted from free text. Routes the same way plan_trip does: a named
    destination gets the full itinerary flow, no destination gets the
    discovery/suggestions flow.
    """
    if constraints.get("destination"):
        return plan_named_destination("", constraints, store, registry)
    return plan_vague_query(constraints, store, registry)


def plan_trip(user_text: str, store: VectorStore, registry: DestinationRegistry) -> dict:
    """Legacy free-text entry point: parses constraints out of raw text first.
    Kept for anything that still wants to hand in one free-text query string."""
    constraints = extract_constraints(user_text)
    return plan_from_constraints(constraints, store, registry)
