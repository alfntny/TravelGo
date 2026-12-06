"""
Stage: free-text constraint extraction.

Turns something like "3 days in Lisbon, tight budget, traveling with a
toddler" into a structured record the rest of the pipeline can act on:
which destination (if any) was named, how many days, budget level,
mobility/family needs, and topical interests. This is the step that
makes retrieval "constraint-aware" instead of a flat semantic search.
"""
from __future__ import annotations

import json
import re

from llm_client import MODEL_LITE, LLMNotConfiguredError, generate

SYSTEM_PROMPT = """You extract structured trip-planning constraints from a
traveler's free-text request. Respond with ONLY a JSON object, no other text,
matching this schema:

{
  "destination": string or null,   // a named city/place, exactly as commonly spelled in English, or null if none was named
  "days": integer or null,         // trip length in days, or null if not stated
  "budget": "low" | "medium" | "high" | null,
  "mobility_needs": string or null,  // e.g. "traveling with a toddler", "limited walking", "wheelchair user" -- or null
  "interests": [string],           // short topical tags, e.g. ["food", "history", "nightlife", "nature", "beaches"]
  "season_or_dates": string or null  // e.g. "December", "next summer" -- or null
}

If the request names no specific destination, set "destination" to null --
do not guess one. Keep "interests" to at most 5 short tags."""

_EMPTY_CONSTRAINTS = {
    "destination": None,
    "days": None,
    "budget": None,
    "mobility_needs": None,
    "interests": [],
    "season_or_dates": None,
}


def _strip_code_fences(text: str) -> str:
    match = re.search(r"```(?:json)?\s*(.*?)\s*```", text, re.DOTALL)
    return match.group(1) if match else text


def extract_constraints(user_text: str) -> dict:
    try:
        raw_text = generate(SYSTEM_PROMPT, user_text, max_output_tokens=512)
    except LLMNotConfiguredError:
        # Graceful degradation: no key means no LLM-based extraction. Return
        # an empty-ish constraint set so the caller can decide how to proceed.
        return {**_EMPTY_CONSTRAINTS, "_degraded": True}

    cleaned = _strip_code_fences(raw_text).strip()

    try:
        parsed = json.loads(cleaned)
    except json.JSONDecodeError:
        # Fall back to an empty constraint set rather than crashing the request.
        parsed = dict(_EMPTY_CONSTRAINTS)

    parsed.setdefault("interests", [])
    return parsed


NOTES_SYSTEM_PROMPT = """You extract trip-planning details from a short
free-text note a traveler added alongside a structured form (so destination,
days, budget, and month are already known separately -- ignore any mention
of those here). Respond with ONLY a JSON object, no other text:

{
  "mobility_needs": string or null,  // e.g. "traveling with a toddler", "limited walking" -- or null
  "interests": [string]              // short topical tags, e.g. ["food", "history", "nightlife"], at most 5
}

If the note is empty or has nothing relevant, return {"mobility_needs": null, "interests": []}."""


def extract_from_notes(notes: str) -> dict:
    """
    Lighter-weight extraction scoped to just the free-text "notes" field of
    the structured form (place/days/budget/month are already structured
    fields by that point, so this only needs to pull mobility_needs and
    interests out of whatever extra text the user added).
    """
    empty = {"mobility_needs": None, "interests": []}
    if not notes or not notes.strip():
        return empty

    try:
        raw_text = generate(
            NOTES_SYSTEM_PROMPT, notes, max_output_tokens=256, model=MODEL_LITE
        )
    except LLMNotConfiguredError:
        return empty

    cleaned = _strip_code_fences(raw_text).strip()
    try:
        parsed = json.loads(cleaned)
    except json.JSONDecodeError:
        return empty

    parsed.setdefault("mobility_needs", None)
    parsed.setdefault("interests", [])
    return parsed
