"""
Thin wrapper around the Gemini API (google-genai SDK) so the three call
sites (constraint extraction, destination matching, itinerary generation)
share one place to swap models, handle the missing-key case, and get
mocked in tests.

Uses the free-tier Gemini Flash model. Requires GEMINI_API_KEY, a free
key from https://aistudio.google.com/apikey (no card required).

Note: Flash-Lite (the even cheaper/faster tier) was tried first here, but
its reasoning was too shallow for destination-matching/itinerary tasks --
it wasn't reliably weighing a destination's climate blurb against the
traveler's stated month (e.g. still suggesting a destination for a month
its own blurb says to avoid). Flash reasons through that correctly.

That said, Flash's free tier is only 20 requests/day -- far too tight to
share with simple tasks. Lite's free tier is 500/day and is more than
capable of the "extract a couple of fields from a short note" job in
constraints.extract_from_notes. So callers that don't need Flash's
reasoning can pass model=MODEL_LITE to spend from the bigger pool instead.
"""
from __future__ import annotations

import os
import time

from google import genai
from google.genai import errors as genai_errors
from google.genai import types

MODEL = "gemini-3.5-flash-lite"
MODEL_LITE = "gemini-3.5-flash-lite"

# Gemini's free tier occasionally returns a transient 503 ("high demand").
# Retry a couple of times with a short backoff before giving up, so a
# single flaky response doesn't fail the whole /plan request.
MAX_RETRIES = 3
RETRY_BACKOFF_SECONDS = 2


class LLMNotConfiguredError(Exception):
    pass


def get_api_key() -> str | None:
    return os.environ.get("GEMINI_API_KEY")


def generate(
    system_prompt: str,
    user_content: str,
    max_output_tokens: int = 1024,
    model: str | None = None,
) -> str:
    """
    Single call: system instruction + user content -> response text.
    Raises LLMNotConfiguredError if no API key is set, so callers can decide
    how to degrade gracefully rather than this module silently returning
    empty output.

    `model` defaults to MODEL (the full-reasoning model); pass MODEL_LITE
    for simple extraction-type calls to spend from Lite's much bigger daily
    free-tier quota instead.
    """
    api_key = get_api_key()
    if not api_key:
        raise LLMNotConfiguredError(
            "No GEMINI_API_KEY set. Get a free key at https://aistudio.google.com/apikey "
            "(no card required) and set it as an env var."
        )

    client = genai.Client(api_key=api_key)
    use_model = model or MODEL

    last_error: Exception | None = None
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            response = client.models.generate_content(
                model=use_model,
                contents=user_content,
                config=types.GenerateContentConfig(
                    system_instruction=system_prompt,
                    max_output_tokens=max_output_tokens,
                ),
            )
            return response.text or ""
        except genai_errors.ServerError as e:
            # 503/500-class errors are Gemini's side being briefly overloaded,
            # not a problem with the request -- worth a retry. A 4xx (bad
            # request, auth, etc.) is a ClientError and is raised immediately.
            last_error = e
            if attempt < MAX_RETRIES:
                time.sleep(RETRY_BACKOFF_SECONDS * attempt)
            continue

    raise last_error
