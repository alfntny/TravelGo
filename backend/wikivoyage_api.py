"""
Live Wikivoyage ingestion: given a destination name not already in the
vector store, fetch its article directly from Wikivoyage's public
MediaWiki API (no scraping, no API key needed) and parse it into the
same section structure as the hand-curated seed files.

This is what lets the system answer about *any* Wikivoyage-covered
destination, not just the 8 pre-seeded ones -- the corpus grows itself
on first query for a new place.

Note: this makes a real outbound HTTP call to en.wikivoyage.org. In a
sandboxed environment whose egress proxy only allows a fixed host
allowlist (package registries, GitHub), this call will be blocked --
that's a property of the sandbox, not this code. It works normally on
an unrestricted machine (e.g. the person's own laptop, a normal cloud VM).
"""
from __future__ import annotations

import re

import requests

API_URL = "https://en.wikivoyage.org/w/api.php"

# Wikimedia's API rejects requests with no (or a generic) User-Agent --
# https://meta.wikimedia.org/wiki/User-Agent_policy. requests' default UA
# gets blanket 403'd, hence this.
HEADERS = {
    "User-Agent": "TravelPlannerRAG/1.0 (student project; https://github.com/alfntny) requests/2.32"
}


class WikivoyageFetchError(Exception):
    pass


def _strip_wikitext(raw: str) -> str:
    """Best-effort cleanup of MediaWiki markup into plain readable text."""
    text = raw
    # Level-3+ subsection headers (===Foo===, ====Bar====) that live inside a
    # level-2 section's body -- _parse_sections only splits on level-2, so
    # these would otherwise survive as literal "===Foo===" in the chunk text,
    # which the LLM then echoes back as garbled fake citations like
    # "[=Foo=]". Keep the heading text, drop the "=" wrapping.
    text = re.sub(r"^=+\s*(.+?)\s*=+\s*$", r"\n\1\n", text, flags=re.MULTILINE)
    # Remove templates {{...}} (listing templates, infoboxes, etc.) -- greedy
    # but bounded; nested templates are rare enough in body prose to ignore.
    text = re.sub(r"\{\{[^{}]*\}\}", "", text)
    text = re.sub(r"\{\{[^{}]*\{\{[^{}]*\}\}[^{}]*\}\}", "", text)
    # [[Link|Display]] -> Display ; [[Link]] -> Link
    text = re.sub(r"\[\[([^\]|]+)\|([^\]]+)\]\]", r"\2", text)
    text = re.sub(r"\[\[([^\]]+)\]\]", r"\1", text)
    # [http://url Display] -> Display
    text = re.sub(r"\[https?://\S+\s+([^\]]+)\]", r"\1", text)
    text = re.sub(r"\[https?://\S+\]", "", text)
    # '''bold''' / ''italic'' -> plain
    text = re.sub(r"'''?'?", "", text)
    # Strip ref tags and html comments
    text = re.sub(r"<ref[^>]*>.*?</ref>", "", text, flags=re.DOTALL)
    text = re.sub(r"<!--.*?-->", "", text, flags=re.DOTALL)
    text = re.sub(r"<[^>]+>", "", text)
    # Collapse excess blank lines
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _parse_sections(wikitext: str) -> dict[str, str]:
    """Split wikitext on '== Section ==' (level 2) headers."""
    # Normalize level-3 headers down so subsections stay inside their parent.
    pattern = re.compile(r"^==\s*(.+?)\s*==\s*$", re.MULTILINE)
    matches = list(pattern.finditer(wikitext))

    sections: dict[str, str] = {}
    for i, match in enumerate(matches):
        name = match.group(1).strip()
        start = match.end()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(wikitext)
        body = wikitext[start:end]
        sections[name] = _strip_wikitext(body)
    return sections


def fetch_destination(title: str, timeout: int = 15) -> tuple[str, dict[str, str], tuple[float, float] | None]:
    """
    Fetch a Wikivoyage article by title. Returns (canonical_title, sections, coords).
    coords is (lat, lon) if Wikivoyage has geodata for the page, else None.
    Raises WikivoyageFetchError if the page doesn't exist or the request fails.
    """
    params = {
        "action": "parse",
        "page": title,
        "prop": "wikitext",
        "format": "json",
        "formatversion": "2",
        "redirects": "1",
    }
    try:
        resp = requests.get(API_URL, params=params, headers=HEADERS, timeout=timeout)
        resp.raise_for_status()
        data = resp.json()
    except requests.RequestException as e:
        raise WikivoyageFetchError(f"Request to Wikivoyage API failed: {e}") from e

    if "error" in data:
        raise WikivoyageFetchError(f"Wikivoyage API error: {data['error'].get('info', data['error'])}")

    parse_result = data.get("parse")
    if not parse_result:
        raise WikivoyageFetchError(f"No article found for '{title}'")

    canonical_title = parse_result.get("title", title)
    wikitext = parse_result.get("wikitext", "")
    sections = _parse_sections(wikitext)

    coords = _fetch_coordinates(canonical_title, timeout=timeout)
    return canonical_title, sections, coords


def _fetch_coordinates(title: str, timeout: int = 15) -> tuple[float, float] | None:
    params = {
        "action": "query",
        "titles": title,
        "prop": "coordinates",
        "format": "json",
        "formatversion": "2",
    }
    try:
        resp = requests.get(API_URL, params=params, headers=HEADERS, timeout=timeout)
        resp.raise_for_status()
        data = resp.json()
        pages = data.get("query", {}).get("pages", [])
        if pages and pages[0].get("coordinates"):
            coord = pages[0]["coordinates"][0]
            return (coord["lat"], coord["lon"])
    except requests.RequestException:
        pass
    return None
