"""
Ties together the destination registry, the vector store, the seed files,
and the live Wikivoyage fetcher: the single entry point that guarantees
"this destination's content is in the vector store" before any retrieval
happens, regardless of whether it was pre-seeded or needs fetching now.
"""
from __future__ import annotations

from pathlib import Path

from destinations import DestinationRegistry
from ingest import chunk_destination_file, chunk_destination_text
from vector_store import VectorStore
from wikivoyage_api import WikivoyageFetchError, fetch_destination

RAW_DIR = Path(__file__).parent.parent / "data" / "raw"


class DestinationNotFoundError(Exception):
    pass


def ensure_destination_indexed(name: str, store: VectorStore, registry: DestinationRegistry) -> str:
    """
    Make sure `name`'s content is in the vector store. Returns the canonical
    destination name used in metadata (may differ slightly in capitalization
    from what the user typed, for a live-fetched destination).

    - Already indexed (seed or previously live-fetched) -> no-op, return fast.
    - Known seed, not yet indexed -> load from data/raw/<slug>.md.
    - Unknown -> fetch live from the Wikivoyage API, chunk, index, register.
    """
    entry = registry.get(name)

    if entry and entry.get("ingested") and store.has_destination(name):
        return name

    if entry and not entry.get("ingested"):
        # Known seed destination, just hasn't been loaded into this store yet.
        slug = entry["slug"]
        md_path = RAW_DIR / f"{slug}.md"
        if md_path.exists():
            chunks, tags_text = chunk_destination_file(md_path)
            store.add_chunks(chunks)
            registry.set_tags_text(name, tags_text)
            registry.mark_ingested(name)
            return name

    # Not in the registry at all (or seed file missing) -> live fetch.
    try:
        canonical_title, sections, coords = fetch_destination(name)
    except WikivoyageFetchError as e:
        raise DestinationNotFoundError(
            f"Could not find or fetch a Wikivoyage article for '{name}': {e}"
        ) from e

    chunks = chunk_destination_text(canonical_title, canonical_title, sections)
    if not chunks:
        raise DestinationNotFoundError(f"Wikivoyage article for '{name}' had no usable content.")
    store.add_chunks(chunks)

    lat, lon = coords if coords else (None, None)
    registry.upsert(
        canonical_title,
        slug=canonical_title.lower().replace(" ", "_"),
        lat=lat,
        lon=lon,
        tags_text="",
        ingested=True,
    )
    return canonical_title
