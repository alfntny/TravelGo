"""
Stage 2: Embedding + vector store, with metadata filtering by destination.

This is the piece that makes retrieval "constraint-aware" rather than pure
nearest-neighbor: a query for Lisbon should never surface a Kyoto chunk no
matter how semantically similar the text looks, so destination is a hard
Chroma metadata filter, applied before/alongside the semantic search.
"""
from __future__ import annotations

import os

# Model files are cached locally after the first download. Skip the
# network round-trip to Hugging Face on every startup/reload and go
# straight to the local cache -- this is what was causing the ~15-20s
# delay (and connection-reset retries) before the server came up.
os.environ.setdefault("HF_HUB_OFFLINE", "1")

from pathlib import Path
from typing import TYPE_CHECKING

import chromadb
from chromadb.config import Settings

from ingest import Chunk

if TYPE_CHECKING:
    from sentence_transformers import SentenceTransformer

EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"
DB_DIR = Path(__file__).parent.parent / "data" / "chroma_db"
COLLECTION_NAME = "travel_guides"


class VectorStore:
    def __init__(self, db_dir: Path = DB_DIR):
        db_dir.mkdir(parents=True, exist_ok=True)
        self._client = chromadb.PersistentClient(
            path=str(db_dir), settings=Settings(anonymized_telemetry=False)
        )
        self._collection = self._client.get_or_create_collection(COLLECTION_NAME)
        # Loaded lazily (see `model` property below) -- instantiating
        # SentenceTransformer takes a few seconds, and doing it here would
        # block uvicorn from opening its port until it's done. Deferring it
        # to first actual use lets the server start accepting connections
        # immediately; the first embed call just pays that cost instead.
        self._model_instance = None

    @property
    def _model(self) -> "SentenceTransformer":
        if self._model_instance is None:
            # Imported here, not at module level: `sentence_transformers`
            # pulls in torch/transformers, which takes several seconds to
            # import on its own, before any model is even loaded. Doing
            # that import at module load time (i.e. when main.py imports
            # this module, before uvicorn opens its port) was still part
            # of the startup delay even after the model instantiation
            # itself was deferred.
            from sentence_transformers import SentenceTransformer

            self._model_instance = SentenceTransformer(EMBEDDING_MODEL_NAME)
        return self._model_instance

    def add_chunks(self, chunks: list[Chunk]) -> int:
        if not chunks:
            return 0
        embeddings = self._model.encode([c.text for c in chunks]).tolist()
        self._collection.add(
            ids=[c.id for c in chunks],
            embeddings=embeddings,
            documents=[c.text for c in chunks],
            metadatas=[{"destination": c.destination, "section": c.section} for c in chunks],
        )
        return len(chunks)

    def has_destination(self, destination: str) -> bool:
        """Check whether any chunks for this destination are already indexed."""
        result = self._collection.get(where={"destination": destination}, limit=1)
        return len(result.get("ids", [])) > 0

    def query(self, question: str, destination: str | None = None, top_k: int = 6) -> list[dict]:
        """
        Retrieve top_k chunks, optionally hard-filtered to one destination.
        `destination=None` searches across everything (used for cross-
        destination exploration, not itinerary generation).
        """
        query_embedding = self._model.encode([question]).tolist()
        kwargs = {"query_embeddings": query_embedding, "n_results": top_k}
        if destination:
            kwargs["where"] = {"destination": destination}

        results = self._collection.query(**kwargs)

        hits = []
        ids = results.get("ids", [[]])[0]
        docs = results.get("documents", [[]])[0]
        metas = results.get("metadatas", [[]])[0]
        dists = results.get("distances", [[]])[0]
        for i in range(len(ids)):
            hits.append(
                {
                    "id": ids[i],
                    "text": docs[i],
                    "destination": metas[i].get("destination"),
                    "section": metas[i].get("section"),
                    "distance": dists[i],
                }
            )
        return hits

    def query_section(self, destination: str, section: str, top_k: int = 1) -> list[dict]:
        """Fetch a specific section (e.g. 'Stay safe') for a destination directly."""
        result = self._collection.get(
            where={"$and": [{"destination": destination}, {"section": section}]}, limit=top_k
        )
        hits = []
        for i, doc_id in enumerate(result.get("ids", [])):
            hits.append(
                {
                    "id": doc_id,
                    "text": result["documents"][i],
                    "destination": result["metadatas"][i].get("destination"),
                    "section": result["metadatas"][i].get("section"),
                }
            )
        return hits

    def count(self) -> int:
        return self._collection.count()

    def reset(self) -> None:
        self._client.delete_collection(COLLECTION_NAME)
        self._collection = self._client.get_or_create_collection(COLLECTION_NAME)
