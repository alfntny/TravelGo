"""
FastAPI app wiring everything together.

Run with:
    uvicorn main:app --reload --port 8000
(from inside backend/)
"""
from __future__ import annotations

import threading
from pathlib import Path

from typing import Literal

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from constraints import extract_from_notes
from corpus_manager import ensure_destination_indexed
from destinations import DestinationRegistry
from rag import plan_from_constraints
from vector_store import VectorStore

BUDGET_MAP = {"cheap": "low", "mid": "medium", "posh": "high"}

app = FastAPI(title="Travel Planner RAG")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

store = VectorStore()
registry = DestinationRegistry()


def _preindex_seed_destinations():
    """
    Index all pre-seeded destinations up front, not just whichever ones a
    user happens to name first. Without this, a vague query ("somewhere
    cheap and warm") has nothing to match against except whatever's
    already been looked up by name this session, since the destination
    matcher only considers entries with populated tags_text.
    """
    for name, entry in registry.all().items():
        if not entry.get("ingested"):
            try:
                ensure_destination_indexed(name, store, registry)
            except Exception as e:
                print(f"Failed to pre-index {name}: {e}")


@app.on_event("startup")
def _start_preindexing_in_background():
    # Uvicorn doesn't open its listening port until startup handlers
    # return, so doing this work (which includes loading the embedding
    # model) inline here is exactly what was causing the "connection
    # refused" delay. Running it on a background thread instead lets the
    # server start accepting connections immediately; any destinations
    # not yet indexed just aren't available as vague-query candidates
    # until this thread finishes a few seconds later (a named-destination
    # query still indexes on demand regardless, same as before).
    threading.Thread(target=_preindex_seed_destinations, daemon=True).start()


class PlanRequest(BaseModel):
    place: str | None = None
    surprise_me: bool = False
    days: int | None = None
    budget: Literal["cheap", "mid", "posh"] | None = None
    month: str | None = None
    notes: str | None = None


@app.get("/health")
def health():
    return {
        "status": "ok",
        "chunks_indexed": store.count(),
        "destinations_known": len(registry.all()),
    }


@app.post("/plan")
def plan(req: PlanRequest):
    if not req.surprise_me and not (req.place and req.place.strip()):
        raise HTTPException(400, "Enter a place, or choose Surprise me.")

    notes_extracted = extract_from_notes(req.notes or "")

    constraints = {
        "destination": None if req.surprise_me else req.place.strip(),
        "days": req.days,
        "budget": BUDGET_MAP.get(req.budget) if req.budget else None,
        "mobility_needs": notes_extracted.get("mobility_needs"),
        "interests": notes_extracted.get("interests") or [],
        "season_or_dates": req.month,
    }
    return plan_from_constraints(constraints, store, registry)


@app.get("/destinations")
def list_destinations():
    return registry.all()


# Serve the static frontend at the root.
FRONTEND_DIR = Path(__file__).parent.parent / "frontend"
if FRONTEND_DIR.exists():
    app.mount("/", StaticFiles(directory=str(FRONTEND_DIR), html=True), name="frontend")
