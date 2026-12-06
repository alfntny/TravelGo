# Travel Planner RAG

A RAG system that plans trips: name a destination and get a day-by-day
itinerary grounded in real travel-guide content, or pick "Surprise me" to
get destination suggestions first. A structured form (place, days,
budget, month, free-text notes) replaces a single free-text query box —
fields that have a clear shape (days, budget tier, month) are just form
fields; only genuinely free-form details (interests, mobility needs,
traveling with kids) go through the LLM-based extraction. Itineraries are
enriched with an external "popular spots" ranking and real historical
weather data for the stated month, not just whatever the guide text
happens to emphasize or the LLM assumes about a place's climate.

## Why this isn't just "PDF chat"

Generic RAG demos retrieve top-k chunks and stuff them in a prompt. This
one has to solve three harder problems:

1. **Constraint-aware retrieval, not pure similarity.** A destination is
   a *hard* metadata filter (Chroma `where` clause), never a soft
   semantic nudge — a query about Lisbon must never surface a Kyoto
   chunk no matter how similar the embeddings look.
2. **A corpus that grows itself.** 8 destinations are pre-seeded from
   hand-curated Wikivoyage content, but anything else gets fetched live
   from Wikivoyage's public API on first query and cached from then on —
   the system isn't limited to a fixed city list.
3. **Two distinct retrieval problems living in one pipeline**: "what to
   do in this specific place" (semantic search over Wikivoyage sections)
   and "which place fits these constraints" (LLM-based matching against
   destination tag summaries) are different questions needing different
   retrieval strategies, and the system has to route between them based
   on whether the user named a destination at all.

## Architecture

```
 Structured form: place, surprise_me, days, budget, month, notes
      |
      v
 [main.py]
   - place/days/budget/month go straight into constraints (no LLM
     needed for these -- they already have a clear shape)
   - notes (free text) -> [constraints.extract_from_notes] LLM call,
     scoped to just mobility_needs + interests
   - surprise_me (or no place) -> treated as a vague/discovery query
      |
      +---------------------------+
      |                           |
      v                           v
 Named destination           No destination named
      |                           |
      v                           v
 [corpus_manager.py]        [destination_matcher.py]
   ensure this destination    LLM matches constraints against each
   is indexed:                 known destination's tags blurb +
   - seed file (data/raw/)     real climate summary for the stated
     -> chunked & embedded     month [weather.py] -> 2-3 best-fit
   - OR unknown -> live fetch  destinations (climate grounds "warm"/
     from Wikivoyage API       "cold" in real data, not the LLM's own
     (wikivoyage_api.py),      assumptions about a place's reputation)
     chunk & embed on the           |
     fly (corpus grows)             v
      |                        For each suggested destination:
      v                        [opentripmap.py] -> popular spots
 [weather.py]                       |
   real historical climate          v
   for destination + month     Return suggestions + spots + climate
   (Open-Meteo, no key)        (user picks one -> loops back into
      |                         the named-destination path)
      v
 [opentripmap.py]
   popular/notable spots
   near destination coords
   (external popularity
   signal, independent of
   Wikivoyage's own prose)
      |
      v
 [vector_store.py]
   destination-filtered semantic retrieval (ingest.py chunks by
   Wikivoyage section: Understand/Get in/See/Eat/Stay safe/...)
   + forced inclusion of Stay safe / Get around regardless of
   semantic match, since those matter whether or not they were
   "asked about"
      |
      v
 [rag.py: generation]
   day-by-day itinerary, citing which Wikivoyage section backed
   each part, weaving in 2-3 popular spots + the real climate summary
      |
      v
 [main.py: FastAPI]  POST /plan
      |
      v
 [frontend/index.html]  renders itinerary or destination cards
```

## Why each design choice

- **A structured form instead of one free-text box, but only where
  structure actually helps.** Days, budget, and month have an obvious
  shape -- parsing them out of free text with an LLM call was adding
  latency and occasional misparses for no benefit. But genuinely
  free-form details (interests, mobility needs, traveling with kids)
  still go through the LLM (`extract_from_notes`), scoped tightly to
  just those two fields now that the rest is already structured.
- **Real weather data instead of hand-written or LLM-assumed climate.**
  Early on, destination matching for "somewhere warm in July" kept
  returning the same 1-2 destinations regardless of month, because the
  LLM was defaulting to stereotypes about which countries are "warm"
  rather than reasoning about that specific month. Hand-written climate
  blurbs were tried next, but that only covered the 8 seed destinations
  and had to be authored and kept accurate by hand. Open-Meteo's free
  historical-weather API (no key needed) solves both: any destination
  with coordinates -- seeded or live-fetched -- gets a real summary of
  what that month is actually like there, averaged over the last few
  years.
- **Section-level chunking, not character-count chunking.** A Wikivoyage
  article's own `## Stay safe` or `## Eat` section is already a coherent
  unit of advice. Splitting by character count would slice a safety
  warning in half at an arbitrary boundary; splitting by section keeps
  "is it safe at night" answerable from one clean chunk.
- **Destination as a hard filter, not a soft embedding bias.** Semantic
  similarity alone can't guarantee a Lisbon query won't retrieve a
  similar-sounding Kyoto sentence. Chroma's `where` metadata filter
  makes destination exclusion structural, not probabilistic.
- **Live Wikivoyage fetch instead of a fixed city list.** A demo that
  only "knows" 8 cities is a toy. Fetching on first query and caching
  afterward means the corpus genuinely grows to cover anything
  Wikivoyage has — the interesting engineering problem (parsing
  arbitrary wikitext into usable sections) gets solved once, generically.
- **OpenTripMap as a second, independent signal.** Wikivoyage prose
  reflects what an editor chose to write about, not necessarily what's
  most visited. OpenTripMap's `rate` field is a separate, external
  notability signal — the "fan favourite" layer isn't just "whatever the
  LLM pattern-matched as sounding important" in the retrieved text.
- **LLM-based destination matching over hand-rolled scoring rules.**
  With destinations described by free-text tag blurbs (budget, mobility,
  "best for"), a rules engine would need constant rule maintenance as
  the corpus grows. Handing the LLM the constraints + tag blurbs and
  asking for the best 2-3 matches scales without code changes.
- **Graceful degradation everywhere.** No `GEMINI_API_KEY`? Retrieval
  and destination matching fall back to simpler behavior instead of
  crashing (raw chunks instead of generated prose, first-N destinations
  instead of LLM-ranked ones). No `OPENTRIPMAP_API_KEY`? Popular spots
  are just omitted with a warning, itinerary generation still works.
  This was deliberately tested end-to-end with both keys absent.
- **Gemini over Anthropic/OpenAI for the LLM calls.** Gemini's free tier
  needs no billing card on file, just a Google account — one less piece
  of setup friction for a project meant to be run and shown, not just
  read. All three LLM call sites go through one wrapper (`llm_client.py`),
  so swapping providers/models later is a one-file change. Split across
  two models to stay within free-tier daily quotas: `gemini-3.6-flash`
  (full reasoning, used for itinerary generation and destination matching
  — both need to actually weigh constraints against each other, like a
  destination's climate against the traveler's stated month) and the much
  higher-quota `gemini-3.5-flash-lite` for the one cheap, structurally
  simple call (`extract_from_notes`, pulling mobility needs/interests out
  of free text).
- **Lazy-loaded embedding model + backgrounded startup indexing.**
  Instantiating `SentenceTransformer` (and importing `torch`/
  `transformers`, which it pulls in) takes several seconds. Doing that
  at import time, before `uvicorn` opens its port, meant the site was
  unreachable for a stretch right after starting the server. Both the
  import and the instantiation now happen lazily on first actual use,
  and the one-time startup indexing of the 8 seed destinations runs on a
  background thread — the server accepts connections immediately instead
  of blocking on model/corpus setup first.
- **Gemini calls retry on transient 503s.** Gemini's free tier
  occasionally returns a "high demand" 503 that has nothing to do with
  the request itself. `llm_client.generate()` retries up to 3 times with
  backoff before giving up, so a single flaky response doesn't fail the
  whole `/plan` call.

## Running it

**Windows (cmd):**

```bat
cd backend
pip install -r ..\requirements.txt
setx GEMINI_API_KEY "..."               :: free key, no card needed:
                                         :: https://aistudio.google.com/apikey
setx OPENTRIPMAP_API_KEY "..."          :: free key, no billing account:
                                         :: https://opentripmap.io/product
```

`setx` persists the variable for future terminal sessions, but not the
one it was run in — close and reopen the terminal once, then:

```bat
uvicorn main:app --reload --port 8000
```

**macOS/Linux:**

```bash
cd backend
pip install -r ../requirements.txt
export GEMINI_API_KEY=...
export OPENTRIPMAP_API_KEY=...
uvicorn main:app --reload --port 8000
```

Open http://localhost:8000. Try a named destination ("3 days in Kyoto
for temples and food") or a vague one ("somewhere cheap and warm for a
week in December").

## Deploying it

A `Dockerfile` is included — it bakes the sentence-transformers embedding
model into the image at build time (rather than downloading it on first
request), since `vector_store.py` sets `HF_HUB_OFFLINE=1` to skip a slow
Hugging Face version-check on every local reload, which would otherwise
make the very first request on a fresh deploy fail outright instead of
just being slow.

Simplest path: push this repo to GitHub, then on
[Render](https://render.com) → New → Web Service → connect the repo →
set Environment to "Docker" (it auto-detects the `Dockerfile`) → add
`GEMINI_API_KEY` and `OPENTRIPMAP_API_KEY` under the Environment tab.
Render's free tier spins the service down after ~15 min idle and
cold-starts slowly (torch + the embedding model aren't tiny) — fine for
demoing to people, just open the link yourself a minute before so it's
warm. Railway and Fly.io both also auto-detect the Dockerfile if you'd
rather use one of those instead.

The vector DB (`data/chroma_db/`) isn't committed or persisted across
deploys/restarts (see `.gitignore`/`.dockerignore`) — it self-heals by
re-indexing the 8 seed destinations from `data/raw/` on startup, and any
other destination re-indexes itself from Wikivoyage on first request.

## What was actually tested here vs. not

Tested end-to-end in this environment, with the embedding model and LLM
calls mocked (this sandbox's network policy blocks the real model
download and the Wikivoyage/OpenTripMap/Gemini APIs — see the "note"
comments in `wikivoyage_api.py` and `opentripmap.py`):
- Section-aware chunking on all 8 seed files
- Destination-filtered retrieval (confirmed a Kyoto query never returns
  Lisbon chunks, etc.)
- Direct section fetch (e.g. pulling "Stay safe" regardless of semantic
  match)
- Wikitext parsing logic (templates/links/refs stripped correctly) on a
  synthetic sample
- The full FastAPI `/plan` endpoint, both the named-destination and
  vague-query code paths, with mocked LLM responses standing in for the
  real Gemini calls
- Graceful degradation with both API keys absent

Not tested live: the real sentence-transformers model download, the real
Wikivoyage API fetch for a non-seeded destination, the real OpenTripMap
API, the real Open-Meteo historical-weather API, and the real Gemini
calls (the SDKs themselves import and construct correctly here,
confirmed, but a real network call needs a reachable API). These will
work on an unrestricted machine — try it on yours and send me whatever
breaks first.

## Where to take this next

- Re-rank retrieved chunks with a cross-encoder instead of raw vector
  distance.
- Cache OpenTripMap results to disk (same destination shouldn't re-fetch
  every query).
- Let the itinerary generation call out when a request conflicts with
  guide content (e.g. "I want nightlife" + Reykjavik's "clubs don't open
  till 1am" + a toddler in the mobility_needs field).
- Multi-destination trips (e.g. "Lisbon then Marrakesh, 10 days total").
- **Clickable suggestion cards.** Right now a vague/surprise-me query
  returns destination suggestion cards, but clicking one doesn't do
  anything — the user has to manually re-enter it as a named query to
  get the full itinerary. Wiring the card click to auto-fire that
  follow-up query is the next planned feature.
- **Cache Open-Meteo results to disk.** Currently cached in-process only
  (`weather.py`'s `_cache` dict), so it resets on every restart. Same
  destination + month shouldn't re-fetch 3 years of daily data every
  time the server comes back up.
