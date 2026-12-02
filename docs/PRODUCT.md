# LookTheMusic — Product Requirements

| | |
|---|---|
| Author | Santiago Toloza |
| Status | MVP / public sanitized version |
| Product | LookTheMusic |
| Code | https://github.com/SantiagoToloza/lookthemusic |

## 1. Problem

Commercial spaces (coffee shops, hotels, retail, gyms, showrooms) need music that matches their brand. The current options are manual curation, a generic playlist, or a music agency. Manual curation is slow and subjective; generic playlists rarely match the space; agencies are expensive and hard to iterate with.

The product explores a narrower question: can a language model turn a brand description into a playlist that is both relevant and explainable, using a curated catalog as the source of truth?

## 2. Users and jobs

| User | Job to be done |
|---|---|
| Brand or store manager | Describe the atmosphere and get a playlist without knowing music metadata |
| Music curator | Start from a defensible draft instead of a blank page |
| Agency or platform operator | Generate a first proposal quickly, then refine it manually |

Primary job: *"Describe my brand in plain language and give me a playlist I can justify to my team."*

## 3. Goals and non-goals

### Goals

- Convert a free-text brand description into a ranked playlist.
- Ground every recommendation in catalog metadata (BPM, energy, valence, genre, acousticness, decade).
- Keep retrieval explainable: hard filters first, vector ranking second.
- Stay usable when the LLM provider fails (cached fallback).
- Ship a reproducible local setup with tests and CI.

### Non-goals (for this MVP)

- Audio playback or Spotify integration.
- Multi-tenant accounts, billing or permissions.
- A full evaluation platform.
- Autonomous multi-step tool calling (roadmap, not v1).

## 4. User stories

1. As a store manager, I describe my space in one paragraph and receive a playlist with a reason per track.
2. As a curator, I see the extracted parameters so I can understand why the system chose a direction.
3. As an operator, I can run the whole stack locally with one database and one API key.
4. As a reviewer, I can run the unit tests without a database or a live model.

### Main user flow

1. The user writes a brand description and clicks **Generate playlist**.
2. The system extracts musical parameters and shows them as JSON.
3. The system embeds the description, applies the SQL filters and ranks the remaining tracks by vector distance.
4. The UI shows the top candidates with their metadata and distance.
5. The model builds the final playlist; each track shows a score and a justification.

Alternate paths:

- **Empty description:** the UI asks the user to describe the brand first; no model call is made.
- **No tracks match the filters:** the UI suggests a broader description and stops before generation.
- **Model, quota or database failure:** the UI shows the error and tries the cached fallback.

## 5. Functional requirements

| ID | Requirement |
|---|---|
| FR1 | Accept a free-text brand description. |
| FR2 | Extract structured parameters: genres, energy, BPM, valence, acousticness, danceability, decades. |
| FR3 | Pre-filter the catalog with SQL using the extracted parameters. |
| FR4 | Rank the filtered subset with pgvector cosine similarity. |
| FR5 | Return the top 10 tracks with title, artist, genre, BPM, energy, valence and distance. |
| FR6 | Generate a final playlist with a score (1–10) and a metadata-grounded justification per track. |
| FR7 | Show the extracted parameters and the retrieved candidates before the final playlist. |
| FR8 | Fall back to a cached result set when the model or quota fails. |

### Acceptance criteria

| ID | Given / When / Then | Verified by |
|---|---|---|
| FR1 | Given an empty input, when the user clicks Generate, then a warning is shown and no model call is made. | Manual |
| FR2 | Given a model response wrapped in Markdown fences, when parameters are extracted, then the JSON is parsed into a dict that includes the brand description in the prompt. | Unit test |
| FR2 | Given a response that is not valid JSON, when parameters are extracted, then an error is raised instead of returning partial data. | Unit test |
| FR3 | Given genres, ranges and decades, when SQL conditions are built, then each filter becomes a named parameter and no user value is concatenated into SQL. | Unit test |
| FR3 | Given a filter value of `0`, when SQL conditions are built, then the filter is applied, not treated as missing. | Unit test |
| FR3 | Given no extracted filters, when SQL conditions are built, then no WHERE fragments are produced and the search runs over the full catalog. | Unit test |
| FR4–FR5 | Given an indexed catalog, when a search runs, then at most 10 tracks are returned, ordered by ascending cosine distance, each with title, artist, genre, BPM, energy, valence and distance. | Manual |
| FR5 | Given filters that match no rows, when a search runs, then the UI asks for a broader description and skips generation. | Manual |
| FR6 | Given retrieved candidates, when the playlist is generated, then every track has a score from 1 to 10 and a justification that cites metadata from its row. | Manual review (evaluation harness planned) |
| FR7 | Given a successful request, when results render, then extracted parameters and candidates appear before the final playlist. | Manual |
| FR8 | Given a model or quota failure and a description that contains a cached key, when the request fails, then the cached playlist is shown. | Manual |
| FR8 | Given a failure and no matching cached key, when the request fails, then the UI shows an explicit "no cached fallback" message instead of an empty screen. | Manual |

## 6. Non-functional requirements

- **Latency:** interactive demo target under ~10 seconds per request on the 200-track subset.
- **Cost:** one embedding call plus two generation calls per request; indexing uses a local cache to avoid re-embedding.
- **Reliability:** a failed generation must not leave the UI empty.
- **Security:** secrets only through environment variables; `.env` never committed.
- **Portability:** local PostgreSQL + pgvector; Docker Compose for reproducibility.

## 7. Architecture

The system is a modular monolith: one Streamlit app runs the request pipeline. Pure logic (prompt parsing, SQL condition building, text descriptions) lives in `core.py` and is unit-tested without a database or a live model; `app.py` owns the I/O.

```mermaid
sequenceDiagram
    actor U as User
    participant UI as Streamlit UI
    participant C as core.py
    participant LLM as Gemini
    participant DB as PostgreSQL + pgvector

    U->>UI: Business description
    UI->>LLM: Extract parameters, temperature 0.1
    LLM-->>UI: JSON with genres, BPM, energy, valence, decades
    UI->>C: build_hybrid_conditions(params)
    C-->>UI: SQL WHERE fragments + named params
    UI->>LLM: Embed description
    LLM-->>UI: 3072-dim vector
    UI->>DB: Filter by params, order by cosine distance, limit 10
    DB-->>UI: Candidate tracks + metadata
    UI->>LLM: Candidates + params, temperature 0.7
    LLM-->>UI: Playlist with score and reason per track
    UI-->>U: Parameters, candidates, final playlist
    Note over UI: On a model, quota or DB error, show cached fallback results
```

### Data model

`songs`:

| Column | Type |
|---|---|
| `id` | serial |
| `title`, `artist`, `genre` | text |
| `bpm`, `energy`, `valence`, `danceability`, `acousticness` | float |
| `decade` | int |
| `text_description` | text |
| `embedding` | `vector(3072)` |
| `indexed_at` | timestamp |

### Retrieval design

1. **Parameter extraction.** A low-temperature prompt returns a JSON object with optional filters.
2. **SQL pre-filter.** Genres, ranges and decades become named SQL parameters. Zero is treated as a real value, not as "missing".
3. **Vector ranking.** The remaining rows are ordered by cosine distance to the brand embedding.
4. **Generation.** The top candidates and the extracted parameters go back to the model, which returns a playlist with a reason and a score.

## 8. Evaluation plan

The MVP does not ship a formal evaluation harness. The next iteration should measure:

- **Retrieval recall@10:** does the candidate set contain tracks a human curator would accept?
- **Grounded-justification rate:** share of reasons that reference metadata actually present in the row.
- **Human acceptance:** percentage of tracks kept in a curated final playlist.
- **Latency and cost:** p95 request time, token usage and fallback rate.

A small golden set of 20–30 brand descriptions, each with 5–10 human-approved tracks, is enough to start.

## 9. Success metrics

| Metric | Target for MVP |
|---|---|
| Time to first playlist | < 10 s |
| Tracks accepted by a human curator | > 60% |
| Requests ending in an error | < 5% |
| Grounded justifications | > 90% |

## 10. Post-v1 changes

The first release used a pure vector search over a ChromaDB collection, with OpenAI embeddings and a DeepSeek generation model. After the first release:

1. **Hybrid retrieval.** Pure vector search returned plausible but noisy neighbours. In a test with a café owner, a description of a daytime coffee shop produced a playlist that included a metal track. The pipeline now extracts deterministic parameters first, applies SQL filters, and uses pgvector only to rank the surviving rows.
2. **Provider consolidation.** The stack moved to PostgreSQL + pgvector and Gemini for both embeddings and generation, reducing the number of providers and making the index persistent.
3. **Failure handling.** A cached fallback keeps the demo usable when the model or quota fails.
4. **Deployment.** Docker packaging and a deployment configuration replaced the ad-hoc local run.
5. **Demo cap.** The public version indexes 200 tracks to stay within the free embedding quota.

## 11. Risks and mitigations

| Risk | Mitigation |
|---|---|
| The model returns invalid JSON | Fence cleanup and strict parsing; fallback result set |
| Hallucinated justifications | Prompt receives only retrieved metadata; reasons must reference it |
| Free-tier quota exhaustion | Local embedding cache, batch inserts, demo cap, fallback |
| Generic or repetitive playlists | Genre balancing in the dataset, deterministic filters, diversity review next |
| Secrets in the repo | `.env` ignored, `.env.example` sanitized, secret scan before publishing |

## 12. Open questions

- Should the product optimize for "safe background music" or for a distinctive brand identity?
- How much curation should the user do: accept/reject tracks, or edit parameters directly?
- Is a tool-calling agent worth the latency for requests like "more acoustic, but keep the BPM"?
- Which evaluation signal is most trustworthy: human acceptance or downstream business metrics?
