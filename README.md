# LookTheMusic

Turn a plain-language brand description into a curated playlist, with a data-backed reason for every track.

> Example: *"Minimalist coffee shop in Palermo, audience 25–40, relaxed atmosphere"* → a playlist with BPM, energy, mood and acousticness justifications.

This is a sanitized public version of an MVP originally built as a music-tech product exploration. No client data, credentials or private datasets are included.

---

## The problem

Commercial spaces need music that matches their brand. Today that is usually solved by hand, by a generic playlist, or by a curator's taste. There is no fast way to say "this is the atmosphere I want" and get a selection that can be defended.

## What it does

1. The user describes a brand in natural language.
2. **Gemini extracts structured musical parameters**: genres, energy, BPM, valence, acousticness, danceability and decades.
3. Those parameters **pre-filter the catalog with SQL**.
4. On the filtered subset, **pgvector** ranks tracks by cosine similarity to the brand description.
5. **Gemini generates the final playlist**, with a score and a justification grounded in the actual track metadata.
6. If the model call fails or the quota is exhausted, a **cached fallback** keeps the demo usable.

```mermaid
flowchart TD
    subgraph offline["Offline: build the catalog"]
        K["Kaggle Spotify dataset"] --> D["data.py<br/>clean + text description"]
        D --> CSV["songs_2k.csv"]
        CSV --> I["index.py<br/>Gemini embeddings + local cache"]
        I --> PG[("PostgreSQL + pgvector<br/>songs table")]
    end

    subgraph online["Online: one request"]
        U["Streamlit UI<br/>business description"] --> X["Gemini: extract parameters<br/>genres, BPM, energy, valence, decades"]
        X --> F["core.build_hybrid_conditions<br/>SQL WHERE with named params"]
        U --> E["Gemini: embed description"]
        F --> S["Hybrid search<br/>SQL filter, then cosine distance, top 10"]
        E --> S
        S --> G["Gemini: playlist<br/>score + metadata-grounded reason"]
        G --> R["Streamlit UI<br/>parameters, candidates, playlist"]
        U -. "model, quota or DB error" .-> FB["Cached fallback results"]
    end

    PG --> S
```

## Stack

| Layer | Technology |
|---|---|
| UI | Streamlit |
| LLM | Google Gemini (`gemini-2.5-flash`) |
| Embeddings | `gemini-embedding-001` (3072 dimensions) |
| Vector store | PostgreSQL 18 + pgvector |
| Data | [Ultimate Spotify Tracks DB](https://www.kaggle.com/datasets/zaheenhamidani/ultimate-spotify-tracks-db) from Kaggle |
| Packaging | Docker / Docker Compose |

## Repository layout

```
.
├── app.py              # Streamlit UI + retrieval + generation pipeline
├── core.py             # Pure logic: prompt building, JSON parsing, SQL conditions, text descriptions
├── data.py             # Download, clean and sample the Kaggle dataset
├── index.py            # Embed tracks and insert them into PostgreSQL + pgvector
├── tests/test_core.py  # Unit tests for the pure logic (no DB, no network)
├── docs/PRODUCT.md     # Product requirements and design decisions
├── docs/application-response.md
├── Dockerfile
├── docker-compose.yml
└── .github/workflows/ci.yml
```

## Quickstart

### 1. Configure

```bash
cp .env.example .env
# Edit .env with your PostgreSQL and Gemini credentials
```

### 2. Install

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 3. Start PostgreSQL + pgvector

```bash
docker compose up -d db
```

### 4. Build the catalog and index it

```bash
python data.py    # downloads the Kaggle dataset and writes songs_2k.csv
python index.py   # embeds the tracks and inserts them into pgvector
```

`index.py` ships with a 200-track demo cap (`df.head(200)`) to keep the free Gemini quota manageable. Remove that line to index the full sample.

### 5. Run the app

```bash
streamlit run app.py
```

Open `http://localhost:8501`.

### Docker

The container runs the UI. Indexing reads `songs_2k.csv` from the project directory, so run the data and index steps on the host against the Docker database, then start the app container:

```bash
docker compose up -d db
python data.py
python index.py      # .env must point PG_HOST to localhost here
docker compose up app
```

## Configuration

| Variable | Required | Purpose |
|---|---|---|
| `PG_HOST`, `PG_PORT`, `PG_DATABASE`, `PG_USER`, `PG_PASSWORD` | Yes | PostgreSQL + pgvector connection |
| `GEMINI_API_KEY` | Yes | Embeddings and generation |
| `KAGGLE_USERNAME`, `KAGGLE_KEY` | Only for `data.py` | Kaggle dataset download |

`.env` is git-ignored. Never commit real credentials.

## Design decisions

- **Hybrid retrieval instead of pure vector search.** A pure embedding query over a music catalog returns plausible but noisy neighbours. Extracting deterministic filters first makes the result predictable and explainable, and the vector step only ranks what already satisfies the hard constraints.
- **Grounded justifications.** The generation prompt receives the retrieved metadata and asks for a reason that references it. This makes hallucinations easier to spot and gives the user something to evaluate.
- **Pure core module.** `core.py` has no Streamlit, database or SDK imports, so the parsing and SQL rules are testable in milliseconds.
- **Fallback before failure.** The demo keeps a small cached result set for common brand descriptions, so a quota or network error does not leave the UI empty.

## Testing

```bash
pip install -r requirements-dev.txt
ruff check core.py tests
pytest -q
```

The test suite covers:

- Markdown-fence cleanup and JSON parsing.
- SQL condition building, including zero-valued filters and empty input.
- Track text-description generation with complete and missing metadata.
- Parameter extraction with a fake Gemini client.

CI runs the same commands on every push and pull request.

## My contributions

I designed and built this MVP end to end:

- Product definition, user flow and success criteria.
- Data pipeline: Kaggle download, cleaning, balanced genre sampling and text descriptions for embedding.
- Embedding and indexing pipeline against PostgreSQL + pgvector.
- Hybrid retrieval: structured parameter extraction, SQL pre-filtering and vector ranking.
- Prompt design for grounded playlist justifications.
- Streamlit UI, Docker packaging and deployment configuration.
- Test suite, CI and the sanitization work for this public version.

## Limitations

- `index.py` caps indexing at 200 tracks by default; the full catalog needs a larger indexing run.
- No audio previews (requires the Spotify API).
- No evaluation harness yet; the next step is a golden set of brand descriptions with human acceptance scores.
- The pipeline is a chain of LLM calls, not a tool-calling agent. The roadmap is to expose `search_songs`, `filter_songs` and `create_playlist` as tools.

## Roadmap

- Tool-calling agent for multi-step requests ("find something like this but more acoustic").
- Evaluation set and retrieval metrics (recall@10, grounded-justification rate, human acceptance).
- Provider abstraction so the LLM/embedding layer can run on Azure OpenAI or Azure AI Foundry.
- BPM/energy sliders, audio previews and playlist export.
- Observability: latency, token usage, quota errors and fallback rate.

## License

MIT. See [LICENSE](LICENSE).

The dataset is external and subject to its own Kaggle terms. It is not redistributed in this repository.
