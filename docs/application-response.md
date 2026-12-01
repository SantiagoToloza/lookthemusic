# Application response

## Copy-ready answer (5 sentences)

I built Brand→Playlist RAG, a tool that turns a plain-language description of a business into a curated playlist with a data-backed reason for every track. It is meant for owners and managers of commercial spaces who curate music by hand or settle for generic playlists, and who need music that fits their space and that they can justify to their team. The first release ran a pure vector search over a Spotify-derived catalog, and when a café owner tested it by describing a daytime coffee shop, the playlist included a metal track, because similarity alone cannot enforce hard constraints like genre, tempo or energy. After that test, I made the model first extract what the place and its expected atmosphere imply (venue type, genres, BPM and energy ranges), used those as SQL filters, and let pgvector rank only the tracks that passed, so every justification cites real metadata. I also added a cached fallback so the tool stays usable when the model or quota fails, and consolidated the stack on PostgreSQL+pgvector and Gemini with Docker, tests and CI.

Repository: https://github.com/SantiagoToloza/brand-playlist-rag

## How the three deliverables map

| Deliverable | Where |
|---|---|
| Public code sample | https://github.com/SantiagoToloza/brand-playlist-rag |
| Product document | [PRODUCT.md](PRODUCT.md) |
| Five-sentence response | The section above |

## Contribution note

The public repository is a sanitized version of an MVP I designed and built. It includes the data pipeline, the embedding/indexing layer, hybrid retrieval, prompt design, the Streamlit UI, Docker packaging, tests and CI. The original private environment and credentials are not included.
