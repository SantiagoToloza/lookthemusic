# Application response

## Copy-ready answer (5 sentences)

I built Brand→Playlist RAG, a tool that turns a plain-language brand description into a curated playlist with a data-backed reason for every track. Commercial spaces were curating music by hand or relying on generic playlists, which was slow and rarely matched the brand. The first release embedded the brand text and ran a pure vector search over a Spotify catalog. After v1, I changed retrieval to a hybrid flow: Gemini extracts structured musical parameters, SQL pre-filters the catalog, and pgvector ranks the remaining tracks, with a cached fallback when the model or quota fails. I also moved the stack from ChromaDB/OpenAI/DeepSeek to PostgreSQL+pgvector and Gemini, containerized it with Docker, and published the sanitized code at https://github.com/SantiagoToloza/brand-playlist-rag.

## How the three deliverables map

| Deliverable | Where |
|---|---|
| Public code sample | https://github.com/SantiagoToloza/brand-playlist-rag |
| Product document | [PRODUCT.md](PRODUCT.md) |
| Five-sentence response | The section above |

## Contribution note

The public repository is a sanitized version of an MVP I designed and built. It includes the data pipeline, the embedding/indexing layer, hybrid retrieval, prompt design, the Streamlit UI, Docker packaging, tests and CI. The original private environment and credentials are not included.
