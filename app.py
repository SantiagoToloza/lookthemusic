"""
app.py — Brand→Playlist RAG: Streamlit UI + hybrid RAG pipeline.

Flow:
1. User describes a brand in natural language
2. Gemini LLM extracts structured parameters (genre, energy, tempo, valence)
3. SQL pre-filters the songs table
4. PGVector similarity search on the filtered subset
5. Gemini LLM generates final playlist with data-backed justifications

Uses Google Gemini (gemini-2.5-flash + gemini-embedding-001) via Google AI Studio.
"""
import os
import json
import pandas as pd
import streamlit as st
import psycopg2
from pgvector.psycopg2 import register_vector
from google import genai
from dotenv import load_dotenv

from core import (
    EMBEDDING_MODEL,
    LLM_MODEL,
    build_hybrid_conditions,
    extract_params,
    parse_json_response,
)


load_dotenv()

# ── Page config ────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Brand→Playlist RAG",
    page_icon="🎵",
    layout="wide",
)

# ── Database ───────────────────────────────────────────────────────────────
@st.cache_resource
def get_db():
    conn = psycopg2.connect(
        host=os.environ["PG_HOST"],
        port=os.environ.get("PG_PORT", "5432"),
        dbname=os.environ["PG_DATABASE"],
        user=os.environ["PG_USER"],
        password=os.environ["PG_PASSWORD"],
    )
    register_vector(conn)
    return conn


# ── Gemini Clients ─────────────────────────────────────────────────────────
@st.cache_resource
def get_gemini_client():
    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        st.error("GEMINI_API_KEY not set in .env")
        st.stop()
    return genai.Client(api_key=api_key)


# ── Embeddings ───────────────────────────────────────────────────────────────
def get_embedding(client: genai.Client, text: str) -> list[float]:
    result = client.models.embed_content(
        model=f"models/{EMBEDDING_MODEL}",
        contents=text,
    )
    return result.embeddings[0].values


# ── SQL + Vector Search ────────────────────────────────────────────────────
def hybrid_search(conn, params: dict, query_embedding: list[float], top_k: int = 10) -> list[dict]:
    """Hybrid search: SQL filter + pgvector similarity."""
    conditions, sql_params = build_hybrid_conditions(params)

    embedding_str = f"[{','.join(str(x) for x in query_embedding)}]"
    where_clause = " AND ".join(conditions) if conditions else "TRUE"

    query = f"""
        SELECT title, artist, genre, bpm, energy, valence,
               danceability, acousticness, decade, text_description,
               embedding <=> %(embedding)s::vector AS distance
        FROM songs
        WHERE {where_clause}
          AND embedding IS NOT NULL
        ORDER BY distance
        LIMIT %(limit)s
    """

    with conn.cursor() as cur:
        cur.execute(
            query,
            {**sql_params, "embedding": embedding_str, "limit": top_k},
        )
        rows = cur.fetchall()

    return [
        {
            "title": r[0],
            "artist": r[1],
            "genre": r[2],
            "bpm": r[3],
            "energy": r[4],
            "valence": r[5],
            "danceability": r[6],
            "acousticness": r[7],
            "decade": r[8],
            "text_description": r[9],
            "distance": float(r[10]),
        }
        for r in rows
    ]


# ── Playlist Generation ────────────────────────────────────────────────────
PLAYLIST_PROMPT = """You are a music curator for commercial spaces.

**Brand:** {brand_description}
**Extracted Parameters:** {params}

**Top {k} matching songs (from vector search):**
{songs_json}

For each song, provide:
- song and artist
- reason: a concrete, data-backed justification referencing the actual metadata (e.g., "BPM {{bpm}} and energy {{energy}} → ideal for a relaxed atmosphere")
- score: 1-10 based on fit with the brand

Return ONLY a JSON array:
[{{"song": "...", "artist": "...", "reason": "...", "score": N}}, ...]"""


def generate_playlist(client: genai.Client, brand_description: str, params: dict, results: list[dict]) -> list[dict]:
    """Generate final playlist with justifications via Gemini LLM."""
    # Prepare songs JSON with metadata
    songs_for_prompt = []
    for r in results:
        songs_for_prompt.append({
            "title": r["title"],
            "artist": r["artist"],
            "genre": r["genre"],
            "bpm": r["bpm"],
            "energy": r["energy"],
            "valence": r["valence"],
            "acousticness": r["acousticness"],
            "decade": r["decade"],
        })

    prompt = PLAYLIST_PROMPT.format(
        brand_description=brand_description,
        params=json.dumps(params, indent=2),
        k=len(results),
        songs_json=json.dumps(songs_for_prompt, indent=2),
    )

    response = client.models.generate_content(
        model=LLM_MODEL,
        contents=prompt,
        config={"temperature": 0.7},
    )

    return parse_json_response(response.text)


# ── Cached fallback results ────────────────────────────────────────────────
FALLBACK_RESULTS = {
    "cafetería tranquila": [
        {"song": "Take Five", "artist": "Dave Brubeck", "reason": "BPM 85 y energy 0.3 → ritmo pausado ideal para café. Jazz clásico con saxo suave.", "score": 9},
        {"song": "What a Wonderful World", "artist": "Louis Armstrong", "reason": "BPM 72 y valence 0.8 → nostalgia positiva. Voz cálida y arreglos orquestales suaves.", "score": 9},
    ],
    "tienda joven y moderna": [
        {"song": "Blinding Lights", "artist": "The Weeknd", "reason": "BPM 171 y energy 0.8 → ritmo enérgico y moderno. Synthwave con gancho pop.", "score": 8},
        {"song": "Levitating", "artist": "Dua Lipa", "reason": "BPM 103 y danceability 0.9 → bailable y fresco. Pop disco contemporáneo.", "score": 9},
    ],
    "hotel boutique elegante": [
        {"song": "Fly Me to the Moon", "artist": "Frank Sinatra", "reason": "BPM 120 y valence 0.6 → estándar atemporal con clase. Ideal para lobby sofisticado.", "score": 9},
        {"song": "The Girl from Ipanema", "artist": "Stan Getz & João Gilberto", "reason": "BPM 130 y acousticness 0.7 → bossa nova acústica, elegante y despreocupada.", "score": 9},
    ],
}


# ── UI ──────────────────────────────────────────────────────────────────────
def main():
    st.title("🎵 Brand→Playlist RAG")
    st.markdown(
        "Describí tu marca en lenguaje natural → el sistema te arma una playlist "
        "curada con justificación por canción, usando **RAG híbrido** "
        "(filtros SQL + búsqueda vectorial en PostgreSQL + pgvector + Gemini)."
    )

    # Input
    brand_description = st.text_area(
        "Describí tu marca",
        placeholder="Ej: cafetería moderna y minimalista en Palermo, público 25-40, ambiente relajado...",
        height=100,
    )

    col1, col2 = st.columns([1, 3])
    with col1:
        generate = st.button("🎧 Generar Playlist", type="primary", use_container_width=True)

    if generate and brand_description:
        with st.spinner("🔍 Extrayendo parámetros musicales..."):
            try:
                gemini_client = get_gemini_client()
                conn = get_db()

                # Step 1: Extract structured params
                params = extract_params(gemini_client, brand_description)
                st.subheader("📊 Parámetros extraídos")
                st.json(params)

                # Step 2: Embed the brand description
                query_embedding = get_embedding(gemini_client, brand_description)

                # Step 3: Hybrid search
                with st.spinner("🎵 Buscando canciones (SQL + vector search)..."):
                    results = hybrid_search(conn, params, query_embedding, top_k=10)

                if not results:
                    st.warning("No se encontraron canciones con esos filtros. Probá una descripción más amplia.")
                    return

                st.subheader(f"🔍 Top {len(results)} canciones recuperadas")
                df_results = pd.DataFrame([
                    {
                        "Canción": r["title"],
                        "Artista": r["artist"],
                        "Género": r["genre"],
                        "BPM": r["bpm"],
                        "Energy": r["energy"],
                        "Valence": r["valence"],
                        "Distancia": f"{r['distance']:.3f}",
                    }
                    for r in results
                ])
                st.dataframe(df_results, use_container_width=True, hide_index=True)

                # Step 4: Generate playlist
                with st.spinner("🤖 Generando playlist con justificaciones..."):
                    playlist = generate_playlist(gemini_client, brand_description, params, results)

                st.subheader("🎧 Playlist Final")
                for i, track in enumerate(playlist, 1):
                    with st.container():
                        score_color = (
                            "green" if track.get("score", 0) >= 8
                            else "orange" if track.get("score", 0) >= 5
                            else "red"
                        )
                        st.markdown(
                            f"**{i}. {track.get('song', '?')}** — *{track.get('artist', '?')}*  "
                            f":{score_color}[Score: {track.get('score', '?')}/10]"
                        )
                        st.caption(track.get("reason", "Sin justificación disponible."))
                        st.divider()

            except Exception as e:
                st.error(f"Error: {e}")
                # Fallback
                st.info("Intentando fallback cacheado...")
                for key, cached in FALLBACK_RESULTS.items():
                    if key.lower() in brand_description.lower():
                        st.subheader(f"📦 Resultados cacheados (fallback)")
                        for i, track in enumerate(cached, 1):
                            st.markdown(
                                f"**{i}. {track['song']}** — *{track['artist']}*  "
                                f":green[Score: {track['score']}/10]"
                            )
                            st.caption(track["reason"])
                        break
                else:
                    st.warning("No hay fallback cacheado para esta query.")

    elif generate and not brand_description:
        st.warning("Describí tu marca primero.")


if __name__ == "__main__":
    main()
