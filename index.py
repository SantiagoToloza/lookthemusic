"""
index.py — Generate Gemini embeddings (3072-dim) + insert into PostgreSQL+pgvector.
Uses batch processing with rate limiting to avoid Gemini free-tier quota.
"""
import os
import json
import time
import pandas as pd
from google import genai
from pgvector.psycopg2 import register_vector
import psycopg2
from dotenv import load_dotenv


load_dotenv()

CACHE_FILE = "embedding_cache_gemini.json"
EMBEDDING_MODEL = "gemini-embedding-001"
EMBEDDING_DIMS = 3072
BATCH_SIZE = 50
RATE_LIMIT_DELAY = 1.2  # ~50 req/min stays under free tier 100/min


def get_db_connection():
    conn = psycopg2.connect(
        host=os.environ["PG_HOST"],
        port=os.environ.get("PG_PORT", "5432"),
        dbname=os.environ["PG_DATABASE"],
        user=os.environ["PG_USER"],
        password=os.environ["PG_PASSWORD"],
    )
    register_vector(conn)
    return conn


def load_cache() -> dict:
    if os.path.exists(CACHE_FILE):
        with open(CACHE_FILE) as f:
            return json.load(f)
    return {}


def save_cache(cache: dict) -> None:
    with open(CACHE_FILE, "w") as f:
        json.dump(cache, f)


def get_embeddings_batch(client: genai.Client, texts: list[str]) -> list[list[float]]:
    """Get embeddings for multiple texts in one batch call."""
    max_retries = 3
    for attempt in range(max_retries):
        try:
            result = client.models.embed_content(
                model=f"models/{EMBEDDING_MODEL}",
                contents=texts,
            )
            return [emb.values for emb in result.embeddings]
        except Exception as e:
            if "RESOURCE_EXHAUSTED" in str(e) or "quota" in str(e).lower():
                wait = 60 + (attempt * 30)
                print(f"   ⏳ Rate limit, waiting {wait}s...")
                time.sleep(wait)
            else:
                raise
    raise RuntimeError("Max retries exceeded for embeddings batch")


def get_embedding_single(client: genai.Client, text: str) -> list[float]:
    """Get one embedding."""
    return get_embeddings_batch(client, [text])[0]


def ensure_table(conn) -> None:
    with conn.cursor() as cur:
        cur.execute("CREATE EXTENSION IF NOT EXISTS vector")
        cur.execute(f"""
            CREATE TABLE IF NOT EXISTS songs (
                id SERIAL PRIMARY KEY,
                title TEXT,
                artist TEXT,
                genre TEXT,
                bpm FLOAT,
                energy FLOAT,
                valence FLOAT,
                danceability FLOAT,
                acousticness FLOAT,
                decade INT,
                text_description TEXT,
                embedding vector({EMBEDDING_DIMS}),
                indexed_at TIMESTAMP DEFAULT NOW()
            )
        """)
    conn.commit()


def insert_batch(conn, batch: list[dict]) -> int:
    with conn.cursor() as cur:
        count = 0
        for song in batch:
            embedding_str = f"[{','.join(str(x) for x in song['embedding'])}]"
            cur.execute(
                """
                INSERT INTO songs
                    (title, artist, genre, bpm, energy, valence,
                     danceability, acousticness, decade, text_description, embedding)
                VALUES
                    (%(title)s, %(artist)s, %(genre)s, %(bpm)s, %(energy)s, %(valence)s,
                     %(danceability)s, %(acousticness)s, %(decade)s, %(text_description)s,
                     %(embedding)s::vector)
                ON CONFLICT DO NOTHING
                """,
                {
                    "title": song["title"],
                    "artist": song["artist"],
                    "genre": song.get("genre", ""),
                    "bpm": float(song["bpm"]) if pd.notna(song.get("bpm")) else None,
                    "energy": float(song["energy"]) if pd.notna(song.get("energy")) else None,
                    "valence": float(song["valence"]) if pd.notna(song.get("valence")) else None,
                    "danceability": float(song["danceability"]) if pd.notna(song.get("danceability")) else None,
                    "acousticness": float(song["acousticness"]) if pd.notna(song.get("acousticness")) else None,
                    "decade": int(song["decade"]) if pd.notna(song.get("decade")) else None,
                    "text_description": song.get("text_description", ""),
                    "embedding": embedding_str,
                },
            )
            count += 1
    conn.commit()
    return count


def main():
    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        print("❌ GEMINI_API_KEY not set in .env")
        return
    client = genai.Client(api_key=api_key)

    print("🔌 Connecting to PostgreSQL...")
    conn = get_db_connection()
    ensure_table(conn)

    print("📖 Reading songs_2k.csv...")
    df = pd.read_csv("songs_2k.csv")
    df = df.head(200)  # Demo cap to stay within the free Gemini quota
    total = len(df)
    print(f"   {total} tracks loaded (200-track demo subset)")

    cache = load_cache()
    print(f"   {len(cache)} embeddings cached")

    with conn.cursor() as cur:
        cur.execute("SELECT COUNT(*) FROM songs")
        db_count = cur.fetchone()[0]
    print(f"   {db_count} songs already in database")

    indexed = 0
    skipped = 0
    batch = []

    for i, (_, row) in enumerate(df.iterrows()):
        cache_key = f"{row['artist']}|{row['title']}"

        if cache_key in cache:
            embedding = cache[cache_key]
            skipped += 1
        else:
            embedding = get_embedding_single(client, str(row["text_description"]))
            cache[cache_key] = embedding
            time.sleep(RATE_LIMIT_DELAY)
            if len(cache) % 20 == 0:
                save_cache(cache)

        song = {
            "title": row["title"],
            "artist": row["artist"],
            "genre": row.get("genre", ""),
            "bpm": row.get("bpm"),
            "energy": row.get("energy"),
            "valence": row.get("valence"),
            "danceability": row.get("danceability"),
            "acousticness": row.get("acousticness"),
            "decade": row.get("decade"),
            "text_description": row.get("text_description", ""),
            "embedding": embedding,
        }
        batch.append(song)

        if len(batch) >= BATCH_SIZE or i == total - 1:
            n = insert_batch(conn, batch)
            indexed += n
            batch = []
            print(f"   Progress: {i + 1}/{total} ({indexed} inserted, {skipped} cached)")

    save_cache(cache)

    with conn.cursor() as cur:
        cur.execute("SELECT COUNT(*) FROM songs")
        total_in_db = cur.fetchone()[0]

    conn.close()
    print(f"\n✅ Done! {total_in_db} songs in database")
    print(f"   Newly indexed: {indexed}")
    print(f"   From cache: {skipped}")


if __name__ == "__main__":
    main()
