"""
data.py — Step 1: Download Kaggle dataset and prepare 2000 songs.

Downloads the Ultimate Spotify Tracks DB from Kaggle, samples a balanced
subset of 2000 tracks across genres, cleans metadata, generates text
descriptions for embedding, and exports to songs_2k.csv.
"""
import os
import pandas as pd
import kagglehub

from core import create_text_description


# ── Constants ──────────────────────────────────────────────────────────────
KAGGLE_DATASET = "zaheenhamidani/ultimate-spotify-tracks-db"
SAMPLE_SIZE = 2000
OUTPUT_CSV = "songs_2k.csv"

# Columns to keep from the original dataset
KEEP_COLUMNS = [
    "track_name", "artist_name", "genre", "danceability",
    "energy", "valence", "tempo", "acousticness",
    "popularity", "decade"
]

# Genre groups for balanced sampling (map raw genres to canonical groups)
GENRE_GROUPS = {
    "pop": ["pop", "dance pop", "electropop", "synth-pop", "indie pop", "art pop"],
    "rock": ["rock", "classic rock", "alternative rock", "hard rock", "indie rock", "soft rock"],
    "electronic": ["electronic", "edm", "house", "techno", "trance", "dubstep"],
    "hiphop": ["hip hop", "rap", "trap", "gangster rap"],
    "rnb": ["r&b", "soul", "contemporary r&b", "neo soul"],
    "latin": ["latin", "reggaeton", "salsa", "bachata", "latin pop"],
    "jazz": ["jazz", "bebop", "smooth jazz", "fusion"],
    "ambient": ["ambient", "chill", "downtempo", "lo-fi"],
    "acoustic": ["acoustic", "folk", "singer-songwriter", "country"],
    "world": ["world", "afrobeat", "reggae", "k-pop", "j-pop"],
}

EXPECTED_COLUMNS_RENAMED = [
    "title", "artist", "genre", "danceability",
    "energy", "valence", "bpm", "acousticness",
    "popularity", "decade"
]


def download_dataset() -> pd.DataFrame:
    """Download the Kaggle dataset and return as DataFrame."""
    path = kagglehub.dataset_download(KAGGLE_DATASET)
    csv_file = os.path.join(path, "SpotifyFeatures.csv")
    df = pd.read_csv(csv_file)
    return df


def clean_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Select relevant columns, rename, normalize genres, drop nulls."""
    # Map original column names to our standard names
    col_map = {
        "track_name": "title",
        "artist_name": "artist",
    }
    df = df.rename(columns=col_map)

    # Keep only columns we need
    available = [c for c in KEEP_COLUMNS if c in df.columns or c in col_map.values()]
    df = df[[c for c in df.columns if c in KEEP_COLUMNS or c in col_map.values() or c in EXPECTED_COLUMNS_RENAMED]]
    # Ensure all expected columns exist — use what's available
    final_cols = []
    for ec in EXPECTED_COLUMNS_RENAMED:
        if ec in df.columns:
            final_cols.append(ec)

    df = df[final_cols]

    # Drop rows with missing critical fields
    df = df.dropna(subset=["title", "artist", "genre"])

    # Normalize genre to lowercase
    df["genre"] = df["genre"].str.lower().str.strip()

    # Fill numeric nulls with median
    numeric_cols = df.select_dtypes(include=["float64", "int64"]).columns
    for col in numeric_cols:
        df[col] = df[col].fillna(df[col].median())

    return df


def map_genre_to_group(genre: str) -> str:
    """Map a specific genre to its canonical group."""
    genre_lower = genre.lower().strip()
    for group, keywords in GENRE_GROUPS.items():
        if genre_lower in keywords:
            return group
    return "other"


def balanced_sample(df: pd.DataFrame, n: int = SAMPLE_SIZE) -> pd.DataFrame:
    """Sample n tracks balanced across genre groups."""
    df = df.copy()
    df["genre_group"] = df["genre"].apply(map_genre_to_group)

    # Remove "other" if we have enough data from known groups
    known = df[df["genre_group"] != "other"]
    if len(known) >= n:
        df = known

    # Sample proportionally from each group
    groups = df["genre_group"].value_counts()
    samples_per_group = {}
    remaining = n

    for group in groups.index:
        count = min(int(n * groups[group] / len(df)), len(df[df["genre_group"] == group]))
        count = max(count, 10)  # At least 10 per group
        samples_per_group[group] = count
        remaining -= count

    collected = []
    for group, count in samples_per_group.items():
        group_df = df[df["genre_group"] == group].sample(
            n=min(count, len(df[df["genre_group"] == group])),
            random_state=42
        )
        collected.append(group_df)

    result = pd.concat(collected, ignore_index=True)

    # If we have fewer than n, pad with random samples
    if len(result) < n:
        extra = df[~df.index.isin(result.index)].sample(
            n=n - len(result), random_state=42
        )
        result = pd.concat([result, extra], ignore_index=True)

    # If we have more than n (due to mins), trim
    if len(result) > n:
        result = result.sample(n=n, random_state=42)

    # Drop the temporary group column
    result = result.drop(columns=["genre_group"], errors="ignore")
    return result.reset_index(drop=True)


def main():
    print(f"📥 Downloading dataset: {KAGGLE_DATASET}")
    df = download_dataset()
    print(f"   Raw rows: {len(df):,}")

    print("🧹 Cleaning and normalizing...")
    df = clean_dataframe(df)
    print(f"   Clean rows: {len(df):,}")

    print(f"🎲 Sampling {SAMPLE_SIZE} tracks (balanced by genre)...")
    df = balanced_sample(df, SAMPLE_SIZE)
    print(f"   Sampled: {len(df)}")

    print("📝 Generating text descriptions...")
    df["text_description"] = df.apply(create_text_description, axis=1)

    print(f"💾 Saving to {OUTPUT_CSV}...")
    df.to_csv(OUTPUT_CSV, index=False)
    print(f"✅ Done! {len(df)} tracks saved to {OUTPUT_CSV}")

    # Print genre distribution
    print("\n📊 Genre distribution:")
    for genre, count in df["genre"].value_counts().head(15).items():
        bar = "█" * int(count / len(df) * 50)
        print(f"   {genre:25s} {count:4d} {bar}")

    return df


if __name__ == "__main__":
    main()
