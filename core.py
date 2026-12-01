"""Pure RAG logic shared by the Streamlit app and the test suite.

Keeping this module free of Streamlit, psycopg2 and the Gemini SDK makes the
retrieval and parsing rules cheap to test without a database or network.
"""

from __future__ import annotations

import json
import math
from typing import Any

EMBEDDING_MODEL = "gemini-embedding-001"
LLM_MODEL = "gemini-2.5-flash"
EMBEDDING_DIMS = 3072

EXTRACT_PARAMS_PROMPT = """You are a music curator for commercial spaces. Given a brand description, extract structured musical parameters for playlist generation.

Return ONLY a JSON object with these keys (no markdown, no explanation):
{
  "genres": ["genre1", "genre2", ...],
  "energy_max": 0.0-1.0,
  "energy_min": 0.0-1.0,
  "tempo_max": bpm,
  "tempo_min": bpm,
  "valence_min": 0.0-1.0,
  "valence_max": 0.0-1.0,
  "acousticness_min": 0.0-1.0,
  "danceability_min": 0.0-1.0,
  "decades": [1990, 2000, ...]
}

Brand description: {brand_description}

Parameters:"""


def clean_json_response(raw: str) -> str:
    """Remove optional Markdown code fences around a JSON payload."""
    text = (raw or "").strip()
    if not text.startswith("```"):
        return text
    _, _, body = text.partition("\n")
    body = body.rstrip()
    if body.endswith("```"):
        body = body[:-3]
    return body.strip()


def parse_json_response(raw: str) -> Any:
    """Parse a model response that may be wrapped in Markdown fences."""
    return json.loads(clean_json_response(raw))


def extract_params(client, brand_description: str, model: str = LLM_MODEL) -> dict:
    """Ask the model for structured musical parameters and parse its JSON."""
    prompt = EXTRACT_PARAMS_PROMPT.replace("{brand_description}", brand_description)
    response = client.models.generate_content(
        model=model,
        contents=prompt,
        config={"temperature": 0.1},
    )
    return parse_json_response(response.text)


def build_hybrid_conditions(params: dict) -> tuple[list[str], dict]:
    """Translate extracted parameters into SQL conditions and bind values.

    Returns the WHERE fragments and the named parameters. The caller appends
    the vector distance clause and the LIMIT.
    """
    conditions: list[str] = []
    sql_params: dict[str, Any] = {}

    genres = params.get("genres")
    if genres:
        normalized = [str(genre).lower().strip() for genre in genres]
        placeholders = ", ".join(f"%(g{i})s" for i in range(len(normalized)))
        conditions.append(f"LOWER(genre) IN ({placeholders})")
        for index, genre in enumerate(normalized):
            sql_params[f"g{index}"] = genre

    for prefix, column in (("energy", "energy"), ("tempo", "bpm"), ("valence", "valence")):
        maximum = params.get(f"{prefix}_max")
        minimum = params.get(f"{prefix}_min")
        if maximum is not None:
            conditions.append(f"{column} <= %({prefix}_max)s")
            sql_params[f"{prefix}_max"] = maximum
        if minimum is not None:
            conditions.append(f"{column} >= %({prefix}_min)s")
            sql_params[f"{prefix}_min"] = minimum

    if params.get("acousticness_min") is not None:
        conditions.append("acousticness >= %(acousticness_min)s")
        sql_params["acousticness_min"] = params["acousticness_min"]

    if params.get("danceability_min") is not None:
        conditions.append("danceability >= %(danceability_min)s")
        sql_params["danceability_min"] = params["danceability_min"]

    decades = params.get("decades")
    if decades:
        placeholders = ", ".join(f"%(d{i})s" for i in range(len(decades)))
        conditions.append(f"decade IN ({placeholders})")
        for index, decade in enumerate(decades):
            sql_params[f"d{index}"] = decade

    return conditions, sql_params


def _is_missing(value: Any) -> bool:
    if value is None:
        return True
    try:
        return math.isnan(value)
    except (TypeError, ValueError):
        return False


def create_text_description(row) -> str:
    """Create the natural-language description used to embed a track."""
    parts = [f"Genre: {row.get('genre', 'unknown')}"]

    energy = row.get("energy")
    if not _is_missing(energy):
        if energy > 0.7:
            parts.append("Energy: high")
        elif energy > 0.3:
            parts.append("Energy: medium")
        else:
            parts.append("Energy: low")

    valence = row.get("valence")
    if not _is_missing(valence):
        if valence > 0.6:
            parts.append("Mood: happy/positive")
        elif valence > 0.3:
            parts.append("Mood: neutral")
        else:
            parts.append("Mood: melancholic/sad")

    bpm = row.get("bpm")
    if not _is_missing(bpm):
        parts.append(f"BPM: {int(bpm)}")

    acousticness = row.get("acousticness")
    if not _is_missing(acousticness):
        if acousticness > 0.6:
            parts.append("Sound: acoustic")
        else:
            parts.append("Sound: electronic/produced")

    decade = row.get("decade")
    if not _is_missing(decade):
        parts.append(f"Era: {int(decade)}s")

    danceability = row.get("danceability")
    if not _is_missing(danceability):
        if danceability > 0.7:
            parts.append("Danceability: high")
        elif danceability > 0.3:
            parts.append("Danceability: moderate")

    return ". ".join(parts) + "."
