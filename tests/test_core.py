import json

import pytest

from core import (
    build_hybrid_conditions,
    clean_json_response,
    create_text_description,
    extract_params,
    parse_json_response,
)


def test_clean_json_response_strips_markdown_fences():
    raw = '```json\n{"genres": ["pop"]}\n```'
    assert clean_json_response(raw) == '{"genres": ["pop"]}'


def test_clean_json_response_keeps_plain_json():
    raw = '  {"genres": ["jazz"]}  '
    assert clean_json_response(raw) == '{"genres": ["jazz"]}'


def test_parse_json_response_returns_python_object():
    raw = '```\n{"genres": ["pop", "jazz"]}\n```'
    assert parse_json_response(raw) == {"genres": ["pop", "jazz"]}


def test_build_hybrid_conditions_with_all_filters():
    params = {
        "genres": ["Pop", " Jazz "],
        "energy_min": 0.2,
        "energy_max": 0.6,
        "tempo_min": 70,
        "tempo_max": 110,
        "valence_min": 0.4,
        "valence_max": 0.8,
        "acousticness_min": 0.5,
        "danceability_min": 0.3,
        "decades": [1990, 2000],
    }

    conditions, sql_params = build_hybrid_conditions(params)

    assert conditions == [
        "LOWER(genre) IN (%(g0)s, %(g1)s)",
        "energy <= %(energy_max)s",
        "energy >= %(energy_min)s",
        "bpm <= %(tempo_max)s",
        "bpm >= %(tempo_min)s",
        "valence <= %(valence_max)s",
        "valence >= %(valence_min)s",
        "acousticness >= %(acousticness_min)s",
        "danceability >= %(danceability_min)s",
        "decade IN (%(d0)s, %(d1)s)",
    ]
    assert sql_params == {
        "g0": "pop",
        "g1": "jazz",
        "energy_max": 0.6,
        "energy_min": 0.2,
        "tempo_max": 110,
        "tempo_min": 70,
        "valence_max": 0.8,
        "valence_min": 0.4,
        "acousticness_min": 0.5,
        "danceability_min": 0.3,
        "d0": 1990,
        "d1": 2000,
    }


def test_build_hybrid_conditions_keeps_zero_as_a_real_value():
    conditions, sql_params = build_hybrid_conditions({"energy_min": 0, "tempo_max": 0})

    assert conditions == ["energy >= %(energy_min)s", "bpm <= %(tempo_max)s"]
    assert sql_params == {"energy_min": 0, "tempo_max": 0}


def test_build_hybrid_conditions_without_filters():
    conditions, sql_params = build_hybrid_conditions({})

    assert conditions == []
    assert sql_params == {}


def test_create_text_description_uses_all_metadata():
    row = {
        "genre": "pop",
        "energy": 0.8,
        "valence": 0.7,
        "bpm": 128.4,
        "acousticness": 0.2,
        "decade": 2020,
        "danceability": 0.9,
    }

    text = create_text_description(row)

    assert text == (
        "Genre: pop. Energy: high. Mood: happy/positive. BPM: 128. "
        "Sound: electronic/produced. Era: 2020s. Danceability: high."
    )


def test_create_text_description_handles_missing_metadata():
    assert create_text_description({"genre": "ambient"}) == "Genre: ambient."


class FakeResponse:
    def __init__(self, text):
        self.text = text


class FakeModels:
    def __init__(self, text):
        self.text = text
        self.kwargs = None

    def generate_content(self, **kwargs):
        self.kwargs = kwargs
        return FakeResponse(self.text)


class FakeClient:
    def __init__(self, text):
        self.models = FakeModels(text)


def test_extract_params_parses_fenced_json_and_sends_brand_description():
    client = FakeClient('```json\n{"genres": ["pop"]}\n```')

    params = extract_params(client, "minimalist coffee shop in Palermo")

    assert params == {"genres": ["pop"]}
    assert "minimalist coffee shop in Palermo" in client.models.kwargs["contents"]
    assert client.models.kwargs["config"] == {"temperature": 0.1}


def test_extract_params_raises_on_invalid_json():
    client = FakeClient("not json")

    with pytest.raises(json.JSONDecodeError):
        extract_params(client, "una marca")
