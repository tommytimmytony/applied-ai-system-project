"""
test_ai_assistant.py — Reliability tests for the agentic AI assistant.

All tests mock the Gemini API (both generate_content and embed_content)
so no real network calls are made. Tests verify:

  - The agentic pipeline succeeds end-to-end with valid mocked responses.
  - Each step (plan, retrieve, act, evaluate) produces the expected output shape.
  - An empty library is caught before any API call is made.
  - Malformed JSON from any generation step is handled gracefully.
  - A plan step API failure propagates as an error dict (no crash).
  - A score < 7 triggers the optional refine step.
  - explain_song and suggest_songs surface API errors as strings.
"""

import sys
import os
from unittest.mock import MagicMock, patch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import pytest
from ai_assistant import AIDJAssistant


# ---------------------------------------------------------------------------
# Shared fixtures and helpers
# ---------------------------------------------------------------------------

SAMPLE_SONGS = [
    {"title": "Take Five", "artist": "Brubeck", "genre": "jazz", "energy": 4, "tags": ["cool"]},
    {"title": "Clair de Lune", "artist": "Debussy", "genre": "ambient", "energy": 2, "tags": ["piano"]},
    {"title": "Weightless", "artist": "Marconi Union", "genre": "ambient", "energy": 1, "tags": ["relax"]},
]

# Canned JSON strings that Gemini would return for each agentic step.
_PLAN_JSON = (
    '{"energy_range": [1, 5], "mood_keywords": ["calm", "focus"], '
    '"preferred_genres": ["jazz", "ambient"], "avoid_genres": ["rock"], '
    '"summary": "Gentle, focused music for quiet work."}'
)
_GEN_JSON = (
    '{"playlist_name": "Deep Focus", "summary": "Calm and focused.", '
    '"songs": [{"title": "Take Five", "artist": "Brubeck", "reason": "Relaxed tempo."}]}'
)
_EVAL_JSON = '{"score": 8, "verdict": "Great match for a study vibe.", "improvement_hint": ""}'
_EVAL_LOW_JSON = '{"score": 5, "verdict": "Too energetic.", "improvement_hint": "Replace with softer tracks."}'
_REFINE_JSON = (
    '{"playlist_name": "Deep Focus v2", "summary": "Softer version.", '
    '"songs": [{"title": "Clair de Lune", "artist": "Debussy", "reason": "Very peaceful."}]}'
)


def _gen_response(text: str) -> MagicMock:
    resp = MagicMock()
    resp.text = text
    return resp


def _embed_response() -> MagicMock:
    resp = MagicMock()
    resp.embeddings = [MagicMock(values=[0.5, 0.3, 0.2])]
    return resp


def _make_assistant() -> AIDJAssistant:
    """Create an AIDJAssistant with fully mocked Gemini client."""
    with patch("ai_assistant.genai.Client") as MockClient:
        assistant = AIDJAssistant(api_key="fake-key")
        assistant._client = MockClient.return_value
        # Default: embed_content always returns the same dummy vector.
        assistant._client.models.embed_content.return_value = _embed_response()
        return assistant


# ---------------------------------------------------------------------------
# generate_playlist_agentic — happy path
# ---------------------------------------------------------------------------


def test_agentic_returns_playlist_name_and_songs():
    assistant = _make_assistant()
    assistant._client.models.generate_content.side_effect = [
        _gen_response(_PLAN_JSON),
        _gen_response(_GEN_JSON),
        _gen_response(_EVAL_JSON),
    ]

    result = assistant.generate_playlist_agentic("study music", SAMPLE_SONGS)

    assert "error" not in result
    assert result["playlist_name"] == "Deep Focus"
    assert len(result["songs"]) == 1
    assert result["songs"][0]["title"] == "Take Five"


def test_agentic_result_contains_all_required_keys():
    assistant = _make_assistant()
    assistant._client.models.generate_content.side_effect = [
        _gen_response(_PLAN_JSON),
        _gen_response(_GEN_JSON),
        _gen_response(_EVAL_JSON),
    ]

    result = assistant.generate_playlist_agentic("focus session", SAMPLE_SONGS)

    for key in ("steps", "playlist_name", "summary", "songs", "evaluation", "retrieval"):
        assert key in result, f"Missing key: {key}"


def test_agentic_steps_list_has_four_entries():
    assistant = _make_assistant()
    assistant._client.models.generate_content.side_effect = [
        _gen_response(_PLAN_JSON),
        _gen_response(_GEN_JSON),
        _gen_response(_EVAL_JSON),
    ]

    result = assistant.generate_playlist_agentic("vibe", SAMPLE_SONGS)

    # Plan, Retrieve, Act, Evaluate = 4 steps (no Refine since score=8)
    assert len(result["steps"]) == 4
    labels = [s["label"] for s in result["steps"]]
    assert labels == ["Plan", "Retrieve", "Act", "Evaluate"]


def test_agentic_retrieval_scores_populated():
    assistant = _make_assistant()
    assistant._client.models.generate_content.side_effect = [
        _gen_response(_PLAN_JSON),
        _gen_response(_GEN_JSON),
        _gen_response(_EVAL_JSON),
    ]

    result = assistant.generate_playlist_agentic("focus session", SAMPLE_SONGS)

    assert len(result["retrieval"]) > 0
    for entry in result["retrieval"]:
        assert "title" in entry
        assert "score" in entry


def test_agentic_evaluation_score_is_integer():
    assistant = _make_assistant()
    assistant._client.models.generate_content.side_effect = [
        _gen_response(_PLAN_JSON),
        _gen_response(_GEN_JSON),
        _gen_response(_EVAL_JSON),
    ]

    result = assistant.generate_playlist_agentic("calm vibe", SAMPLE_SONGS)

    assert isinstance(result["evaluation"]["score"], int)


# ---------------------------------------------------------------------------
# generate_playlist_agentic — refine step triggered when score < 7
# ---------------------------------------------------------------------------


def test_agentic_refine_triggered_when_score_below_7():
    assistant = _make_assistant()
    assistant._client.models.generate_content.side_effect = [
        _gen_response(_PLAN_JSON),
        _gen_response(_GEN_JSON),
        _gen_response(_EVAL_LOW_JSON),   # score=5 → triggers refine
        _gen_response(_REFINE_JSON),
    ]

    result = assistant.generate_playlist_agentic("gentle music", SAMPLE_SONGS)

    assert "error" not in result
    labels = [s["label"] for s in result["steps"]]
    assert "Refine" in labels
    assert result["playlist_name"] == "Deep Focus v2"


def test_agentic_no_refine_when_score_gte_7():
    assistant = _make_assistant()
    assistant._client.models.generate_content.side_effect = [
        _gen_response(_PLAN_JSON),
        _gen_response(_GEN_JSON),
        _gen_response(_EVAL_JSON),    # score=8 → no refine
    ]

    result = assistant.generate_playlist_agentic("study session", SAMPLE_SONGS)

    labels = [s["label"] for s in result["steps"]]
    assert "Refine" not in labels


# ---------------------------------------------------------------------------
# generate_playlist_agentic — error handling
# ---------------------------------------------------------------------------


def test_agentic_empty_library_returns_error_immediately():
    assistant = _make_assistant()
    result = assistant.generate_playlist_agentic("workout", [])
    assert "error" in result
    # Should not have made any API calls.
    assistant._client.models.generate_content.assert_not_called()


def test_agentic_plan_api_exception_returns_error():
    assistant = _make_assistant()
    assistant._client.models.generate_content.side_effect = Exception("API down")

    result = assistant.generate_playlist_agentic("vibe", SAMPLE_SONGS)
    assert "error" in result


def test_agentic_malformed_plan_json_returns_error():
    assistant = _make_assistant()
    assistant._client.models.generate_content.return_value = _gen_response("not json {{{")

    result = assistant.generate_playlist_agentic("vibe", SAMPLE_SONGS)
    assert "error" in result


def test_agentic_malformed_generate_json_returns_error():
    assistant = _make_assistant()
    assistant._client.models.generate_content.side_effect = [
        _gen_response(_PLAN_JSON),     # plan succeeds
        _gen_response("broken json"),  # act fails
    ]

    result = assistant.generate_playlist_agentic("vibe", SAMPLE_SONGS)
    assert "error" in result


# ---------------------------------------------------------------------------
# explain_song
# ---------------------------------------------------------------------------


def test_explain_song_returns_text():
    assistant = _make_assistant()
    assistant._client.models.generate_content.return_value = _gen_response(
        "Thunderstruck has energy 9 which makes it intensely hype."
    )

    result = assistant.explain_song(
        {"title": "Thunderstruck", "artist": "AC/DC", "genre": "rock", "energy": 9, "tags": []},
        "Hype",
    )
    assert isinstance(result, str)
    assert not result.startswith("Error:")


def test_explain_song_api_exception_returns_error_string():
    assistant = _make_assistant()
    assistant._client.models.generate_content.side_effect = Exception("Timeout")

    result = assistant.explain_song({"title": "X", "artist": "Y", "genre": "pop", "energy": 5, "tags": []}, "Mixed")
    assert result.startswith("Error:")


# ---------------------------------------------------------------------------
# suggest_songs
# ---------------------------------------------------------------------------


def test_suggest_songs_returns_string():
    assistant = _make_assistant()
    assistant._client.models.generate_content.return_value = _gen_response(
        "- **Enter Sandman** by Metallica (rock, energy 9) — heavy and relentless."
    )

    result = assistant.suggest_songs("intense workout", SAMPLE_SONGS)
    assert isinstance(result, str)
    assert not result.startswith("Error:")


def test_suggest_songs_api_exception_returns_error_string():
    assistant = _make_assistant()
    assistant._client.models.generate_content.side_effect = Exception("Rate limit")

    result = assistant.suggest_songs("chill vibes", SAMPLE_SONGS)
    assert result.startswith("Error:")
