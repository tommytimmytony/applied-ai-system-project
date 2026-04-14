"""
test_retriever.py — Tests for the RAG retrieval component.

All tests mock the Gemini embedding API so no real network calls are made.
They verify that:
  - Cosine similarity ranking is correct.
  - The energy_range filter narrows the candidate pool.
  - The filter is relaxed when it would leave fewer than 3 songs.
  - Empty libraries are handled gracefully.
  - Embedding results are cached (API called only once per unique text).
"""

import sys
import os
from unittest.mock import MagicMock, call, patch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import pytest
from retriever import SongRetriever, _cosine_similarity, song_to_text


# ---------------------------------------------------------------------------
# _cosine_similarity unit tests
# ---------------------------------------------------------------------------


def test_cosine_similarity_identical_vectors():
    v = [1.0, 0.0, 0.0]
    assert _cosine_similarity(v, v) == pytest.approx(1.0)


def test_cosine_similarity_orthogonal_vectors():
    assert _cosine_similarity([1.0, 0.0], [0.0, 1.0]) == pytest.approx(0.0)


def test_cosine_similarity_zero_vector_returns_zero():
    assert _cosine_similarity([0.0, 0.0], [1.0, 2.0]) == pytest.approx(0.0)


def test_cosine_similarity_known_value():
    # [1,1] vs [1,0] → cos(45°) ≈ 0.707
    result = _cosine_similarity([1.0, 1.0], [1.0, 0.0])
    assert result == pytest.approx(0.7071, abs=1e-3)


# ---------------------------------------------------------------------------
# song_to_text
# ---------------------------------------------------------------------------


def test_song_to_text_includes_all_fields():
    song = {"title": "Thunderstruck", "artist": "AC/DC", "genre": "rock", "energy": 9, "tags": ["classic"]}
    text = song_to_text(song)
    assert "Thunderstruck" in text
    assert "AC/DC" in text
    assert "rock" in text
    assert "9" in text
    assert "classic" in text


def test_song_to_text_handles_missing_fields():
    text = song_to_text({})
    assert isinstance(text, str)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

SAMPLE_SONGS = [
    {"title": "Thunderstruck", "artist": "AC/DC", "genre": "rock", "energy": 9, "tags": ["classic"]},
    {"title": "Clair de Lune", "artist": "Debussy", "genre": "ambient", "energy": 2, "tags": ["piano"]},
    {"title": "Sandstorm", "artist": "Darude", "genre": "electronic", "energy": 10, "tags": ["trance"]},
    {"title": "Take Five", "artist": "Brubeck", "genre": "jazz", "energy": 4, "tags": ["cool"]},
    {"title": "Weightless", "artist": "Marconi Union", "genre": "ambient", "energy": 1, "tags": ["relax"]},
]


def _make_retriever(embed_fn=None):
    """Create a SongRetriever with a mocked Gemini client."""
    mock_client = MagicMock()

    if embed_fn is None:
        # Default: each song gets a unique 3-d unit vector so rankings are deterministic.
        vectors = {
            song_to_text(s): [float(i + 1), 0.0, 0.0]
            for i, s in enumerate(SAMPLE_SONGS)
        }
        vectors["__default__"] = [0.5, 0.5, 0.0]

        def _default_embed(model, contents):
            vec = vectors.get(contents, vectors["__default__"])
            resp = MagicMock()
            resp.embeddings = [MagicMock(values=vec)]
            return resp

        mock_client.models.embed_content.side_effect = _default_embed
    else:
        mock_client.models.embed_content.side_effect = embed_fn

    return SongRetriever(mock_client), mock_client


# ---------------------------------------------------------------------------
# retrieve — basic behavior
# ---------------------------------------------------------------------------


def test_retrieve_returns_correct_count():
    retriever, _ = _make_retriever()
    results = retriever.retrieve("study music", SAMPLE_SONGS, top_k=3)
    assert len(results) == 3


def test_retrieve_returns_tuples_of_score_and_song():
    retriever, _ = _make_retriever()
    results = retriever.retrieve("study music", SAMPLE_SONGS, top_k=2)
    for score, song in results:
        assert isinstance(score, float)
        assert isinstance(song, dict)
        assert "title" in song


def test_retrieve_results_sorted_by_score_descending():
    retriever, _ = _make_retriever()
    results = retriever.retrieve("study music", SAMPLE_SONGS, top_k=5)
    scores = [s for s, _ in results]
    assert scores == sorted(scores, reverse=True)


def test_retrieve_empty_library_returns_empty():
    retriever, _ = _make_retriever()
    assert retriever.retrieve("any vibe", [], top_k=5) == []


def test_retrieve_top_k_capped_at_library_size():
    retriever, _ = _make_retriever()
    results = retriever.retrieve("music", SAMPLE_SONGS, top_k=100)
    assert len(results) == len(SAMPLE_SONGS)


# ---------------------------------------------------------------------------
# Energy range filter
# ---------------------------------------------------------------------------


def test_retrieve_energy_range_filters_pool():
    retriever, _ = _make_retriever()
    # energy_range=(1, 5) → Clair de Lune(2), Weightless(1), Take Five(4) = 3 songs.
    # Exactly 3 satisfies the >= 3 threshold, so the filter IS applied.
    results = retriever.retrieve("gentle music", SAMPLE_SONGS, top_k=5, energy_range=(1, 5))
    titles = {s.get("title") for _, s in results}
    assert "Thunderstruck" not in titles  # energy 9 — excluded by filter
    assert "Sandstorm" not in titles      # energy 10 — excluded by filter
    assert len(results) == 3             # only the 3 low-energy songs returned


def test_retrieve_energy_filter_relaxed_when_too_strict():
    retriever, _ = _make_retriever()
    # energy_range=(9, 10) → only Thunderstruck(9) + Sandstorm(10) = 2 songs.
    # 2 < 3 threshold, so filter is relaxed and the full library (5 songs) is used.
    results = retriever.retrieve("intense workout", SAMPLE_SONGS, top_k=5, energy_range=(9, 10))
    assert len(results) == 5


# ---------------------------------------------------------------------------
# Embedding cache
# ---------------------------------------------------------------------------


def test_retrieve_caches_embeddings():
    """The same text should only trigger one embed_content call."""
    retriever, mock_client = _make_retriever()
    query = "study session"
    retriever.retrieve(query, SAMPLE_SONGS, top_k=3)
    retriever.retrieve(query, SAMPLE_SONGS, top_k=3)  # second call, same query

    # Count how many times each unique text was embedded.
    call_args = [c.kwargs.get("contents") or c.args[1]
                 for c in mock_client.models.embed_content.call_args_list]
    # Every unique string should appear at most once.
    assert len(call_args) == len(set(call_args)), "Duplicate embedding calls detected"
