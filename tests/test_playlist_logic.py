"""
test_playlist_logic.py — Unit tests for playlist_logic.py.

These tests verify the core pipeline: normalize → classify → build → search → stats.
They catch regressions in the logic that was debugged during Module 1.
"""

import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import pytest
from playlist_logic import (
    DEFAULT_PROFILE,
    classify_song,
    build_playlists,
    compute_playlist_stats,
    genre_distribution,
    history_summary,
    lucky_pick,
    most_common_artist,
    normalize_song,
    search_songs,
    search_songs_multi,
)


# ---------------------------------------------------------------------------
# normalize_song
# ---------------------------------------------------------------------------


def test_normalize_song_strips_whitespace():
    raw = {"title": "  Hello  ", "artist": "  World  ", "genre": "  ROCK  ", "energy": 5}
    result = normalize_song(raw)
    assert result["title"] == "Hello"
    assert result["artist"] == "World"
    assert result["genre"] == "rock"


def test_normalize_song_string_energy():
    raw = {"title": "T", "artist": "A", "genre": "pop", "energy": "8"}
    result = normalize_song(raw)
    assert result["energy"] == 8


def test_normalize_song_invalid_energy_defaults_to_zero():
    raw = {"title": "T", "artist": "A", "genre": "pop", "energy": "loud"}
    result = normalize_song(raw)
    assert result["energy"] == 0


def test_normalize_song_tags_string_becomes_list():
    raw = {"title": "T", "artist": "A", "genre": "pop", "energy": 5, "tags": "dance"}
    result = normalize_song(raw)
    assert result["tags"] == ["dance"]


def test_normalize_song_missing_keys_use_defaults():
    result = normalize_song({})
    assert result["title"] == ""
    assert result["artist"] == ""
    assert result["genre"] == ""
    assert result["energy"] == 0
    assert result["tags"] == []


# ---------------------------------------------------------------------------
# classify_song — energy thresholds take priority over favorite_genre
# ---------------------------------------------------------------------------


def test_classify_hype_by_energy():
    song = {"title": "X", "artist": "Y", "genre": "ambient", "energy": 9}
    mood = classify_song(song, DEFAULT_PROFILE)
    assert mood == "Hype"


def test_classify_chill_by_energy():
    # Use a genre with no hype/chill keyword so energy is the only deciding factor.
    # Energy 2 <= chill_max_energy (3) with a neutral genre → Chill.
    song = {"title": "X", "artist": "Y", "genre": "jazz", "energy": 2}
    mood = classify_song(song, DEFAULT_PROFILE)
    assert mood == "Chill"


def test_classify_chill_by_genre_keyword():
    song = {"title": "X", "artist": "Y", "genre": "ambient", "energy": 5}
    mood = classify_song(song, DEFAULT_PROFILE)
    assert mood == "Chill"


def test_classify_hype_by_genre_keyword():
    song = {"title": "X", "artist": "Y", "genre": "rock", "energy": 5}
    # rock is a hype keyword, so should be Hype
    mood = classify_song(song, DEFAULT_PROFILE)
    assert mood == "Hype"


def test_classify_low_energy_ambient_is_chill_not_hype():
    # Regression: before Module 1 fix, favorite_genre check came first.
    # A low-energy ambient song with favorite_genre="ambient" was misclassified as Hype.
    profile = dict(DEFAULT_PROFILE)
    profile["favorite_genre"] = "ambient"
    song = {"title": "Sleep", "artist": "Y", "genre": "ambient", "energy": 1}
    mood = classify_song(song, profile)
    assert mood == "Chill"


def test_classify_mixed_for_mid_energy_non_keyword_genre():
    song = {"title": "X", "artist": "Y", "genre": "other", "energy": 5}
    profile = dict(DEFAULT_PROFILE)
    profile["favorite_genre"] = "jazz"  # song genre != favorite_genre
    mood = classify_song(song, profile)
    assert mood == "Mixed"


# ---------------------------------------------------------------------------
# build_playlists
# ---------------------------------------------------------------------------


def test_build_playlists_assigns_all_songs():
    songs = [
        {"title": "A", "artist": "X", "genre": "rock", "energy": 9},
        {"title": "B", "artist": "X", "genre": "ambient", "energy": 1},
        {"title": "C", "artist": "X", "genre": "pop", "energy": 5},
    ]
    playlists = build_playlists(songs, DEFAULT_PROFILE)
    total = sum(len(v) for v in playlists.values())
    assert total == 3


def test_build_playlists_songs_have_mood_key():
    songs = [{"title": "A", "artist": "X", "genre": "rock", "energy": 9}]
    playlists = build_playlists(songs, DEFAULT_PROFILE)
    all_songs = [s for songs in playlists.values() for s in songs]
    assert all("mood" in s for s in all_songs)


# ---------------------------------------------------------------------------
# compute_playlist_stats — hype_ratio regression from Module 1
# ---------------------------------------------------------------------------


def test_stats_hype_ratio_uses_total_not_hype_count():
    # Before the fix, total was len(hype), making hype_ratio always 1.0
    songs = [
        {"title": "A", "artist": "X", "genre": "rock", "energy": 9},
        {"title": "B", "artist": "X", "genre": "ambient", "energy": 1},
        {"title": "C", "artist": "X", "genre": "ambient", "energy": 2},
    ]
    playlists = build_playlists(songs, DEFAULT_PROFILE)
    stats = compute_playlist_stats(playlists)
    assert stats["hype_ratio"] < 1.0, "hype_ratio should not always be 1.0"


def test_stats_avg_energy_uses_all_songs():
    songs = [
        {"title": "A", "artist": "X", "genre": "rock", "energy": 10},
        {"title": "B", "artist": "X", "genre": "ambient", "energy": 2},
    ]
    playlists = build_playlists(songs, DEFAULT_PROFILE)
    stats = compute_playlist_stats(playlists)
    # Average should be (10+2)/2 = 6.0, not just the hype energy
    assert stats["avg_energy"] == pytest.approx(6.0)


def test_stats_empty_playlists():
    stats = compute_playlist_stats({"Hype": [], "Chill": [], "Mixed": []})
    assert stats["total_songs"] == 0
    assert stats["hype_ratio"] == 0.0
    assert stats["avg_energy"] == 0.0


# ---------------------------------------------------------------------------
# search_songs — field membership direction regression from Module 1
# ---------------------------------------------------------------------------


def test_search_songs_finds_match():
    songs = [
        {"title": "Thunderstruck", "artist": "AC/DC", "genre": "rock", "energy": 9},
        {"title": "Soft Piano", "artist": "Sleep Sound", "genre": "ambient", "energy": 1},
    ]
    results = search_songs(songs, "AC/DC", field="artist")
    assert len(results) == 1
    assert results[0]["title"] == "Thunderstruck"


def test_search_songs_returns_all_when_query_empty():
    songs = [{"title": "A"}, {"title": "B"}]
    assert search_songs(songs, "") == songs


def test_search_songs_multi_finds_by_tag():
    songs = [
        {"title": "T", "artist": "A", "genre": "rock", "energy": 5, "tags": ["study", "calm"]},
        {"title": "U", "artist": "B", "genre": "pop", "energy": 7, "tags": ["dance"]},
    ]
    results = search_songs_multi(songs, "study")
    assert len(results) == 1
    assert results[0]["title"] == "T"


def test_search_songs_multi_case_insensitive():
    songs = [{"title": "Bohemian Rhapsody", "artist": "Queen", "genre": "rock", "energy": 8, "tags": []}]
    assert len(search_songs_multi(songs, "queen")) == 1


# ---------------------------------------------------------------------------
# lucky_pick
# ---------------------------------------------------------------------------


def test_lucky_pick_returns_none_for_empty():
    assert lucky_pick({"Hype": [], "Chill": [], "Mixed": []}) is None


def test_lucky_pick_hype_mode_only_returns_hype():
    playlists = {
        "Hype": [{"title": "H", "artist": "X", "genre": "rock", "energy": 9, "mood": "Hype"}],
        "Chill": [{"title": "C", "artist": "X", "genre": "ambient", "energy": 1, "mood": "Chill"}],
        "Mixed": [],
    }
    for _ in range(20):
        pick = lucky_pick(playlists, mode="hype")
        assert pick["mood"] == "Hype"


def test_lucky_pick_any_mode_includes_mixed():
    # Before Module 1 fix, Mixed songs were excluded from the "any" pool.
    playlists = {
        "Hype": [],
        "Chill": [],
        "Mixed": [{"title": "M", "artist": "X", "genre": "pop", "energy": 5, "mood": "Mixed"}],
    }
    pick = lucky_pick(playlists, mode="any")
    assert pick is not None
    assert pick["title"] == "M"


# ---------------------------------------------------------------------------
# history_summary / genre_distribution / most_common_artist
# ---------------------------------------------------------------------------


def test_history_summary_counts_moods():
    history = [
        {"mood": "Hype"}, {"mood": "Chill"}, {"mood": "Hype"}, {"mood": "Mixed"},
    ]
    summary = history_summary(history)
    assert summary["Hype"] == 2
    assert summary["Chill"] == 1
    assert summary["Mixed"] == 1


def test_genre_distribution_sorted_descending():
    songs = [
        {"genre": "rock"}, {"genre": "rock"}, {"genre": "pop"}, {"genre": "rock"},
    ]
    dist = genre_distribution(songs)
    counts = list(dist.values())
    assert counts == sorted(counts, reverse=True)


def test_most_common_artist_returns_top():
    songs = [
        {"artist": "Queen"}, {"artist": "Queen"}, {"artist": "Nirvana"},
    ]
    artist, count = most_common_artist(songs)
    assert artist == "Queen"
    assert count == 2


def test_most_common_artist_empty_returns_empty_string():
    artist, count = most_common_artist([])
    assert artist == ""
    assert count == 0
