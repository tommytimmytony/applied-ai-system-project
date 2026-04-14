"""
test_guardrails.py — Tests for the input validation and safety layer.
"""

import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import pytest
from guardrails import sanitize_text, validate_song_input, validate_vibe_input


# ---------------------------------------------------------------------------
# validate_vibe_input
# ---------------------------------------------------------------------------


def test_vibe_valid():
    ok, msg = validate_vibe_input("I want something relaxing for a late night study session")
    assert ok is True
    assert msg == ""


def test_vibe_empty_string():
    ok, msg = validate_vibe_input("")
    assert ok is False
    assert "describe" in msg.lower()


def test_vibe_whitespace_only():
    ok, msg = validate_vibe_input("   ")
    assert ok is False


def test_vibe_too_short():
    ok, msg = validate_vibe_input("hi")
    assert ok is False
    assert "short" in msg.lower()


def test_vibe_too_long():
    ok, msg = validate_vibe_input("x" * 501)
    assert ok is False
    assert "long" in msg.lower()


def test_vibe_exactly_at_limit():
    ok, msg = validate_vibe_input("a" * 500)
    assert ok is True


def test_vibe_blocks_script_tag():
    ok, msg = validate_vibe_input("give me music <script>alert(1)</script>")
    assert ok is False


def test_vibe_blocks_sql_injection():
    ok, msg = validate_vibe_input("DROP TABLE songs; --")
    assert ok is False


def test_vibe_blocks_url():
    ok, msg = validate_vibe_input("fetch from https://example.com")
    assert ok is False


# ---------------------------------------------------------------------------
# validate_song_input
# ---------------------------------------------------------------------------


def test_song_valid():
    song = {"title": "Thunderstruck", "artist": "AC/DC", "genre": "rock", "energy": 9, "tags": ["classic"]}
    ok, msg = validate_song_input(song)
    assert ok is True
    assert msg == ""


def test_song_missing_title():
    ok, msg = validate_song_input({"title": "", "artist": "Someone", "genre": "pop", "energy": 5})
    assert ok is False
    assert "title" in msg.lower()


def test_song_missing_artist():
    ok, msg = validate_song_input({"title": "Song", "artist": "", "genre": "pop", "energy": 5})
    assert ok is False
    assert "artist" in msg.lower()


def test_song_title_too_long():
    ok, msg = validate_song_input({"title": "T" * 101, "artist": "A", "genre": "pop", "energy": 5})
    assert ok is False
    assert "title" in msg.lower()


def test_song_energy_out_of_range_high():
    ok, msg = validate_song_input({"title": "T", "artist": "A", "genre": "pop", "energy": 11})
    assert ok is False
    assert "energy" in msg.lower()


def test_song_energy_out_of_range_low():
    ok, msg = validate_song_input({"title": "T", "artist": "A", "genre": "pop", "energy": 0})
    assert ok is False


def test_song_energy_boundary_valid():
    for e in [1, 5, 10]:
        ok, _ = validate_song_input({"title": "T", "artist": "A", "genre": "pop", "energy": e})
        assert ok is True, f"Energy {e} should be valid"


def test_song_invalid_genre():
    ok, msg = validate_song_input({"title": "T", "artist": "A", "genre": "country", "energy": 5})
    assert ok is False
    assert "genre" in msg.lower()


def test_song_tag_too_long():
    ok, msg = validate_song_input({"title": "T", "artist": "A", "genre": "pop", "energy": 5, "tags": ["x" * 31]})
    assert ok is False
    assert "tag" in msg.lower()


def test_song_no_genre_is_valid():
    # genre is optional — empty string or absent should pass
    ok, _ = validate_song_input({"title": "T", "artist": "A", "energy": 5})
    assert ok is True


# ---------------------------------------------------------------------------
# sanitize_text
# ---------------------------------------------------------------------------


def test_sanitize_strips_whitespace():
    assert sanitize_text("  hello  ") == "hello"


def test_sanitize_collapses_internal_spaces():
    assert sanitize_text("too   many    spaces") == "too many spaces"


def test_sanitize_handles_non_string():
    assert sanitize_text(None) == ""
    assert sanitize_text(42) == ""


def test_sanitize_empty_string():
    assert sanitize_text("") == ""
