"""
guardrails.py — Input validation and safety layer.

All user-facing inputs pass through these checks before reaching
the AI assistant or playlist logic, preventing bad data from
propagating through the pipeline.
"""

import logging
from typing import Tuple

logger = logging.getLogger(__name__)

# Maximum allowed length for a vibe description prompt.
_MAX_VIBE_LEN = 500

# Patterns that are never valid in free-text fields.
_BLOCKED_PATTERNS = [
    "<script",
    "javascript:",
    "DROP TABLE",
    "SELECT *",
    "--",
    "http://",
    "https://",
]

# Accepted genre values (mirrors app.py selectbox options).
_VALID_GENRES = {"rock", "lofi", "pop", "jazz", "electronic", "ambient", "other"}


def validate_vibe_input(text: str) -> Tuple[bool, str]:
    """
    Validate a free-text vibe description before sending it to the AI.

    Returns (True, "") on success or (False, human-readable reason) on failure.
    """
    if not text or not text.strip():
        return False, "Please describe a vibe before generating a playlist."

    if len(text.strip()) < 3:
        return False, "Vibe description is too short — add a bit more detail."

    if len(text) > _MAX_VIBE_LEN:
        return (
            False,
            f"Vibe description is too long ({len(text)} chars). "
            f"Keep it under {_MAX_VIBE_LEN} characters.",
        )

    lowered = text.lower()
    for pattern in _BLOCKED_PATTERNS:
        if pattern.lower() in lowered:
            logger.warning("Vibe input blocked — matched pattern '%s'", pattern)
            return False, "Input contains unsupported content. Please describe a musical vibe."

    logger.info("validate_vibe_input: passed (len=%d)", len(text))
    return True, ""


def validate_song_input(song: dict) -> Tuple[bool, str]:
    """
    Validate a song dict before it enters the library.

    Checks that required fields are present and within expected ranges.
    Returns (True, "") on success or (False, reason) on failure.
    """
    title = str(song.get("title", "")).strip()
    artist = str(song.get("artist", "")).strip()
    genre = str(song.get("genre", "")).strip().lower()
    energy = song.get("energy", None)

    if not title:
        return False, "Song title is required."

    if len(title) > 100:
        return False, "Song title is too long (max 100 characters)."

    if not artist:
        return False, "Artist name is required."

    if len(artist) > 100:
        return False, "Artist name is too long (max 100 characters)."

    if genre and genre not in _VALID_GENRES:
        return False, f"Unknown genre '{genre}'. Choose from: {', '.join(sorted(_VALID_GENRES))}."

    if energy is not None:
        try:
            e = int(energy)
            if not (1 <= e <= 10):
                return False, "Energy must be between 1 and 10."
        except (ValueError, TypeError):
            return False, "Energy must be a whole number between 1 and 10."

    # Check tags list for individual entry length
    tags = song.get("tags", [])
    if isinstance(tags, list):
        for tag in tags:
            if len(str(tag)) > 30:
                return False, "Individual tags must be 30 characters or fewer."

    return True, ""


def sanitize_text(text: str) -> str:
    """
    Strip leading/trailing whitespace and collapse internal runs of whitespace.
    Used to clean user input before display or storage.
    """
    if not isinstance(text, str):
        return ""
    # Collapse multiple spaces/newlines to a single space
    return " ".join(text.split())
