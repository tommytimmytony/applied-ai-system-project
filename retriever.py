"""
retriever.py — RAG retrieval component for Playlist Chaos AI.

How it works:
  1. Each song in the library is converted to a short text description.
  2. That text is embedded using Gemini's text-embedding-004 model.
  3. The user's vibe query is embedded the same way.
  4. Songs are ranked by cosine similarity to the vibe query.
  5. The top-k most relevant songs are returned to the AI generator.

Embeddings are cached in memory so re-running the same query or
adding the same song twice does not trigger redundant API calls.

This module has no Streamlit dependency and can be tested standalone.
"""

import logging
import math
from typing import Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)

# Gemini model used for all embedding calls.
_EMBEDDING_MODEL = "text-embedding-004"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _cosine_similarity(a: List[float], b: List[float]) -> float:
    """Return the cosine similarity between two vectors."""
    dot = sum(x * y for x, y in zip(a, b))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(x * x for x in b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return dot / (norm_a * norm_b)


def song_to_text(song: dict) -> str:
    """
    Convert a song dict into a plain-text description suitable for embedding.

    Includes all searchable fields so the embedding captures the full
    character of a song (not just its title).
    """
    tags = " ".join(str(t) for t in song.get("tags", []))
    energy = song.get("energy", 5)
    return (
        f"{song.get('title', '')} by {song.get('artist', '')} "
        f"genre {song.get('genre', '')} energy {energy} {tags}"
    ).strip()


# ---------------------------------------------------------------------------
# Main class
# ---------------------------------------------------------------------------


class SongRetriever:
    """
    Semantic song retrieval using Gemini text embeddings.

    Usage:
        retriever = SongRetriever(gemini_client)
        ranked = retriever.retrieve("late-night study focus", songs, top_k=8)
        # ranked → list of (similarity_score, song_dict) sorted by score desc
    """

    def __init__(self, client) -> None:
        self._client = client
        # Cache maps text → embedding vector.
        # Persists for the lifetime of the retriever instance (session state).
        self._cache: Dict[str, List[float]] = {}

    def _embed(self, text: str) -> List[float]:
        """
        Return the embedding vector for text.
        Results are cached — identical inputs never trigger a second API call.
        """
        if text in self._cache:
            logger.debug("Embedding cache hit for: %.40s", text)
            return self._cache[text]

        logger.debug("Embedding via Gemini: %.60s", text)
        response = self._client.models.embed_content(
            model=_EMBEDDING_MODEL,
            contents=text,
        )
        vector: List[float] = response.embeddings[0].values
        self._cache[text] = vector
        return vector

    def retrieve(
        self,
        query: str,
        songs: List[dict],
        top_k: int = 8,
        energy_range: Optional[Tuple[int, int]] = None,
    ) -> List[Tuple[float, dict]]:
        """
        Rank songs by semantic similarity to the query.

        Parameters
        ----------
        query        : natural-language vibe description
        songs        : full song library
        top_k        : maximum number of results to return
        energy_range : optional (min, max) energy filter applied before ranking;
                       if the filter leaves fewer than 3 songs it is relaxed.

        Returns
        -------
        List of (score, song) tuples sorted by score descending.
        """
        if not songs:
            logger.warning("retrieve() called with empty song library")
            return []

        # Apply energy pre-filter if a range was provided by the planning step.
        candidate_pool = songs
        if energy_range is not None:
            e_min, e_max = energy_range
            filtered = [
                s for s in songs
                if e_min <= int(s.get("energy", 5)) <= e_max
            ]
            # Relax the filter if it's too restrictive.
            if len(filtered) >= 3:
                candidate_pool = filtered
                logger.info(
                    "Energy filter [%d-%d] kept %d/%d songs",
                    e_min, e_max, len(filtered), len(songs),
                )
            else:
                logger.info(
                    "Energy filter [%d-%d] too strict (%d songs); using full library",
                    e_min, e_max, len(filtered),
                )

        logger.info(
            "Retrieving top %d from %d songs | query: %.60s",
            top_k, len(candidate_pool), query,
        )

        query_emb = self._embed(query)

        scored: List[Tuple[float, dict]] = []
        for song in candidate_pool:
            text = song_to_text(song)
            song_emb = self._embed(text)
            score = _cosine_similarity(query_emb, song_emb)
            scored.append((score, song))

        scored.sort(key=lambda x: x[0], reverse=True)
        top = scored[:top_k]

        if top:
            logger.info(
                "Top hit: \"%s\" (score=%.3f)",
                top[0][1].get("title", "?"),
                top[0][0],
            )

        return top
