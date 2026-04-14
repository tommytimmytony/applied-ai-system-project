"""
ai_assistant.py — Gemini-powered AI DJ for Playlist Chaos.

Agentic workflow (generate_playlist_agentic):
  Step 1 — PLAN     : Extract structured preferences from the vibe description.
  Step 2 — RETRIEVE : Rank songs by semantic similarity using Gemini embeddings (RAG).
  Step 3 — ACT      : Generate a playlist from the retrieved subset with explanations.
  Step 4 — EVALUATE : Self-rate the playlist against the original vibe (1-10).
  Step 5 — REFINE   : If score < 7, revise the playlist based on the evaluation.

The retrieval step is true RAG — Gemini only sees the top-k semantically relevant
songs, not the entire library. This makes responses more focused and prevents the
model from including irrelevant tracks just because they were in the prompt.

Also provides:
  explain_song   — explain why a song belongs in a mood category.
  suggest_songs  — recommend new tracks to add based on a vibe.
"""

import json
import logging
import os
from typing import Dict, List, Optional

from dotenv import load_dotenv
from google import genai

from retriever import SongRetriever

load_dotenv()

logger = logging.getLogger(__name__)

# Generation model used for all text completion calls.
_GEN_MODEL = "gemini-2.0-flash"


def _get_api_key() -> str:
    key = os.getenv("GEMINI_API_KEY", "")
    if not key:
        raise EnvironmentError(
            "GEMINI_API_KEY is not set. "
            "Add it to a .env file or set it as an environment variable."
        )
    return key


def _song_summary(song: dict) -> str:
    """Format one song as a compact string for use in prompts."""
    tags = ", ".join(str(t) for t in song.get("tags", [])) or "none"
    return (
        f"  - \"{song.get('title', '?')}\" by {song.get('artist', '?')} "
        f"(genre: {song.get('genre', '?')}, energy: {song.get('energy', '?')}/10, "
        f"tags: {tags})"
    )


# ---------------------------------------------------------------------------
# Main class
# ---------------------------------------------------------------------------


class AIDJAssistant:
    """
    Wraps the Gemini generative model and a SongRetriever into an agentic DJ.

    The same client instance is shared between generation calls and the
    retriever so only one API connection is created per session.
    """

    def __init__(self, api_key: Optional[str] = None) -> None:
        key = api_key or _get_api_key()
        self._client = genai.Client(api_key=key)
        self.retriever = SongRetriever(self._client)
        logger.info("AIDJAssistant initialized (model=%s)", _GEN_MODEL)

    # ------------------------------------------------------------------
    # Agentic workflow  (Plan → Retrieve → Act → Evaluate → Refine)
    # ------------------------------------------------------------------

    def generate_playlist_agentic(
        self, vibe: str, songs: List[dict]
    ) -> Dict:
        """
        Five-step agentic playlist generation.

        Returns a dict with keys:
            steps        : list of {label, detail} — one entry per completed step
            playlist_name: str
            summary      : str
            songs        : list of {title, artist, reason}
            evaluation   : {score, verdict, improvement_hint}
            retrieval    : list of {title, score} — RAG ranking for transparency
            error        : str (only present on failure)
        """
        if not songs:
            logger.warning("generate_playlist_agentic called with empty library")
            return {"error": "Your library is empty — add some songs first."}

        result: Dict = {
            "steps": [],
            "playlist_name": "",
            "summary": "",
            "songs": [],
            "evaluation": {},
            "retrieval": [],
        }

        # ── Step 1: PLAN ──────────────────────────────────────────────
        logger.info("[Agent] Step 1: Plan — extracting vibe preferences")
        plan = self._plan_vibe(vibe)
        if "error" in plan:
            logger.error("[Agent] Plan step failed: %s", plan["error"])
            return {"error": plan["error"]}

        result["steps"].append({
            "label": "Plan",
            "detail": plan.get("summary", vibe),
        })
        logger.info("[Agent] Plan: energy=%s, genres=%s",
                    plan.get("energy_range"), plan.get("preferred_genres"))

        # ── Step 2: RETRIEVE (RAG) ────────────────────────────────────
        logger.info("[Agent] Step 2: Retrieve — ranking songs by embedding similarity")
        energy_range = None
        raw_range = plan.get("energy_range")
        if isinstance(raw_range, list) and len(raw_range) == 2:
            try:
                energy_range = (int(raw_range[0]), int(raw_range[1]))
            except (ValueError, TypeError):
                pass

        top_k = min(10, len(songs))
        ranked = self.retriever.retrieve(vibe, songs, top_k=top_k, energy_range=energy_range)
        result["retrieval"] = [
            {"title": s.get("title", "?"), "score": round(sc, 3)}
            for sc, s in ranked
        ]
        retrieved = [s for _, s in ranked]

        result["steps"].append({
            "label": "Retrieve",
            "detail": (
                f"Ranked {len(songs)} songs by semantic similarity. "
                f"Top match: \"{retrieved[0].get('title', '?')}\" "
                f"(score {result['retrieval'][0]['score']:.3f})."
            ) if retrieved else "No songs retrieved.",
        })

        # ── Step 3: ACT (generate) ────────────────────────────────────
        logger.info("[Agent] Step 3: Act — generating playlist from %d retrieved songs", len(retrieved))
        playlist = self._generate_from_retrieved(vibe, retrieved, plan)
        if "error" in playlist:
            logger.error("[Agent] Act step failed: %s", playlist["error"])
            return {"error": playlist["error"]}

        result.update({
            "playlist_name": playlist.get("playlist_name", ""),
            "summary": playlist.get("summary", ""),
            "songs": playlist.get("songs", []),
        })
        result["steps"].append({
            "label": "Act",
            "detail": (
                f"Generated \"{result['playlist_name']}\" "
                f"with {len(result['songs'])} tracks."
            ),
        })
        logger.info("[Agent] Playlist generated: %s (%d songs)",
                    result["playlist_name"], len(result["songs"]))

        # ── Step 4: EVALUATE ──────────────────────────────────────────
        logger.info("[Agent] Step 4: Evaluate — self-checking playlist")
        evaluation = self._evaluate_playlist(vibe, result)
        # Ensure score is always an integer.
        try:
            evaluation["score"] = int(evaluation.get("score", 8))
        except (ValueError, TypeError):
            evaluation["score"] = 8

        result["evaluation"] = evaluation
        score = evaluation["score"]
        result["steps"].append({
            "label": "Evaluate",
            "detail": f"Confidence {score}/10 — {evaluation.get('verdict', '')}",
        })
        logger.info("[Agent] Evaluation score: %d/10", score)

        # ── Step 5: REFINE (only if score < 7) ────────────────────────
        if score < 7:
            hint = evaluation.get("improvement_hint", "")
            logger.info("[Agent] Step 5: Refine — score %d < 7, hint: %s", score, hint)
            refined = self._refine_playlist(vibe, result, evaluation)
            if "songs" in refined and "error" not in refined:
                result.update({
                    "playlist_name": refined.get("playlist_name", result["playlist_name"]),
                    "summary": refined.get("summary", result["summary"]),
                    "songs": refined.get("songs", result["songs"]),
                })
                result["steps"].append({
                    "label": "Refine",
                    "detail": hint or "Playlist revised based on self-evaluation.",
                })
                logger.info("[Agent] Refined playlist: %s", result["playlist_name"])
            else:
                logger.warning("[Agent] Refine step produced no usable output")

        logger.info("[Agent] Done. Final playlist: \"%s\"", result["playlist_name"])
        return result

    # ------------------------------------------------------------------
    # Simple (non-agentic) helpers kept for backward compatibility
    # ------------------------------------------------------------------

    def explain_song(self, song: dict, mood: str) -> str:
        """
        Ask Gemini to explain in plain English why a song was classified
        into the given mood category (Hype, Chill, or Mixed).

        Returns a plain-text string, or "Error: ..." on failure.
        """
        prompt = (
            f"You are a music analyst. Explain in 2-3 sentences why the song below "
            f"was classified as \"{mood}\".\n\n"
            f"Song: \"{song.get('title', '?')}\" by {song.get('artist', '?')}\n"
            f"Genre: {song.get('genre', '?')}\n"
            f"Energy level: {song.get('energy', '?')} / 10\n"
            f"Tags: {', '.join(str(t) for t in song.get('tags', [])) or 'none'}\n\n"
            "Be specific and refer to the song's actual attributes. Keep it friendly."
        )
        logger.info("explain_song: \"%s\" mood=%s", song.get("title"), mood)
        try:
            response = self._client.models.generate_content(
                model=_GEN_MODEL, contents=prompt
            )
            logger.info("explain_song: received %d chars", len(response.text))
            return response.text.strip()
        except Exception as exc:
            logger.error("explain_song failed: %s", exc)
            return f"Error: could not get explanation — {exc}"

    def suggest_songs(self, vibe: str, existing_songs: List[dict]) -> str:
        """
        Suggest 3-5 real songs the user could add to match a vibe.

        Returns a Markdown-formatted bullet list, or "Error: ..." on failure.
        """
        existing_titles = ", ".join(
            f"\"{s.get('title', '')}\"" for s in existing_songs[:20]
        ) or "none"

        prompt = (
            f"A user wants music for this vibe: \"{vibe}\"\n\n"
            f"They already have: {existing_titles}\n\n"
            "Suggest 3-5 real, well-known songs they could add. For each:\n"
            "- Title and artist\n"
            "- Genre and approximate energy (1-10)\n"
            "- One sentence on why it fits\n\n"
            "Format as a Markdown bullet list. Be concise."
        )
        logger.info("suggest_songs: vibe=%.60s", vibe)
        try:
            response = self._client.models.generate_content(
                model=_GEN_MODEL, contents=prompt
            )
            logger.info("suggest_songs: received %d chars", len(response.text))
            return response.text.strip()
        except Exception as exc:
            logger.error("suggest_songs failed: %s", exc)
            return f"Error: could not get suggestions — {exc}"

    # ------------------------------------------------------------------
    # Private step methods
    # ------------------------------------------------------------------

    def _plan_vibe(self, vibe: str) -> Dict:
        """
        Step 1 — Ask Gemini to extract structured preferences from a
        natural-language vibe description.

        Returns a dict with energy_range, mood_keywords, preferred_genres,
        avoid_genres, and summary.
        """
        prompt = (
            f"You are a music analyst. A user described this vibe:\n\"{vibe}\"\n\n"
            "Extract listening preferences as JSON (no markdown fences):\n"
            "{\n"
            '  "energy_range": [min, max],\n'
            '  "mood_keywords": ["word1", "word2"],\n'
            '  "preferred_genres": ["genre1"],\n'
            '  "avoid_genres": ["genre1"],\n'
            '  "summary": "one sentence describing the ideal playlist"\n'
            "}\n"
            "energy_range values must be integers 1-10."
        )
        logger.info("_plan_vibe: %.80s", vibe)
        result = self._call_and_parse_json(prompt, expected_key="energy_range")
        logger.info("_plan_vibe result: %s", result)
        return result

    def _generate_from_retrieved(
        self, vibe: str, retrieved: List[dict], plan: Dict
    ) -> Dict:
        """
        Step 3 — Generate a playlist from the pre-retrieved song subset.

        Gemini only sees the top-k relevant songs (not the whole library),
        which is what makes this RAG rather than a simple prompt-stuffing approach.
        """
        if not retrieved:
            return {"error": "No songs were retrieved for this vibe."}

        library_text = "\n".join(_song_summary(s) for s in retrieved)
        plan_summary = plan.get("summary", vibe)

        prompt = (
            f"You are a DJ. The user wants: \"{vibe}\"\n"
            f"Playlist goal: {plan_summary}\n\n"
            f"Available songs (pre-filtered by relevance):\n{library_text}\n\n"
            "Select 3-7 songs that best fit the vibe. For each give a one-sentence reason.\n"
            "Give the playlist a creative name and a 1-2 sentence summary.\n\n"
            "IMPORTANT: Only use songs from the list above. Do not invent songs.\n\n"
            "Respond with ONLY valid JSON (no markdown fences):\n"
            "{\n"
            '  "playlist_name": "...",\n'
            '  "summary": "...",\n'
            '  "songs": [\n'
            '    {"title": "...", "artist": "...", "reason": "..."}\n'
            "  ]\n"
            "}"
        )
        logger.info("_generate_from_retrieved: %d songs in context", len(retrieved))
        return self._call_and_parse_json(prompt, expected_key="songs")

    def _evaluate_playlist(self, vibe: str, playlist: Dict) -> Dict:
        """
        Step 4 — Ask Gemini to rate how well the playlist matches the vibe.

        Returns {score (int 1-10), verdict (str), improvement_hint (str)}.
        """
        song_lines = "\n".join(
            f"  - {s.get('title', '?')} by {s.get('artist', '?')}: {s.get('reason', '')}"
            for s in playlist.get("songs", [])
        )
        prompt = (
            f"Rate how well this playlist matches the user's vibe.\n\n"
            f"User vibe: \"{vibe}\"\n"
            f"Playlist \"{playlist.get('playlist_name', '?')}\":\n{song_lines}\n\n"
            "Respond with ONLY valid JSON (no markdown fences):\n"
            "{\n"
            '  "score": <integer 1-10>,\n'
            '  "verdict": "<one sentence: does it match?>",\n'
            '  "improvement_hint": "<if score < 7: one concrete suggestion; else empty string>"\n'
            "}"
        )
        logger.info("_evaluate_playlist: evaluating \"%s\"", playlist.get("playlist_name"))
        result = self._call_and_parse_json(prompt, expected_key="score")
        logger.info("_evaluate_playlist: score=%s", result.get("score"))
        return result

    def _refine_playlist(
        self, vibe: str, previous: Dict, evaluation: Dict
    ) -> Dict:
        """
        Step 5 — Revise a low-scoring playlist based on evaluator feedback.

        Only songs already in the retrieved pool are available for selection.
        """
        hint = evaluation.get("improvement_hint", "")
        current_lines = "\n".join(
            f"  - {s.get('title', '?')} by {s.get('artist', '?')}: {s.get('reason', '')}"
            for s in previous.get("songs", [])
        )
        prompt = (
            f"The playlist below scored below 7/10 for the vibe \"{vibe}\".\n\n"
            f"Current playlist:\n{current_lines}\n\n"
            f"Evaluator feedback: {hint}\n\n"
            "Improve it by swapping out weak picks. Only use these available songs:\n"
            + "\n".join(_song_summary(s) for s in previous.get("songs", []))
            + "\n\n"
            "Respond with ONLY valid JSON (no markdown fences):\n"
            "{\n"
            '  "playlist_name": "...",\n'
            '  "summary": "...",\n'
            '  "songs": [\n'
            '    {"title": "...", "artist": "...", "reason": "..."}\n'
            "  ]\n"
            "}"
        )
        logger.info("_refine_playlist: hint=%.80s", hint)
        return self._call_and_parse_json(prompt, expected_key="songs")

    # ------------------------------------------------------------------
    # Shared utility
    # ------------------------------------------------------------------

    def _call_and_parse_json(self, prompt: str, expected_key: str) -> Dict:
        """
        Send a prompt to Gemini and parse the response as JSON.
        Returns the parsed dict, or {"error": ...} on failure.
        """
        logger.debug(
            "_call_and_parse_json: prompt_len=%d expected_key=%s",
            len(prompt), expected_key,
        )
        try:
            response = self._client.models.generate_content(
                model=_GEN_MODEL, contents=prompt
            )
            raw = response.text.strip()
            logger.debug("_call_and_parse_json: raw response len=%d", len(raw))

            # Strip markdown code fences if the model added them despite instructions.
            if raw.startswith("```"):
                lines = raw.splitlines()
                raw = "\n".join(
                    line for line in lines if not line.startswith("```")
                ).strip()

            parsed = json.loads(raw)

            if expected_key not in parsed:
                logger.error(
                    "_call_and_parse_json: missing key '%s' in response", expected_key
                )
                return {
                    "error": f"Unexpected response format — missing '{expected_key}' key.",
                    "raw": raw,
                }

            return parsed

        except json.JSONDecodeError as exc:
            logger.error("_call_and_parse_json: JSON parse error — %s", exc)
            return {"error": f"Could not parse AI response as JSON: {exc}"}
        except Exception as exc:
            logger.error("_call_and_parse_json: Gemini API error — %s", exc)
            return {"error": f"Gemini API error: {exc}"}
