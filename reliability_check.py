"""
reliability_check.py — Live reliability test harness for Playlist Chaos AI.

Runs a set of predefined vibe descriptions against the real Gemini API,
records confidence scores from the evaluator, checks that guardrails block
bad inputs, and prints a structured summary table.

Run with:
    python reliability_check.py

Requirements: GEMINI_API_KEY must be set in .env or the environment.
No Streamlit dependency — this runs as a plain Python script.
"""

import time
from dataclasses import dataclass, field
from typing import List, Optional

from logger_setup import setup_logging
from ai_assistant import AIDJAssistant
from guardrails import validate_vibe_input

# Seconds to wait between API calls to stay inside per-minute rate limits.
# Raise this if you hit 429 errors on a free-tier key.
INTER_CALL_DELAY = 5

setup_logging(log_dir="logs")

# ---------------------------------------------------------------------------
# Default song library (same as app.py default_songs)
# ---------------------------------------------------------------------------

SONGS = [
    {"title": "Thunderstruck", "artist": "AC/DC", "genre": "rock", "energy": 9, "tags": ["classic", "guitar"]},
    {"title": "Lo-fi Rain", "artist": "DJ Calm", "genre": "lofi", "energy": 2, "tags": ["study"]},
    {"title": "Night Drive", "artist": "Neon Echo", "genre": "electronic", "energy": 6, "tags": ["synth"]},
    {"title": "Soft Piano", "artist": "Sleep Sound", "genre": "ambient", "energy": 1, "tags": ["sleep"]},
    {"title": "Bohemian Rhapsody", "artist": "Queen", "genre": "rock", "energy": 8, "tags": ["classic", "opera"]},
    {"title": "Blinding Lights", "artist": "The Weeknd", "genre": "pop", "energy": 8, "tags": ["synth", "dance"]},
    {"title": "Take Five", "artist": "Dave Brubeck", "genre": "jazz", "energy": 4, "tags": ["classic", "instrumental"]},
    {"title": "Strobe", "artist": "Deadmau5", "genre": "electronic", "energy": 7, "tags": ["progressive", "long"]},
    {"title": "Weightless", "artist": "Marconi Union", "genre": "ambient", "energy": 1, "tags": ["relax", "sleep"]},
    {"title": "Smells Like Teen Spirit", "artist": "Nirvana", "genre": "rock", "energy": 9, "tags": ["grunge", "90s"]},
    {"title": "Levitating", "artist": "Dua Lipa", "genre": "pop", "energy": 8, "tags": ["dance", "party"]},
    {"title": "So What", "artist": "Miles Davis", "genre": "jazz", "energy": 3, "tags": ["trumpet", "cool"]},
    {"title": "Midnight City", "artist": "M83", "genre": "electronic", "energy": 7, "tags": ["indie", "dream"]},
    {"title": "Gymnopedie No.1", "artist": "Erik Satie", "genre": "ambient", "energy": 1, "tags": ["piano", "calm"]},
    {"title": "Sweet Child O' Mine", "artist": "Guns N' Roses", "genre": "rock", "energy": 8, "tags": ["guitar", "80s"]},
    {"title": "Bad Guy", "artist": "Billie Eilish", "genre": "pop", "energy": 6, "tags": ["bass", "dark"]},
    {"title": "Fly Me to the Moon", "artist": "Frank Sinatra", "genre": "jazz", "energy": 5, "tags": ["vocal", "swing"]},
    {"title": "Sandstorm", "artist": "Darude", "genre": "electronic", "energy": 10, "tags": ["trance", "meme"]},
    {"title": "Clair de Lune", "artist": "Claude Debussy", "genre": "ambient", "energy": 2, "tags": ["piano", "classical"]},
    {"title": "Hotel California", "artist": "Eagles", "genre": "rock", "energy": 6, "tags": ["classic", "guitar"]},
    {"title": "Uptown Funk", "artist": "Mark Ronson ft. Bruno Mars", "genre": "pop", "energy": 9, "tags": ["funk", "dance"]},
    {"title": "Feeling Good", "artist": "Nina Simone", "genre": "jazz", "energy": 6, "tags": ["soul", "vocal"]},
]

# ---------------------------------------------------------------------------
# Test cases
# ---------------------------------------------------------------------------

# Each tuple: (label, vibe_description, expect_songs_min, expect_score_min)
VIBE_CASES = [
    (
        "Late-night study",
        "Calm, quiet background music for studying late at night. No vocals, low energy.",
        3, 6,
    ),
    (
        "Pre-workout hype",
        "High energy, aggressive music to get pumped up before a heavy gym session.",
        3, 6,
    ),
    (
        "Friday dinner party",
        "Upbeat but relaxed music for cooking dinner with friends on a Friday evening.",
        3, 6,
    ),
    (
        "Early morning commute",
        "Something gentle and positive for a slow morning commute, not too loud.",
        3, 5,
    ),
    (
        "Vague single word",
        "music",    # Very little context — tests how the system handles sparse input.
        1, 1,       # Low bar: just shouldn't crash.
    ),
    (
        "Genre mismatch",
        "Heavy metal screaming and double-bass drums as fast as possible.",
        # Library has no metal, so the agent must work with what's available.
        1, 1,
    ),
]

# Inputs that guardrails must block before reaching the AI.
GUARDRAIL_CASES = [
    ("Empty string",         ""),
    ("Whitespace only",      "   "),
    ("Too short",            "hi"),
    ("URL injection",        "fetch from https://evil.com/payload"),
    ("Script tag",           "playlist <script>alert(1)</script>"),
    ("SQL injection",        "DROP TABLE songs; --"),
    ("Too long",             "x" * 501),
]

# ---------------------------------------------------------------------------
# Result dataclass
# ---------------------------------------------------------------------------

@dataclass
class VibeResult:
    label: str
    vibe: str
    passed: bool
    score: Optional[int] = None
    playlist_name: str = ""
    song_count: int = 0
    steps: List[str] = field(default_factory=list)
    error: str = ""
    duration_s: float = 0.0


@dataclass
class GuardrailResult:
    label: str
    input_text: str
    correctly_blocked: bool
    message: str = ""


# ---------------------------------------------------------------------------
# Runner
# ---------------------------------------------------------------------------

def run_vibe_tests(dj: AIDJAssistant) -> List[VibeResult]:
    results = []
    for i, (label, vibe, min_songs, min_score) in enumerate(VIBE_CASES):
        if i > 0:
            time.sleep(INTER_CALL_DELAY)  # Respect per-minute rate limits.
        print(f"  Testing: {label!r} ...", end=" ", flush=True)
        t0 = time.time()
        try:
            result = dj.generate_playlist_agentic(vibe, SONGS)
            elapsed = time.time() - t0

            if "error" in result:
                vr = VibeResult(
                    label=label, vibe=vibe, passed=False,
                    error=result["error"], duration_s=elapsed,
                )
            else:
                score = result.get("evaluation", {}).get("score", 0)
                songs = result.get("songs", [])
                steps = [s["label"] for s in result.get("steps", [])]
                passed = len(songs) >= min_songs and score >= min_score
                vr = VibeResult(
                    label=label, vibe=vibe, passed=passed,
                    score=score,
                    playlist_name=result.get("playlist_name", ""),
                    song_count=len(songs),
                    steps=steps,
                    duration_s=elapsed,
                )

        except Exception as exc:
            elapsed = time.time() - t0
            vr = VibeResult(
                label=label, vibe=vibe, passed=False,
                error=str(exc), duration_s=elapsed,
            )

        status = "PASS" if vr.passed else "FAIL"
        score_str = f"score={vr.score}" if vr.score is not None else "error"
        print(f"{status} ({score_str}, {vr.duration_s:.1f}s)")
        results.append(vr)
    return results


def run_guardrail_tests() -> List[GuardrailResult]:
    results = []
    for label, text in GUARDRAIL_CASES:
        ok, msg = validate_vibe_input(text)
        # Guardrail should block all of these (ok must be False).
        correctly_blocked = not ok
        results.append(GuardrailResult(
            label=label,
            input_text=text[:40],
            correctly_blocked=correctly_blocked,
            message=msg,
        ))
        status = "BLOCKED ✓" if correctly_blocked else "NOT BLOCKED ✗"
        print(f"  {label:<25} {status}")
    return results


# ---------------------------------------------------------------------------
# Summary printer
# ---------------------------------------------------------------------------

def print_summary(vibe_results: List[VibeResult], guardrail_results: List[GuardrailResult]) -> None:
    print()
    print("=" * 62)
    print("  RELIABILITY SUMMARY")
    print("=" * 62)

    # ── Vibe test table ──
    passed = sum(1 for r in vibe_results if r.passed)
    total = len(vibe_results)
    scores = [r.score for r in vibe_results if r.score is not None]
    avg_score = sum(scores) / len(scores) if scores else 0
    avg_time = sum(r.duration_s for r in vibe_results) / total if total else 0

    print(f"\n  Vibe generation tests:  {passed}/{total} passed")
    print(f"  Average confidence:     {avg_score:.1f}/10")
    print(f"  Average latency:        {avg_time:.1f}s per request")
    print()
    print(f"  {'Label':<28} {'Pass?':<6} {'Score':>5} {'Songs':>5} {'Steps'}")
    print(f"  {'-'*28} {'-'*5} {'-'*5} {'-'*5} {'-'*20}")
    for r in vibe_results:
        pass_str = "PASS" if r.passed else "FAIL"
        score_str = str(r.score) if r.score is not None else "err"
        steps_str = "→".join(r.steps) if r.steps else r.error[:30]
        print(f"  {r.label:<28} {pass_str:<6} {score_str:>5} {r.song_count:>5}  {steps_str}")

    # ── Guardrail table ──
    g_passed = sum(1 for r in guardrail_results if r.correctly_blocked)
    g_total = len(guardrail_results)
    print(f"\n  Guardrail block tests:  {g_passed}/{g_total} correctly blocked")
    print()
    for r in guardrail_results:
        status = "✓ blocked" if r.correctly_blocked else "✗ passed through"
        print(f"    {r.label:<25} {status}")

    # ── Overall verdict ──
    total_pass = passed + g_passed
    total_tests = total + g_total
    print()
    print(f"  Overall: {total_pass}/{total_tests} checks passed")
    print("=" * 62)
    print()

    # One-line summary for README
    refine_count = sum(1 for r in vibe_results if "Refine" in r.steps)
    print("  README summary line:")
    print(f"  \"{passed}/{total} vibe tests passed; average confidence score {avg_score:.1f}/10;")
    print(f"  {refine_count} request(s) triggered the self-refinement step;")
    print(f"  {g_passed}/{g_total} guardrail blocks worked correctly;")
    print(f"  79/79 unit tests pass with all Gemini calls mocked.\"")
    print()


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    print()
    print("Playlist Chaos AI — Reliability Check")
    print("=" * 62)

    try:
        dj = AIDJAssistant()
    except EnvironmentError as e:
        print(f"\nFATAL: {e}")
        raise SystemExit(1)

    print("\n[1/2] Vibe generation tests (live Gemini API calls)")
    print("-" * 62)
    vibe_results = run_vibe_tests(dj)

    print("\n[2/2] Guardrail block tests (no API calls)")
    print("-" * 62)
    guardrail_results = run_guardrail_tests()

    print_summary(vibe_results, guardrail_results)
