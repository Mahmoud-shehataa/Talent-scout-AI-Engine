"""
interview/hr/scoring_config.py

Single source of truth for the interview-scoring tunables.

All values are read once from the environment at import time and exposed as
module-level constants. Changing them requires an engine restart (the engine
already restarts to pick up model/env changes, so this is acceptable and keeps
the per-answer hot path free of repeated os.getenv calls).

Defaults (locked product decision — "informational only"):
  relevance 0.60, english 0.40, traits 0.00, emotion 0.00.
Personality traits and emotion are still computed, persisted, and displayed to
recruiters, but with weight 0 they do NOT influence the numeric score. Turning
either on later is purely a matter of setting its weight env var; the remaining
weights are renormalized so the final score always stays in [0, 1].
"""

import logging
import os

logger = logging.getLogger(__name__)


# ── Defaults ──────────────────────────────────────────────────────────────────
_DEFAULT_W_RELEVANCE = 0.60
_DEFAULT_W_ENGLISH = 0.40
_DEFAULT_W_TRAITS = 0.00
_DEFAULT_W_EMOTION = 0.00
_DEFAULT_CHEATING_PENALTY = 0.85


def clamp01(value) -> float:
    """Coerce *value* to a float clamped into [0.0, 1.0]."""
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return 0.0
    if numeric != numeric:  # NaN guard
        return 0.0
    return max(0.0, min(1.0, numeric))


def _get_float(name: str, default: float) -> float:
    """Read a float env var, logging and falling back on a malformed value."""
    raw = os.getenv(name)
    if raw is None or raw.strip() == "":
        return default
    try:
        return float(raw)
    except ValueError:
        logger.warning(
            "Invalid value for %s=%r; falling back to default %s.", name, raw, default
        )
        return default


def _normalize_weights(
    w_relevance: float,
    w_english: float,
    w_traits: float,
    w_emotion: float,
) -> tuple[float, float, float, float]:
    """Return weights renormalized to sum to 1.

    Negative weights are clamped to 0. If the total is non-positive (e.g. all
    zero or all negative) the locked defaults are used instead, so the score
    always remains a valid convex combination in [0, 1].
    """
    weights = [max(0.0, w) for w in (w_relevance, w_english, w_traits, w_emotion)]
    total = sum(weights)

    if total <= 0.0:
        logger.error(
            "All interview score weights are non-positive (%s); using defaults.",
            (w_relevance, w_english, w_traits, w_emotion),
        )
        return (
            _DEFAULT_W_RELEVANCE,
            _DEFAULT_W_ENGLISH,
            _DEFAULT_W_TRAITS,
            _DEFAULT_W_EMOTION,
        )

    if abs(total - 1.0) > 1e-6:
        logger.warning(
            "Interview score weights sum to %.4f, not 1.0; renormalizing.", total
        )
        weights = [w / total for w in weights]

    return tuple(weights)  # type: ignore[return-value]


# ── Resolved configuration (read once) ─────────────────────────────────────────
W_RELEVANCE, W_ENGLISH, W_TRAITS, W_EMOTION = _normalize_weights(
    _get_float("INTERVIEW_W_RELEVANCE", _DEFAULT_W_RELEVANCE),
    _get_float("INTERVIEW_W_ENGLISH", _DEFAULT_W_ENGLISH),
    _get_float("INTERVIEW_W_TRAITS", _DEFAULT_W_TRAITS),
    _get_float("INTERVIEW_W_EMOTION", _DEFAULT_W_EMOTION),
)

# Score multiplier applied when cheating is detected (0 -> this factor instead of
# zeroing the whole answer). 1.0 means "ok / no penalty".
CHEATING_PENALTY = clamp01(_get_float("INTERVIEW_CHEATING_PENALTY", _DEFAULT_CHEATING_PENALTY))

logger.info(
    "Interview scoring weights: relevance=%.3f english=%.3f traits=%.3f emotion=%.3f; "
    "cheating_penalty=%.3f",
    W_RELEVANCE,
    W_ENGLISH,
    W_TRAITS,
    W_EMOTION,
    CHEATING_PENALTY,
)


# ── Emotion → positivity score (only consulted when W_EMOTION > 0) ──────────────
# The emotion model returns an "Assessment" sentence (see VideoEmotionAnalyzer);
# we map by keyword to a 0–1 positivity score.
_POSITIVE_KEYWORDS = ("confident", "engaged", "positive", "happy")
_NEGATIVE_KEYWORDS = ("nervous", "frustrated", "disengaged", "sad", "angry", "fear")


def emotion_to_score(label: str | None) -> float:
    """Map an emotion assessment label to a 0–1 positivity score.

    Positive/confident -> 1.0, mixed/neutral/unknown -> 0.5, negative -> 0.2.

    Negative keywords are checked first: the negative assessment contains
    "disengaged", which embeds the positive keyword "engaged".
    """
    if not label:
        return 0.5
    text = str(label).lower()
    if any(word in text for word in _NEGATIVE_KEYWORDS):
        return 0.2
    if any(word in text for word in _POSITIVE_KEYWORDS):
        return 1.0
    return 0.5


def cheating_factor(raw) -> float:
    """Convert a raw cheating signal into a graded score multiplier.

      1  (gaze centered / ok)     -> 1.0  (no penalty)
      0  (cheating detected)      -> CHEATING_PENALTY (capped penalty, not zero)
     -1  (video could not open)   -> 1.0  (neutral; do not penalize a tech error)
      x in [0,1] (future graded)  -> CHEATING_PENALTY + (1-CHEATING_PENALTY)*x
    """
    if raw is None:
        return 1.0
    try:
        value = float(raw)
    except (TypeError, ValueError):
        return 1.0
    if value == -1:
        return 1.0
    return CHEATING_PENALTY + (1.0 - CHEATING_PENALTY) * clamp01(value)


def compute_answer_score(
    rel_norm: float,
    eng_norm: float,
    avg_traits: float,
    emo_norm: float,
    cheating_raw,
) -> float:
    """Combine normalized (0–1) per-answer signals into a 0–1 score.

    All weight inputs are pre-normalized to sum to 1, so the weighted base is in
    [0, 1]; the cheating factor (<= 1) only ever reduces it.
    """
    base = (
        W_RELEVANCE * clamp01(rel_norm)
        + W_ENGLISH * clamp01(eng_norm)
        + W_TRAITS * clamp01(avg_traits)
        + W_EMOTION * clamp01(emo_norm)
    )
    return clamp01(base * cheating_factor(cheating_raw))
