"""
Unit tests for the interview scoring math and the relevance parser.

These exercise only pure functions, so they need no DB, no GPU, and no API keys.
Run from the repo root or from ai_engine/:

    pytest ai_engine/tests/test_interview_scoring.py
"""

import sys
from pathlib import Path

# Make the `interview` package importable regardless of where pytest is invoked.
_ai_engine_dir = str(Path(__file__).resolve().parent.parent)
if _ai_engine_dir not in sys.path:
    sys.path.insert(0, _ai_engine_dir)

import pytest

from interview.hr import scoring_config as sc
from interview.ai.Text_Model.Gemini import Gemini


# ── clamp01 ─────────────────────────────────────────────────────────────────
def test_clamp01_bounds():
    assert sc.clamp01(-5) == 0.0
    assert sc.clamp01(0.5) == 0.5
    assert sc.clamp01(5) == 1.0
    assert sc.clamp01("not a number") == 0.0
    assert sc.clamp01(None) == 0.0


# ── cheating_factor ─────────────────────────────────────────────────────────
def test_cheating_factor():
    assert sc.cheating_factor(1) == 1.0          # ok / no penalty
    assert sc.cheating_factor(-1) == 1.0         # video-open error → neutral (bug fix)
    assert sc.cheating_factor(None) == 1.0
    assert sc.cheating_factor(0) == pytest.approx(sc.CHEATING_PENALTY)
    expected_half = sc.CHEATING_PENALTY + (1.0 - sc.CHEATING_PENALTY) * 0.5
    assert sc.cheating_factor(0.5) == pytest.approx(expected_half)


# ── emotion_to_score ────────────────────────────────────────────────────────
def test_emotion_to_score():
    assert sc.emotion_to_score("The candidate appeared confident and engaged.") == 1.0
    assert sc.emotion_to_score(
        "The candidate might have felt nervous, frustrated, or disengaged."
    ) == 0.2
    assert sc.emotion_to_score(
        "The candidate had mixed reactions, indicating varying confidence levels."
    ) == 0.5
    assert sc.emotion_to_score("Neutral") == 0.5
    assert sc.emotion_to_score(None) == 0.5


# ── _normalize_weights ──────────────────────────────────────────────────────
def test_normalize_weights_already_normal():
    w = sc._normalize_weights(0.6, 0.4, 0.0, 0.0)
    assert sum(w) == pytest.approx(1.0)
    assert w == pytest.approx((0.6, 0.4, 0.0, 0.0))


def test_normalize_weights_rescales():
    w = sc._normalize_weights(1, 1, 1, 1)
    assert w == pytest.approx((0.25, 0.25, 0.25, 0.25))


def test_normalize_weights_all_zero_falls_back():
    w = sc._normalize_weights(0, 0, 0, 0)
    assert w == pytest.approx((0.60, 0.40, 0.0, 0.0))


def test_normalize_weights_clamps_negative():
    w = sc._normalize_weights(-1, 1, 0, 0)
    assert w == pytest.approx((0.0, 1.0, 0.0, 0.0))


# ── compute_answer_score (env-independent invariants) ───────────────────────
def test_compute_answer_score_max():
    # All signals perfect, no cheating → 1.0 regardless of the weight split,
    # because normalized weights sum to 1.
    assert sc.compute_answer_score(1, 1, 1, 1, 1) == pytest.approx(1.0)


def test_compute_answer_score_min():
    assert sc.compute_answer_score(0, 0, 0, 0, 1) == 0.0


def test_compute_answer_score_cheating_penalty():
    # Perfect answer but cheating detected → exactly the cheating penalty factor.
    assert sc.compute_answer_score(1, 1, 1, 1, 0) == pytest.approx(sc.CHEATING_PENALTY)


def test_compute_answer_score_stays_in_unit_interval():
    for rel in (0.0, 0.3, 1.0):
        for eng in (0.0, 0.7, 1.0):
            for cheat in (0, 1, -1, 0.5):
                score = sc.compute_answer_score(rel, eng, 0.5, 0.5, cheat)
                assert 0.0 <= score <= 1.0


def test_traits_and_emotion_are_informational_by_default():
    # With the locked defaults (W_TRAITS=0, W_EMOTION=0), changing traits/emotion
    # must not move the score.
    if sc.W_TRAITS == 0.0 and sc.W_EMOTION == 0.0:
        a = sc.compute_answer_score(0.5, 0.5, 0.0, 0.0, 1)
        b = sc.compute_answer_score(0.5, 0.5, 1.0, 1.0, 1)
        assert a == pytest.approx(b)


# ── Gemini relevance parsing ────────────────────────────────────────────────
def test_parse_relevance_json():
    assert Gemini._parse_relevance('{"score": 8, "justification": "solid answer"}') == (
        8,
        "solid answer",
    )


def test_parse_relevance_json_with_prose():
    raw = 'Here is my judgment: {"score": 3, "justification": "off topic"} done.'
    assert Gemini._parse_relevance(raw) == (3, "off topic")


def test_parse_relevance_bare_integer_fallback():
    assert Gemini._parse_relevance("Score: 7 out of 10") == (7, "")


def test_parse_relevance_invalid():
    assert Gemini._parse_relevance("no number at all") is None
    assert Gemini._parse_relevance("") is None


def test_is_rate_limit():
    assert Gemini._is_rate_limit(Exception("429 Too Many Requests")) is True
    assert Gemini._is_rate_limit(Exception("RESOURCE_EXHAUSTED: quota")) is True
    assert Gemini._is_rate_limit(Exception("connection reset")) is False


# ── relevance_check_result integration (provider-agnostic via monkeypatch) ──
def _make_fake_completion(default_response, raise_on=None):
    """Build a fake _chat_completion that raises a 429 for a specific model id."""
    def fake(system_prompt, user_prompt, max_tokens=160, model=None, json_mode=False, **kwargs):
        if raise_on is not None and model == raise_on:
            raise Exception("429 Too Many Requests")
        return default_response
    return fake


def test_relevance_override_rate_limit_falls_back_to_default():
    g = Gemini()
    g.relevance_model = "big-model"
    # The override model 429s; the default model returns a valid score.
    g._chat_completion = _make_fake_completion(
        '{"score": 9, "justification": "strong, on-topic"}', raise_on="big-model"
    )
    res = g.relevance_check_result("answer", "question", {"title": "Backend Dev"})
    assert res["value"] == 9
    assert res["degraded"] is False
    assert res["justification"] == "strong, on-topic"


def test_relevance_no_override_direct_json():
    g = Gemini()
    g.relevance_model = None
    g._chat_completion = _make_fake_completion('{"score": 4, "justification": "partial"}')
    res = g.relevance_check_result("a", "q")
    assert res["value"] == 4
    assert res["degraded"] is False


def test_relevance_unparseable_is_degraded():
    g = Gemini()
    g.relevance_model = None
    g._chat_completion = _make_fake_completion("totally not json or a number")
    res = g.relevance_check_result("a", "q")
    assert res["value"] == 5  # RELEVANCE_FALLBACK_SCORE
    assert res["degraded"] is True
