import json
import logging
import os
import re
from urllib.parse import urlparse

import requests
from dotenv import load_dotenv

logger = logging.getLogger(__name__)

SUMMARY_FALLBACK_TEXT = "Summary unavailable due to a processing error."
RELEVANCE_FALLBACK_SCORE = 5
ENGLISH_FALLBACK_SCORE = 5.0

_PROXY_ENV_KEYS = (
    "HTTP_PROXY",
    "HTTPS_PROXY",
    "ALL_PROXY",
    "http_proxy",
    "https_proxy",
    "all_proxy",
)
_LLM_NO_PROXY_HOSTS = (
    ".googleapis.com",
    ".google.com",
    "generativelanguage.googleapis.com",
    "api.groq.com",
)


def _looks_like_dead_loopback_proxy(proxy_url: str | None) -> bool:
    if not proxy_url:
        return False

    try:
        parsed = urlparse(proxy_url)
    except ValueError:
        return False

    return parsed.hostname in {"127.0.0.1", "localhost", "::1"} and parsed.port == 9


def _disable_dead_loopback_proxy() -> None:
    proxies = {
        key: value
        for key, value in ((key, os.getenv(key)) for key in _PROXY_ENV_KEYS)
        if value
    }
    if not proxies or not any(_looks_like_dead_loopback_proxy(value) for value in proxies.values()):
        return

    for key in _PROXY_ENV_KEYS:
        os.environ.pop(key, None)

    no_proxy = os.getenv("NO_PROXY") or os.getenv("no_proxy") or ""
    no_proxy_items = [item.strip() for item in no_proxy.split(",") if item.strip()]
    for host in _LLM_NO_PROXY_HOSTS:
        if host not in no_proxy_items:
            no_proxy_items.append(host)

    if no_proxy_items:
        joined = ",".join(no_proxy_items)
        os.environ["NO_PROXY"] = joined
        os.environ["no_proxy"] = joined

    logger.warning("Disabled dead loopback proxy settings before LLM initialization.")


class Gemini:
    """Compatibility wrapper for the repo's existing Gemini import path.

    The active provider is selected from environment variables:
    - `LLM_PROVIDER=groq|gemini|auto`
    - `GROQ_API_KEY` enables Groq via its OpenAI-compatible endpoint.
    - `GEMINI_API_KEY` enables Google Gemini.
    """

    def __init__(self):
        load_dotenv()
        _disable_dead_loopback_proxy()

        self.provider = self._resolve_provider()
        self.model = None
        self.session = None
        self.groq_api_key = None
        self.groq_base_url = (os.getenv("GROQ_BASE_URL") or "https://api.groq.com/openai/v1").rstrip("/")
        # Interview scoring uses the same Qwen 3 model as assessment generation.
        # INTERVIEW_GROQ_MODEL overrides for the interview engine specifically so
        # it can differ from the screening engine's GROQ_MODEL if needed.
        self.groq_model = (
            os.getenv("INTERVIEW_GROQ_MODEL")
            or os.getenv("GROQ_MODEL")
            or "qwen/qwen3-32b"
        )
        self.gemini_model = os.getenv("GEMINI_MODEL") or "gemini-2.5-flash-lite"
        # Optional heavyweight model used ONLY for the relevance judge. Falls
        # back to the default model on rate-limit/quota errors. e.g.
        # "llama-3.3-70b-versatile" (Groq) or "gemini-1.5-pro" (Gemini).
        self.relevance_model = os.getenv("INTERVIEW_RELEVANCE_MODEL") or None
        self.request_timeout = self._resolve_timeout()

        try:
            if self.provider == "groq":
                self._init_groq()
            elif self.provider == "gemini":
                self._init_gemini()
            else:
                logger.warning(
                    "No LLM provider configured. Set GROQ_API_KEY or GEMINI_API_KEY."
                )
        except Exception as exc:  # pragma: no cover - defensive path
            logger.error(
                "LLM initialization failed for provider '%s': %s",
                self.provider or "none",
                exc,
            )
            self.provider = None

    def _resolve_provider(self) -> str | None:
        requested = (os.getenv("LLM_PROVIDER") or "auto").strip().lower()
        has_groq = bool(os.getenv("GROQ_API_KEY"))
        has_gemini = bool(os.getenv("GEMINI_API_KEY"))

        if requested == "groq":
            if has_groq:
                return "groq"
            logger.warning("LLM_PROVIDER=groq but GROQ_API_KEY is missing.")
            return "gemini" if has_gemini else None

        if requested == "gemini":
            if has_gemini:
                return "gemini"
            logger.warning("LLM_PROVIDER=gemini but GEMINI_API_KEY is missing.")
            return "groq" if has_groq else None

        if has_groq:
            return "groq"
        if has_gemini:
            return "gemini"
        return None

    def _resolve_timeout(self) -> float:
        if self.provider == "groq":
            value = os.getenv("GROQ_TIMEOUT_SECONDS") or os.getenv("LLM_TIMEOUT_SECONDS")
        else:
            value = os.getenv("GEMINI_TIMEOUT_SECONDS") or os.getenv("LLM_TIMEOUT_SECONDS")
        return float(value or "30")

    def _init_groq(self) -> None:
        self.groq_api_key = os.getenv("GROQ_API_KEY")
        if not self.groq_api_key:
            raise RuntimeError("GROQ_API_KEY is missing.")

        self.session = requests.Session()
        self.session.trust_env = False
        logger.info("LLM provider initialized: groq (%s)", self.groq_model)

    def _init_gemini(self) -> None:
        api_key = os.getenv("GEMINI_API_KEY")
        if not api_key:
            raise RuntimeError("GEMINI_API_KEY is missing.")
        try:
            import google.generativeai as genai
        except ImportError as exc:  # pragma: no cover - only triggered in broken envs
            raise RuntimeError("google-generativeai is not installed.") from exc

        if genai is None:  # pragma: no cover - defensive
            raise RuntimeError("google-generativeai is not installed.")

        genai.configure(api_key=api_key)
        self.model = genai.GenerativeModel(
            self.gemini_model,
            generation_config={
                "temperature": 0,
                "top_k": 1,
            },
        )
        logger.info("LLM provider initialized: gemini (%s)", self.gemini_model)

    def _chat_completion(
        self,
        system_prompt: str,
        user_prompt: str,
        max_tokens: int,
        model: str | None = None,
        json_mode: bool = False,
        temperature: float | None = None,
    ) -> str:
        if self.provider == "groq":
            return self._groq_chat_completion(
                system_prompt, user_prompt, max_tokens, model, json_mode, temperature
            )
        if self.provider == "gemini":
            return self._gemini_chat_completion(
                system_prompt, user_prompt, model, temperature
            )
        raise RuntimeError("No active LLM provider is configured.")

    @staticmethod
    def _strip_reasoning(text: str) -> str:
        """Remove any <think>...</think> reasoning trace a hybrid-reasoning model
        (e.g. Qwen 3) might emit, so only the final answer remains."""
        if not text:
            return text
        cleaned = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL | re.IGNORECASE)
        # Drop a dangling unclosed <think> opener too.
        cleaned = re.sub(r"<think>.*$", "", cleaned, flags=re.DOTALL | re.IGNORECASE)
        return cleaned.strip()

    @staticmethod
    def _env_enabled(name: str) -> bool:
        """Truthy check for an opt-in feature flag env var (default off)."""
        return (os.getenv(name) or "0").strip().lower() in ("1", "true", "yes", "on")

    @staticmethod
    def _is_rate_limit(exc: Exception) -> bool:
        text = str(exc).lower()
        return (
            "quota" in text
            or "rate limit" in text
            or "429" in text
            or "resourceexhausted" in text
            or "too many requests" in text
        )

    @staticmethod
    def _format_llm_warning(exc: Exception) -> str:
        text = str(exc).lower()
        if (
            "quota" in text
            or "rate limit" in text
            or "429" in text
            or "resourceexhausted" in text
            or "too many requests" in text
        ):
            return "LLM quota or rate limit reached."
        if "timeout" in text:
            return "LLM request timed out."
        if "unauthorized" in text or "401" in text or "403" in text:
            return "LLM authentication or provider access failed."
        return "LLM request failed."

    def _groq_chat_completion(
        self,
        system_prompt: str,
        user_prompt: str,
        max_tokens: int,
        model: str | None = None,
        json_mode: bool = False,
        temperature: float | None = None,
    ) -> str:
        assert self.session is not None
        assert self.groq_api_key is not None

        target_model = model or self.groq_model
        body: dict = {
            "model": target_model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            # Deterministic by default (temperature 0); callers that sample for
            # self-consistency pass an explicit temperature > 0 so repeated calls
            # actually differ (and averaging reduces variance).
            "temperature": 0 if temperature is None else max(0.0, min(2.0, float(temperature))),
            "max_tokens": max_tokens,
        }
        # Qwen 3 on Groq is a hybrid-reasoning model. Disable its <think> traces
        # so scoring output is clean and parseable — mirrors the assessment
        # generator (assessment.controller.ts).
        if "qwen" in target_model.lower():
            body["reasoning_effort"] = "none"
        if json_mode:
            body["response_format"] = {"type": "json_object"}

        response = self.session.post(
            f"{self.groq_base_url}/chat/completions",
            headers={
                "Authorization": f"Bearer {self.groq_api_key}",
                "Content-Type": "application/json",
            },
            json=body,
            timeout=self.request_timeout,
        )
        response.raise_for_status()

        payload = response.json()
        choices = payload.get("choices") or []
        if not choices:
            raise ValueError("Groq returned no choices.")

        message = choices[0].get("message") or {}
        content = message.get("content", "")
        if isinstance(content, str):
            return self._strip_reasoning(content)
        if isinstance(content, list):
            parts = []
            for item in content:
                if isinstance(item, dict):
                    text = item.get("text")
                    if text:
                        parts.append(str(text))
            return self._strip_reasoning("\n".join(parts))
        return self._strip_reasoning(str(content))

    def _gemini_chat_completion(
        self,
        system_prompt: str,
        user_prompt: str,
        model: str | None = None,
        temperature: float | None = None,
    ) -> str:
        target = self.model
        if model and model != self.gemini_model:
            import google.generativeai as genai

            gen_config = (
                {"temperature": 0, "top_k": 1}
                if temperature is None
                else {"temperature": max(0.0, min(2.0, float(temperature)))}
            )
            target = genai.GenerativeModel(model, generation_config=gen_config)
        elif temperature is not None:
            # The default model is built at temperature 0 in __init__; build a
            # per-call model so self-consistency sampling actually varies.
            import google.generativeai as genai

            target = genai.GenerativeModel(
                self.gemini_model,
                generation_config={"temperature": max(0.0, min(2.0, float(temperature)))},
            )
        assert target is not None
        prompt = (
            f"System instructions:\n{system_prompt}\n\n"
            f"User request:\n{user_prompt}"
        )
        response = target.generate_content(
            prompt,
            request_options={"timeout": self.request_timeout},
        )
        return response.text.strip()

    def _relevance_completion(
        self, system_prompt: str, user_prompt: str, temperature: float | None = None
    ) -> str:
        """Run the relevance judge, preferring the optional heavyweight model
        and falling back to the default model on rate-limit/quota errors."""
        if self.relevance_model:
            try:
                return self._chat_completion(
                    system_prompt, user_prompt, max_tokens=220,
                    model=self.relevance_model, json_mode=True, temperature=temperature,
                )
            except Exception as exc:
                if self._is_rate_limit(exc):
                    logger.warning(
                        "Relevance model '%s' rate-limited; falling back to default model '%s'.",
                        self.relevance_model,
                        self.groq_model if self.provider == "groq" else self.gemini_model,
                    )
                    return self._chat_completion(
                        system_prompt, user_prompt, max_tokens=220, json_mode=True,
                        temperature=temperature,
                    )
                raise
        return self._chat_completion(
            system_prompt, user_prompt, max_tokens=220, json_mode=True,
            temperature=temperature,
        )

    @staticmethod
    def _parse_relevance(raw: str) -> tuple[int, str] | None:
        """Parse the relevance response. Prefer JSON {"score","justification"};
        fall back to the first integer. Returns (score, justification) or None."""
        if not raw:
            return None
        match = re.search(r"\{.*\}", raw, re.DOTALL)
        if match:
            try:
                obj = json.loads(match.group())
                if isinstance(obj, dict) and "score" in obj:
                    score = int(round(float(obj["score"])))
                    justification = str(obj.get("justification", "")).strip()
                    return score, justification
            except (ValueError, TypeError, json.JSONDecodeError):
                pass
        int_match = re.search(r"\d+", raw)
        if int_match:
            return int(int_match.group()), ""
        return None

    # ── Per-criterion relevance (richer rubric + optional self-consistency) ──
    _RELEVANCE_CRITERIA = ("relevance", "specificity", "correctness", "structure")

    def _relevance_samples(self) -> int:
        """How many times to sample the relevance judge (self-consistency).
        Opt-in via INTERVIEW_RELEVANCE_SAMPLES (default 1); clamped to 1..5."""
        try:
            n = int(os.getenv("INTERVIEW_RELEVANCE_SAMPLES") or "1")
        except ValueError:
            n = 1
        return max(1, min(5, n))

    def _relevance_temperature(self) -> float:
        """Sampling temperature used ONLY when self-consistency samples > 1.
        Configurable via INTERVIEW_RELEVANCE_TEMPERATURE (default 0.3, clamp 0..1).
        A value > 0 is what makes repeated samples actually differ so averaging
        reduces variance; a single sample stays deterministic (temperature 0)."""
        try:
            t = float(os.getenv("INTERVIEW_RELEVANCE_TEMPERATURE") or "0.3")
        except ValueError:
            t = 0.3
        return max(0.0, min(1.0, t))

    @classmethod
    def _parse_relevance_criteria(cls, raw: str):
        """Parse per-criterion relevance JSON → {criteria, overall, justification},
        or None if unparseable. Falls back to a single integer (legacy format)."""
        if not raw:
            return None
        match = re.search(r"\{.*\}", raw, re.DOTALL)
        if match:
            try:
                obj = json.loads(match.group())
                if isinstance(obj, dict):
                    criteria = {}
                    for key in cls._RELEVANCE_CRITERIA:
                        if key in obj:
                            try:
                                criteria[key] = max(0, min(10, int(round(float(obj[key])))))
                            except (ValueError, TypeError):
                                pass
                    overall = None
                    for key in ("overall", "score"):
                        if key in obj:
                            try:
                                overall = max(0, min(10, int(round(float(obj[key])))))
                                break
                            except (ValueError, TypeError):
                                pass
                    if overall is None and criteria:
                        overall = int(round(sum(criteria.values()) / len(criteria)))
                    if overall is not None:
                        return {
                            "criteria": criteria,
                            "overall": overall,
                            "justification": str(obj.get("justification", "")).strip(),
                        }
            except (ValueError, TypeError, json.JSONDecodeError):
                pass
        int_match = re.search(r"\d+", raw)
        if int_match:
            return {"criteria": {}, "overall": int(int_match.group()), "justification": ""}
        return None

    @classmethod
    def _format_relevance_justification(cls, criteria: dict, justification: str) -> str:
        labels = {
            "relevance": "Relevance", "specificity": "Specificity",
            "correctness": "Correctness", "structure": "Structure",
        }
        parts = [f"{labels[k]} {criteria[k]}/10" for k in cls._RELEVANCE_CRITERIA if k in criteria]
        prefix = " | ".join(parts)
        if prefix and justification:
            return f"{prefix} — {justification}"
        return justification or prefix

    def summarize_result(self, text: str) -> dict[str, object]:
        cleaned = (text or "").strip()
        if not cleaned:
            return {
                "value": "No answer was recorded for this question.",
                "degraded": False,
                "warning": None,
            }
        system_prompt = (
            "You are a professional hiring analyst summarizing a candidate's spoken "
            "answer in a job interview. Write 2-3 crisp, neutral sentences in the "
            "third person that capture what the candidate actually said: the key "
            "points, any concrete examples or skills mentioned, and the depth of the "
            "answer. Be faithful to the transcript — never invent details or opinions, "
            "and do not comment on grammar or accent. If the answer is vague or empty, "
            "say so plainly."
        )
        user_prompt = (
            "Candidate answer transcript:\n"
            f"\"\"\"{cleaned}\"\"\"\n\n"
            "Return only the summary (no preamble, no headings)."
        )

        try:
            return {
                "value": self._chat_completion(system_prompt, user_prompt, max_tokens=220),
                "degraded": False,
                "warning": None,
            }
        except Exception as exc:
            logger.error(
                "%s summarize failed: %s",
                (self.provider or "llm").upper(),
                exc,
            )
            return {
                "value": SUMMARY_FALLBACK_TEXT,
                "degraded": True,
                "warning": self._format_llm_warning(exc),
            }

    def summarize(self, text: str) -> str:
        return str(self.summarize_result(text)["value"])

    def english_score(self, text: str) -> float:
        system_prompt = (
            "You assess spoken English in job-interview transcripts. Score the "
            "candidate's English from 0 to 10 based on grammar, clarity, "
            "vocabulary, coherence, and fluency that can be inferred from the "
            "transcript alone. Return only one number. Use decimals when useful."
        )
        user_prompt = (
            "Interview transcript:\n"
            f"\"\"\"{text}\"\"\"\n\n"
            "Return only one number from 0 to 10."
        )

        try:
            raw = self._chat_completion(system_prompt, user_prompt, max_tokens=20)
            match = re.search(r"\d+(?:\.\d+)?", raw)
            if match:
                score = float(match.group())
                return max(0.0, min(10.0, score))
            logger.warning(
                "%s english_score returned no numeric value in: '%s'. Using fallback 5.",
                (self.provider or "llm").upper(),
                raw,
            )
            return ENGLISH_FALLBACK_SCORE
        except Exception as exc:
            logger.error(
                "%s english_score failed: %s. Using fallback 5.",
                (self.provider or "llm").upper(),
                exc,
            )
            return ENGLISH_FALLBACK_SCORE

    def relevance_check_result(
        self,
        text: str,
        question: str,
        job_context: dict | None = None,
        key_points: str | None = None,
    ) -> dict[str, object]:
        system_prompt = (
            "You are an expert technical interviewer scoring a candidate's answer to "
            "an interview question for a specific role. Rate EACH criterion 0-10:\n"
            "  relevance   = directly addresses the question and the role's skills;\n"
            "  specificity = concrete detail and examples vs vague generalities;\n"
            "  correctness = technically accurate, no obvious errors;\n"
            "  structure   = clear, organized, reasonably complete answer.\n"
            "Then give an overall 0-10 (10 = excellent, on-topic, role-aligned; "
            "0 = off-topic, empty, or no usable answer). Judge CONTENT only — ignore "
            "grammar, accent, and speaking style. Respond ONLY with a JSON object: "
            '{"relevance":<0-10>,"specificity":<0-10>,"correctness":<0-10>,'
            '"structure":<0-10>,"overall":<0-10>,"justification":"<one short sentence>"}.'
        )

        # Fix #3 (opt-in): abstract scale-calibration anchor. Describes answer
        # QUALITIES, not a domain answer, so it calibrates without topical leakage.
        if self._env_enabled("INTERVIEW_RELEVANCE_ANCHORS"):
            system_prompt += (
                "\nCalibration (illustrative only): a precise answer with concrete "
                "examples and correct technical detail → ~9/10; a vague, generic "
                "answer with no specifics → ~3/10; an off-topic or empty answer → 0/10."
            )

        # Fix #2 (opt-in): reference grounding. Only changes the prompt when an
        # answer key is actually supplied — otherwise this block is skipped and
        # the prompt is byte-identical to the default.
        if key_points:
            system_prompt += (
                " A reference list of key points a strong answer should cover is "
                "provided; award correctness and specificity for covering these points "
                "accurately, and do not penalize valid points outside the list."
            )

        job_block = ""
        if job_context:
            job_block = (
                "Role context:\n"
                f"Title: {job_context.get('title', '')}\n"
                f"Description: {job_context.get('description', '')}\n"
                f"Required skills: {job_context.get('skills', '')}\n"
                f"Requirements: {job_context.get('requirements', '')}\n\n"
            )

        key_points_block = ""
        if key_points:
            key_points_block = (
                "Expected key points a strong answer should cover:\n"
                f"{key_points}\n\n"
            )

        user_prompt = (
            f"{job_block}"
            f"Interview question:\n\"{question}\"\n\n"
            f"{key_points_block}"
            f"Candidate answer:\n\"{text}\"\n\n"
            "Return only the JSON object."
        )

        # Self-consistency: sample N times (default 1) and average to cut variance.
        # Sampling only helps if the calls actually differ, so use temperature > 0
        # when N > 1; a single sample stays deterministic (temperature 0) — the
        # current default behavior, byte-for-byte.
        n_samples = self._relevance_samples()
        sample_temp = self._relevance_temperature() if n_samples > 1 else None
        parsed_list = []
        last_exc = None
        for _ in range(n_samples):
            try:
                raw = self._relevance_completion(
                    system_prompt, user_prompt, temperature=sample_temp
                )
                parsed = self._parse_relevance_criteria(raw)
                if parsed is not None:
                    parsed_list.append(parsed)
            except Exception as exc:
                last_exc = exc

        if parsed_list:
            overall = int(round(sum(p["overall"] for p in parsed_list) / len(parsed_list)))
            agg: dict = {}
            for key in self._RELEVANCE_CRITERIA:
                vals = [p["criteria"][key] for p in parsed_list if key in p["criteria"]]
                if vals:
                    agg[key] = int(round(sum(vals) / len(vals)))
            justification = next((p["justification"] for p in parsed_list if p["justification"]), "")
            return {
                "value": max(0, min(10, overall)),
                "degraded": False,
                "warning": None,
                "justification": self._format_relevance_justification(agg, justification),
                "criteria": agg,
            }

        if last_exc is not None:
            logger.error(
                "%s relevance_check failed: %s. Using fallback 5.",
                (self.provider or "llm").upper(),
                last_exc,
            )
            return {
                "value": RELEVANCE_FALLBACK_SCORE,
                "degraded": True,
                "warning": self._format_llm_warning(last_exc),
                "justification": "",
                "criteria": {},
            }

        logger.warning(
            "%s relevance_check returned no parseable score. Using fallback 5.",
            (self.provider or "llm").upper(),
        )
        return {
            "value": RELEVANCE_FALLBACK_SCORE,
            "degraded": True,
            "warning": "LLM returned an invalid relevance score.",
            "justification": "",
            "criteria": {},
        }

    def expected_key_points(
        self, question: str, job_context: dict | None = None
    ) -> str | None:
        """Fix #2 (opt-in): generate a short answer key (3-5 bullets a strong
        answer should cover) to ground the relevance judge. Returns None when the
        feature is disabled OR on any error, so callers transparently fall back to
        un-grounded judging. Gated behind INTERVIEW_RELEVANCE_KEYPOINTS (default off)
        — the env check short-circuits BEFORE any network call."""
        if not self._env_enabled("INTERVIEW_RELEVANCE_KEYPOINTS"):
            return None

        system_prompt = (
            "You are a senior technical interviewer. For the given role and interview "
            "question, list 3-5 concise bullet points that a STRONG answer should cover. "
            "Output only the bullets, no preamble. Do NOT answer the question yourself; "
            "only list what a good answer must address."
        )
        job_block = ""
        if job_context:
            job_block = (
                "Role context:\n"
                f"Title: {job_context.get('title', '')}\n"
                f"Required skills: {job_context.get('skills', '')}\n"
                f"Requirements: {job_context.get('requirements', '')}\n\n"
            )
        user_prompt = (
            f"{job_block}"
            f"Interview question:\n\"{question}\"\n\n"
            "List 3-5 key points (bullets only)."
        )
        try:
            result = self._chat_completion(system_prompt, user_prompt, max_tokens=180)
            return (result or "").strip() or None
        except Exception as exc:
            logger.warning("expected_key_points failed (non-fatal): %s", exc)
            return None

    def relevance_check(self, text: str, question: str, job_context: dict | None = None) -> int:
        return int(self.relevance_check_result(text, question, job_context)["value"])

    def overall_evaluation(
        self, answers: list[dict], job_context: dict | None = None
    ) -> str:
        """Produce a concise, professional hiring evaluation of the whole
        interview from the per-question summaries + relevance scores. Returns a
        structured plain-text report, or "" on failure (non-fatal)."""
        usable = [a for a in (answers or []) if (a.get("summary") or "").strip()]
        if not usable:
            return ""

        per_q_lines = []
        for a in answers or []:
            rel = a.get("relevance")
            rel_str = f"{rel}/10" if isinstance(rel, (int, float)) else "n/a"
            per_q_lines.append(
                f"Q{a.get('index', '?')}: {a.get('question', '').strip()}\n"
                f"  Answer: {(a.get('summary') or '').strip()}\n"
                f"  Relevance: {rel_str}"
                + (f" — {a.get('justification').strip()}" if a.get("justification") else "")
            )
        answers_block = "\n".join(per_q_lines)

        role_block = ""
        if job_context:
            role_block = (
                "Role being hired for:\n"
                f"Title: {job_context.get('title', '')}\n"
                f"Required skills: {job_context.get('skills', '')}\n"
                f"Requirements: {job_context.get('requirements', '')}\n\n"
            )

        system_prompt = (
            "You are a senior hiring manager writing a concise, professional "
            "evaluation of a candidate's AI video interview for a specific role. "
            "Base your judgement ONLY on the per-question answer summaries and "
            "relevance scores provided — do not invent facts, and ignore grammar, "
            "accent, or speaking style. Be specific, objective, and balanced.\n"
            "Respond as plain text using EXACTLY these four labelled lines:\n"
            "Overall: <2-3 sentences on how well the candidate fits the role>\n"
            "Strengths: <concrete strengths shown, comma-separated; or 'None evident'>\n"
            "Concerns: <concrete gaps or weak answers, comma-separated; or 'None significant'>\n"
            "Recommendation: <one of: Strong hire | Hire | Lean hire | Further interview needed | "
            "Do not advance> - <one short reason>"
        )
        user_prompt = (
            f"{role_block}"
            f"Per-question results:\n{answers_block}\n\n"
            "Write the evaluation now, using only the four labelled lines."
        )

        try:
            text = self._chat_completion(system_prompt, user_prompt, max_tokens=450)
            return (text or "").strip()
        except Exception as exc:
            logger.error(
                "%s overall_evaluation failed: %s",
                (self.provider or "llm").upper(),
                exc,
            )
            return ""
