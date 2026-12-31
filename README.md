# Talent Scout AI Engine

![Python](https://img.shields.io/badge/python-3.11%20%7C%203.13-blue)
![FastAPI](https://img.shields.io/badge/FastAPI-009688)
![License](https://img.shields.io/badge/license-MIT-green)

An AI backend for recruiting that does two jobs: **screen CVs against a job description**, and **analyze recorded video interviews** for English proficiency, personality traits and cheating signals.

## Table of Contents

- [Description](#description)
- [Project Structure](#project-structure)
- [Installation](#installation)
- [Configuration](#configuration)
- [Usage](#usage)
- [Tests](#tests)
- [Docker](#docker)
- [Contributing](#contributing)
- [Credits](#credits)
- [License](#license)

## Description

Reviewing hundreds of CVs and interview recordings by hand is slow and inconsistent. This engine automates the first pass and gives recruiters a transparent score they can tune.

It is made of two independent FastAPI services:

| Service | Entry point | Default port | Purpose |
|---|---|---|---|
| **Screening engine** | `worker.py` (`api.py`) | 8000 | Scores a CV against a job description |
| **Interview engine** | `interview_worker.py` (`interview/api.py`) | 8001 | Manages jobs, candidates and HR users, and scores interview answers |

**Screening** combines three weighted signals (weights live in `agents/screening/config/scoring.yaml`):
- Semantic match between CV and JD, using sentence-transformers with an optional cross-encoder re-ranker. It runs on local open models, so it is free to run.
- Skills match, with aliases defined in `skills_aliases.yml`.
- Experience fit, parsed from the CV.

An optional "Stage-2" step uses a Groq-hosted LLM to polish the result. It is off by default.

**Interview analysis** processes each answer with:
- Speech to text (Whisper / faster-whisper) and English pronunciation and fluency evaluation.
- Personality traits (Big Five) predicted from the transcript.
- Emotion analysis (DeepFace) and cheating detection (MediaPipe gaze/face landmarks).
- An LLM relevance judge that grades how well the answer fits the question.

The final score is content-dominant and configurable through `INTERVIEW_W_*` variables. Traits and emotion are informational by default. This keeps scoring fairer for non-native speakers.

**Tech stack:** Python, FastAPI, SQLAlchemy (async, PostgreSQL), PyTorch, TensorFlow, Hugging Face Transformers, spaCy, Groq, MinIO, Docker.

## Project Structure

```
.
├── api.py                  # Screening API (port 8000)
├── worker.py               # Screening server launcher
├── agents/screening/       # CV parsing, skills/experience extraction, scoring
│   ├── pipeline/
│   └── config/             # scoring.yaml, skills_aliases.yml
├── interview/              # Interview API (port 8001)
│   ├── ai/                 # Audio, text (personality) and video models
│   ├── hr/  job/  user/    # Routes, schemas and services
│   └── db/                 # SQLAlchemy models
├── interview_worker.py     # Interview server launcher
├── models_data/            # Fine-tuning notebooks
├── scripts/                # Maintenance scripts
├── tests/
├── requirements.txt            # Screening dependencies
├── requirements-interview.txt  # Interview dependencies (heavy)
├── Dockerfile / Dockerfile.interview
└── .env.example
```

## Installation

**Prerequisites:** Python 3.11+ (3.13 is supported by the interview requirements), `pip`, and `ffmpeg` for the interview engine. The interview engine also needs PostgreSQL and MinIO.

```bash
git clone https://github.com/Mahmoud-shehataa/Talent-scout-AI-Engine.git
cd Talent-scout-AI-Engine

python -m venv .venv
# Windows: .venv\Scripts\activate    macOS/Linux: source .venv/bin/activate
```

**Screening engine**

```bash
pip install -r requirements.txt
python -m spacy download en_core_web_sm   # spaCy model; skip if the code reports it is already available
```

**Interview engine** (large download: PyTorch, TensorFlow, etc.)

```bash
pip install -r requirements-interview.txt
pip install --no-deps facenet-pytorch==2.6.0   # needs --no-deps because of a stale Pillow cap
```

## Configuration

Copy the template and fill in your values:

```bash
cp .env.example .env
```

**Never commit `.env`.** It is git-ignored because it holds secrets.

| Variable | Purpose |
|---|---|
| `AI_ENGINE_HOST`, `AI_ENGINE_PORT`, `AI_ENGINE_RELOAD` | Server bind address, port and auto-reload |
| `INTERNAL_API_KEY` | Key clients must send in the header to call protected endpoints |
| `FALLBACK_MODEL`, `ENABLE_CROSS_ENCODER`, `CROSS_ENCODER_MODEL`, `AI_LOCAL_MODELS_ONLY`, `SEMANTIC_BI_WEIGHT`, `SEMANTIC_CROSS_WEIGHT` | Semantic ranking models and weights |
| `GROQ_API_KEY`, `GROQ_MODEL`, `STAGE2_POLISH_WITH_LLM`, `GROQ_*` | Optional LLM polish and interview LLM |
| `INTERVIEW_W_RELEVANCE / ENGLISH / TRAITS / EMOTION` | Interview score weights (renormalized to sum to 1) |
| `INTERVIEW_CHEATING_PENALTY` | Score multiplier when cheating is detected |
| `INTERVIEW_RELEVANCE_*` | Relevance judge options (samples, temperature, key points, anchors) |
| `MINIO_ENDPOINT` | Where interview videos are stored |

See comments in [.env.example](.env.example) for details and defaults.

## Usage

Start the services:

```bash
python worker.py             # Screening engine  -> http://localhost:8000
python interview_worker.py   # Interview engine  -> http://localhost:8001
```

Interactive API docs (Swagger UI) are available at `/docs` on each service.

### Screening endpoints

| Method | Path | Description |
|---|---|---|
| GET | `/health` | Health check |
| POST | `/v1/resume/analyze` | Score one CV against a job description (requires the internal API key) |

Example request body for `/v1/resume/analyze`:

```json
{
  "runId": "run-1",
  "itemId": "item-1",
  "resumeUrl": "https://example.com/cv.pdf",
  "jobTitle": "Backend Engineer",
  "jobDescription": "Python, FastAPI, PostgreSQL, 3+ years...",
  "roleProfile": "custom",
  "weights": { "semantic_weight": 0.6, "skills_weight": 0.25, "experience_weight": 0.15 }
}
```

The exact header name for the key is defined in `api.py` (`get_internal_api_key`). Check the Swagger UI for the full request and response schemas.

### Interview endpoints

| Group | Examples |
|---|---|
| `/hr` | `POST /hr/create`, `POST /hr/login`, `POST /hr/get_user_scores` |
| `/job` | `POST /job/create_job`, `POST /job/sync_questions`, `GET /job/get_jobs`, `GET /job/get_job_info` |
| `/user` | `POST /user/create-user`, `PUT /user/upload-CV`, `POST /user/upload-video`, `PUT /user/{user_id}/status` |
| — | `GET /health` |

## Tests

```bash
pip install pytest
pytest
```

Tests live in [tests/](tests/) and are configured by [pytest.ini](pytest.ini).

## Docker

```bash
# Screening engine (port 8000)
docker build -t talent-scout-screening .
docker run --env-file .env -p 8000:8000 talent-scout-screening

# Interview engine (port 8001)
docker build -f Dockerfile.interview -t talent-scout-interview .
docker run --env-file .env -p 8001:8001 talent-scout-interview
```

The interview image expects PostgreSQL and MinIO to be reachable (for example via docker-compose).

## Contributing

Contributions are welcome.

1. Fork the repository and create a branch: `git checkout -b feature/my-change`
2. Make your changes and add tests where it makes sense.
3. Run `pytest` and make sure it passes.
4. Open a pull request describing what changed and why.

Please never commit secrets, `.env` files or personal data such as real CVs.

## Credits

Created by [Mahmoud Shehata](https://github.com/Mahmoud-shehataa).

Built with [FastAPI](https://fastapi.tiangolo.com/), [Sentence-Transformers](https://www.sbert.net/), [OpenAI Whisper](https://github.com/openai/whisper), [DeepFace](https://github.com/serengil/deepface), [MediaPipe](https://developers.google.com/mediapipe) and [Groq](https://groq.com/).

## License

Released under the [MIT License](LICENSE).
