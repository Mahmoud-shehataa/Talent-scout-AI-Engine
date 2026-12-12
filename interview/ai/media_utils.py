"""
Ai/media_utils.py

Audio extraction and transcription utilities used by the HR scoring pipeline.
"""

import asyncio
import logging
import os
import subprocess
from pathlib import Path

import numpy as np
import torch
import whisper
from fastapi import HTTPException

from interview.ai.runtime_env import prepare_runtime_environment

logger = logging.getLogger(__name__)

UPLOAD_DIR = Path("uploads")
UPLOAD_DIR.mkdir(exist_ok=True)


class MediaUtils:
    """Static utilities for extracting audio from video and transcribing it."""

    # openai-whisper fallback model (small, English-only)
    _whisper_model = None
    _whisper_model_name = None
    # faster-whisper primary model (large-v3-class, CPU-viable via int8 / CTranslate2)
    _fw_model = None
    _fw_model_name = None

    @staticmethod
    def extract_audio(user_id: int, job_id: int, question_id) -> str:
        """
        Extract the audio track from an uploaded video and save it as WAV.

        Returns:
            Absolute path to the extracted WAV file.

        Raises:
            HTTPException 404 if the source video is not found.
            HTTPException 500 on extraction failure.
        """
        try:
            ffmpeg_exe = prepare_runtime_environment()
            video_path = UPLOAD_DIR / str(job_id) / str(user_id) / "videos" / f"{question_id}.mp4"

            if not video_path.exists():
                raise HTTPException(
                    status_code=404,
                    detail=f"Video file not found: {video_path}",
                )

            audio_dir = UPLOAD_DIR / str(job_id) / str(user_id) / "audios"
            audio_dir.mkdir(parents=True, exist_ok=True)
            audio_path = audio_dir / f"{question_id}.wav"

            command = [
                ffmpeg_exe,
                "-y",
                "-i",
                str(video_path),
                "-vn",
                "-ac",
                "1",
                "-ar",
                "16000",
                "-acodec",
                "pcm_s16le",
                str(audio_path),
            ]
            subprocess.run(command, check=True, capture_output=True, text=True)

            logger.info("Extracted audio: %s", audio_path)
            return str(audio_path)

        except HTTPException:
            raise
        except subprocess.CalledProcessError as exc:
            stderr = (exc.stderr or "").strip()
            logger.error("Audio extraction failed: %s", stderr or exc)
            raise HTTPException(status_code=500, detail=f"Error extracting audio: {stderr or exc}")
        except Exception as exc:
            logger.error("Audio extraction failed: %s", exc)
            raise HTTPException(status_code=500, detail=f"Error extracting audio: {exc}")

    @classmethod
    def _get_whisper_model(cls, device: str):
        model_name = "base.en"
        download_root = (Path(".cache") / "whisper").resolve()
        download_root.mkdir(parents=True, exist_ok=True)
        if cls._whisper_model is None or cls._whisper_model_name != model_name:
            cls._whisper_model = whisper.load_model(
                model_name,
                device=device,
                download_root=str(download_root),
            )
            cls._whisper_model_name = model_name
        return cls._whisper_model

    @classmethod
    def _get_faster_whisper_model(cls, device: str):
        """Load (and cache) the faster-whisper model. Model + compute type are
        env-configurable; default is distil-large-v3 / int8, which is far more
        accurate than base.en on accented speech yet still runs on CPU."""
        from faster_whisper import WhisperModel  # imported lazily so a missing
        # package degrades to the openai-whisper fallback rather than crashing import.

        model_name = os.getenv("INTERVIEW_WHISPER_MODEL") or "distil-large-v3"
        compute_type = os.getenv("INTERVIEW_WHISPER_COMPUTE") or (
            "float16" if device == "cuda" else "int8"
        )
        if cls._fw_model is None or cls._fw_model_name != model_name:
            download_root = (Path(".cache") / "faster-whisper").resolve()
            download_root.mkdir(parents=True, exist_ok=True)
            cls._fw_model = WhisperModel(
                model_name,
                device=device,
                compute_type=compute_type,
                download_root=str(download_root),
            )
            cls._fw_model_name = model_name
        return cls._fw_model

    @staticmethod
    def _load_audio_with_ffmpeg(audio_path: str, sample_rate: int = 16000) -> np.ndarray:
        ffmpeg_exe = prepare_runtime_environment()
        command = [
            ffmpeg_exe,
            "-nostdin",
            "-threads",
            "0",
            "-i",
            audio_path,
            "-f",
            "s16le",
            "-ac",
            "1",
            "-acodec",
            "pcm_s16le",
            "-ar",
            str(sample_rate),
            "-",
        ]
        process = subprocess.run(command, check=True, capture_output=True)
        return np.frombuffer(process.stdout, np.int16).astype(np.float32) / 32768.0

    @staticmethod
    async def transcribe_audio(audio_path: str) -> str:
        """Transcribe an audio file to text. The blocking ASR work is offloaded to
        a worker thread so the engine's event loop stays responsive (e.g. task-status
        polling keeps working) while a slow model transcribes.

        Returns the transcript, or "" on failure.
        """
        loop = asyncio.get_event_loop()
        return await loop.run_in_executor(None, MediaUtils._transcribe_sync, audio_path)

    @staticmethod
    def _transcribe_sync(audio_path: str) -> str:
        try:
            device = "cuda" if torch.cuda.is_available() else "cpu"
            # Load the FULL audio (no pad_or_trim — that capped answers at ~30s).
            # Both backends window long audio into 30s chunks internally, so the
            # entire answer is transcribed.
            audio = MediaUtils._load_audio_with_ffmpeg(audio_path)

            # Primary: faster-whisper (large-v3-class). Falls back to openai-whisper
            # base.en if faster-whisper is unavailable or the model fails to load.
            try:
                fw_model = MediaUtils._get_faster_whisper_model(device)
                segments, _info = fw_model.transcribe(
                    audio,
                    language="en",
                    condition_on_previous_text=False,
                    vad_filter=True,
                )
                transcript = "".join(seg.text for seg in segments)
                logger.info(
                    "Transcribed %s via faster-whisper(%s): %s chars",
                    audio_path,
                    MediaUtils._fw_model_name,
                    len(transcript),
                )
                return transcript
            except Exception as fw_exc:
                logger.warning(
                    "faster-whisper unavailable (%s); falling back to openai-whisper base.en.",
                    fw_exc,
                )

            model = MediaUtils._get_whisper_model(device)
            result = model.transcribe(
                audio,
                fp16=(device == "cuda"),
                language="en",
                condition_on_previous_text=False,
            )
            transcript = result["text"]
            logger.info("Transcribed %s via base.en: %s chars", audio_path, len(transcript))
            return transcript
        except Exception as exc:
            logger.error("Transcription failed for %s: %s", audio_path, exc)
            return ""


# Backward-compat alias so existing code using HelperText still works
HelperText = MediaUtils
