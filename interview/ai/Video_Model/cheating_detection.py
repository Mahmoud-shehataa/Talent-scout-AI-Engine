"""
Ai/Video_Model/cheating_detection.py

Detects gaze cheating in interview videos using the MediaPipe Tasks
FaceLandmarker (478 landmarks incl. irises) and iris landmark tracking.
"""

import cv2
import asyncio
import logging
from pathlib import Path

logger = logging.getLogger(__name__)

# Bundled MediaPipe Tasks model (478 face landmarks incl. irises). Sits next to
# this module so it ships with the repo like the other Video_Model checkpoints.
_MODEL_PATH = Path(__file__).with_name("face_landmarker.task")


def _load_face_landmarker_factory():
    """Build a factory that creates MediaPipe Tasks FaceLandmarker instances.

    We use the Tasks API instead of the legacy ``mp.solutions.face_mesh``:
    mediapipe 0.10.30+ ships a Tasks-only wheel on Windows with no ``solutions``
    module (which raised ``module 'mediapipe' has no attribute 'solutions'`` on
    every video), and the older wheels that still have it pin ``protobuf<5``,
    conflicting with the rest of the stack (grpcio/genai need ``protobuf>=5``).
    The Tasks FaceLandmarker exposes the same 478 landmarks and works with
    protobuf 5.x.

    Returns a callable that builds a fresh FaceLandmarker (VIDEO mode), or
    ``None`` when mediapipe or the model asset is unavailable so gaze analysis
    degrades gracefully instead of raising per video.
    """
    try:
        from mediapipe.tasks import python as mp_python
        from mediapipe.tasks.python import vision
    except ImportError as exc:
        logger.warning(
            "MediaPipe Tasks unavailable (%s); gaze-based cheating detection "
            "is disabled.", exc,
        )
        return None

    if not _MODEL_PATH.exists():
        logger.warning(
            "Face landmarker model missing at %s; gaze-based cheating detection "
            "is disabled. Download face_landmarker.task from https://storage."
            "googleapis.com/mediapipe-models/face_landmarker/face_landmarker/"
            "float16/1/face_landmarker.task", _MODEL_PATH,
        )
        return None

    def _make_landmarker():
        options = vision.FaceLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=str(_MODEL_PATH)),
            running_mode=vision.RunningMode.VIDEO,
            num_faces=1,
        )
        return vision.FaceLandmarker.create_from_options(options)

    return _make_landmarker


_FACE_LANDMARKER_FACTORY = _load_face_landmarker_factory()


class CheatingDetection:
    """
    Detects if a candidate was looking away from the camera for more than 3
    consecutive seconds during the interview.

    Returns:
        1  — gaze was centered (no cheating detected)
        0  — cheating detected (candidate looked away for >= 3 seconds)
       -1  — video could not be opened
    """

    _LEFT_EYE   = [33, 133]
    _RIGHT_EYE  = [362, 263]
    _LEFT_IRIS  = 468
    _RIGHT_IRIS = 473

    _NON_CENTER_THRESHOLD = 3.0
    _CENTER_CONFIRM_TIME  = 0.5
    _GAZE_CENTER_LOW      = 0.35
    _GAZE_CENTER_HIGH     = 0.65

    async def detect_gaze_cheating_async(self, video_path: str) -> int:
        """Analyse gaze frame-by-frame. Returns 0 (cheating) or 1 (ok).

        Returns 1 (neutral) when the MediaPipe FaceLandmarker is unavailable so
        a missing model / mediapipe build degrades gracefully instead of raising.
        """
        if _FACE_LANDMARKER_FACTORY is None:
            return 1

        import mediapipe as mp

        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            logger.error(f"Could not open video: {video_path}")
            return -1

        fps         = int(cap.get(cv2.CAP_PROP_FPS)) or 30
        frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))

        non_center_time = 0.0
        center_counter  = 0.0
        cheating        = False
        frame_idx       = 0
        last_ts_ms      = -1

        landmarker = _FACE_LANDMARKER_FACTORY()
        try:
            while cap.isOpened():
                ret, frame = cap.read()
                if not ret:
                    break

                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
                # VIDEO mode requires strictly-increasing timestamps.
                ts_ms = max(int(frame_idx * 1000 / fps), last_ts_ms + 1)
                last_ts_ms = ts_ms
                frame_idx += 1
                results = landmarker.detect_for_video(mp_image, ts_ms)

                if results.face_landmarks:
                    lm = results.face_landmarks[0]
                    l_iris_x = int(lm[self._LEFT_IRIS].x  * frame_width)
                    r_iris_x = int(lm[self._RIGHT_IRIS].x * frame_width)
                    l_left   = int(lm[self._LEFT_EYE[0]].x  * frame_width)
                    l_right  = int(lm[self._LEFT_EYE[1]].x  * frame_width)
                    r_left   = int(lm[self._RIGHT_EYE[0]].x * frame_width)
                    r_right  = int(lm[self._RIGHT_EYE[1]].x * frame_width)

                    if self._is_centered(l_iris_x, l_left, l_right) and \
                       self._is_centered(r_iris_x, r_left, r_right):
                        center_counter  += 1 / fps
                        if center_counter >= self._CENTER_CONFIRM_TIME:
                            non_center_time = 0.0
                    else:
                        center_counter   = 0.0
                        non_center_time += 1 / fps
                        if non_center_time >= self._NON_CENTER_THRESHOLD:
                            cheating = True
                            break
                else:
                    center_counter   = 0.0
                    non_center_time += 1 / fps
                    if non_center_time >= self._NON_CENTER_THRESHOLD:
                        cheating = True
                        break

                await asyncio.sleep(0)
        finally:
            cap.release()
            landmarker.close()

        logger.info(f"Cheating detection result for {video_path}: cheating={cheating}")
        return 0 if cheating else 1

    def _is_centered(self, iris_x: int, eye_left: int, eye_right: int) -> bool:
        """Return True if the iris is within the centered gaze zone."""
        eye_width = eye_right - eye_left
        if eye_width == 0:
            return False
        rel = (iris_x - eye_left) / eye_width
        return self._GAZE_CENTER_LOW < rel < self._GAZE_CENTER_HIGH

    async def detect_faces_async(self, video_path: str) -> dict:
        """Sample frames and count faces to flag a likely second person (>= 2 faces)
        or an absent candidate (no face for most of the answer).

        Uses OpenCV's Haar cascade (not mediapipe) so it works regardless of the
        mediapipe build. Returns {"multi_face": bool, "no_face": bool, "max_faces": int};
        thresholds are conservative so a single dropped frame can't cause a false positive.
        """
        face_cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        )

        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            logger.error("Could not open video for face count: %s", video_path)
            return {"multi_face": False, "no_face": False, "max_faces": 0}

        fps = int(cap.get(cv2.CAP_PROP_FPS)) or 30
        sample_every = max(1, fps // 2)  # ~2 frames per second

        frame_idx = sampled = none_frames = multi_frames = max_faces = 0
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break
            if frame_idx % sample_every == 0:
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                faces = face_cascade.detectMultiScale(
                    gray, scaleFactor=1.1, minNeighbors=6, minSize=(60, 60)
                )
                n = len(faces)
                max_faces = max(max_faces, n)
                if n == 0:
                    none_frames += 1
                elif n >= 2:
                    multi_frames += 1
                sampled += 1
            frame_idx += 1
            await asyncio.sleep(0)

        cap.release()

        if sampled == 0:
            return {"multi_face": False, "no_face": False, "max_faces": 0}

        flags = {
            "multi_face": multi_frames >= max(2, int(sampled * 0.10)),
            "no_face": none_frames >= int(sampled * 0.60),
            "max_faces": max_faces,
        }
        logger.info("Face count for %s: %s", video_path, flags)
        return flags
