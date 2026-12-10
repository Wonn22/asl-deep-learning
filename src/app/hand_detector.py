from __future__ import annotations

import urllib.request
import time
from dataclasses import dataclass
from pathlib import Path

import mediapipe as mp

TASK_URL = "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task"


@dataclass(frozen=True)
class Handedness:
    category_name: str
    score: float


class HandDetector:
    """Single-hand MediaPipe Tasks detector returning pixel-space xyxy bounds."""
    def __init__(self, model_path: Path | str | None = None):
        self.last_handedness: Handedness | None = None
        self.last_landmarks = None
        default_path = Path(__file__).resolve().parents[2] / "models" / "mediapipe" / "hand_landmarker.task"
        self.model_path = Path(model_path) if model_path else default_path
        if not self.model_path.exists():
            self.model_path.parent.mkdir(parents=True, exist_ok=True)
            print(f"Downloading official MediaPipe hand landmarker model to {self.model_path}")
            urllib.request.urlretrieve(TASK_URL, self.model_path)
        from mediapipe.tasks import python
        from mediapipe.tasks.python import vision
        options = vision.HandLandmarkerOptions(
            base_options=python.BaseOptions(model_asset_path=str(self.model_path)),
            running_mode=vision.RunningMode.VIDEO,
            num_hands=1,
        )
        self._landmarker = vision.HandLandmarker.create_from_options(options)
        self._mp = mp
        self._timestamp_ms = -1

    def detect(self, rgb_frame):
        import numpy as np
        self.last_handedness = None
        self.last_landmarks = None
        image =self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb_frame))
        timestamp_ms = int(time.monotonic() * 1000)
        self._timestamp_ms = max(timestamp_ms, self._timestamp_ms + 1)
        result = self._landmarker.detect_for_video(image, self._timestamp_ms)
        if not result.hand_landmarks:
            return None
        # MediaPipe handedness assumes a mirrored (selfie) image, so labels may be
        # inverted on these unmirrored frames. Display the reported value as-is.
        handedness = getattr(result, "handedness", None)
        if handedness and handedness[0]:
            category = handedness[0][0]
            self.last_handedness = Handedness(category.category_name, float(category.score))
        landmarks = result.hand_landmarks[0]
        self.last_landmarks = np.array([[point.x, point.y, point.z] for point in landmarks], dtype=np.float32)
        height, width = rgb_frame.shape[:2]
        xs = [point.x * width for point in landmarks]
        ys = [point.y * height for point in landmarks]
        bbox = (int(max(0, min(xs))), int(max(0, min(ys))), int(min(width, max(xs) + 1)), int(min(height, max(ys) + 1)))
        if bbox[2] <= bbox[0] or bbox[3] <= bbox[1]:
            return None
        return bbox

    def close(self):
        self._landmarker.close()
