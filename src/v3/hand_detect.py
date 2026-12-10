from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

DETECTION_CONFIDENCE = 0.2
HAND_CODES = {"Right": 0, "Left": 1}


@dataclass(frozen=True)
class HandResult:
    landmarks: np.ndarray
    handedness: int
    bbox: tuple[int, int, int, int]


def create_landmarker(model_path: Path):
    from mediapipe.tasks import python as mpp
    from mediapipe.tasks.python import vision
    options = vision.HandLandmarkerOptions(
        base_options=mpp.BaseOptions(model_asset_path=str(model_path)),
        running_mode=vision.RunningMode.IMAGE,
        num_hands=1,
        min_hand_detection_confidence=DETECTION_CONFIDENCE,
        min_hand_presence_confidence=DETECTION_CONFIDENCE,
    )
    return vision.HandLandmarker.create_from_options(options)


def _run(landmarker, rgb: np.ndarray):
    import mediapipe as mp
    res = landmarker.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb)))
    if not res.hand_landmarks:
        return None
    lm = np.array([[p.x, p.y, p.z] for p in res.hand_landmarks[0]], dtype=np.float32)
    name = res.handedness[0][0].category_name if res.handedness and res.handedness[0] else None
    return lm, HAND_CODES.get(name, -1)


def landmarks_bbox(landmarks: np.ndarray, width: int, height: int) -> tuple[int, int, int, int] | None:
    """Same rounding as the app's HandDetector so crops match the live pipeline."""
    xs, ys = landmarks[:, 0] * width, landmarks[:, 1] * height
    bbox = (int(max(0, xs.min())), int(max(0, ys.min())), int(min(width, xs.max() + 1)), int(min(height, ys.max() + 1)))
    return bbox if bbox[2] > bbox[0] and bbox[3] > bbox[1] else None


def detect_hand(landmarker, rgb: np.ndarray) -> HandResult | None:
    """Detect one hand; on a miss retry on a 2x upscale. Normalised coords need no remapping."""
    found = _run(landmarker, rgb)
    if found is None:
        found = _run(landmarker, cv2.resize(rgb, None, fx=2.0, fy=2.0, interpolation=cv2.INTER_CUBIC))
    if found is None:
        return None
    lm, hand = found
    bbox = landmarks_bbox(lm, rgb.shape[1], rgb.shape[0])
    return None if bbox is None else HandResult(lm, hand, bbox)
