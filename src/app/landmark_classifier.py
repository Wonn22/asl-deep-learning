from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import torch

from src.app.classifier import ROOT, Prediction
from src.v3.landmarks import landmark_features, load_mlp

LANDMARK_MODEL_ID = "landmark_mlp"
DEFAULT_CHECKPOINT = ROOT / "models" / "landmark_mlp.pt"


class LandmarkClassifier:
    """Letter classifier on MediaPipe hand landmarks. Output covers the same 27 classes as the CNNs;
    'nothing' (a frame with no hand) is never predicted because the app only classifies detected hands."""

    model_id = LANDMARK_MODEL_ID

    def __init__(self, checkpoint: Path | str | None = None):
        self.path = Path(checkpoint) if checkpoint else DEFAULT_CHECKPOINT
        self.model, payload = load_mlp(self.path)
        self.with_distances = bool(payload["config"]["with_distances"])
        mapping = json.loads((ROOT / "models" / "class_mapping.json").read_text(encoding="utf-8-sig"))
        self.class_names = [row["display_name"] for row in sorted(mapping["classes"], key=lambda row: row["class_id"])]
        self._columns = [self.class_names.index(name) for name in payload["class_names"]]

    def predict_landmarks(self, landmarks: np.ndarray, handedness: str | None, frame_width: int, frame_height: int) -> Prediction:
        """handedness is MediaPipe's label on the unmirrored frame; 'Left' mirrors the hand to a canonical right hand."""
        started = time.perf_counter()
        features = landmark_features(landmarks, 1 if handedness == "Left" else 0, frame_width / frame_height, self.with_distances)
        with torch.inference_mode():
            small = torch.softmax(self.model(torch.from_numpy(features)[None]), dim=1)[0]
        probabilities = torch.zeros(len(self.class_names))
        probabilities[self._columns] = small
        index = int(probabilities.argmax())
        return Prediction(probabilities, self.class_names[index], float(probabilities[index]),
                          (time.perf_counter() - started) * 1000.0)
