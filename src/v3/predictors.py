from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from src.training.checkpoint import load_checkpoint
from src.v3.common import CLASS_NAMES
from src.v3.landmarks import landmark_features, load_mlp

NUM_CLASSES = len(CLASS_NAMES)


@dataclass
class CropPredictor:
    name: str
    model: torch.nn.Module
    pad: float

    @torch.inference_mode()
    def probs(self, crops: torch.Tensor, device: torch.device) -> np.ndarray:
        return torch.softmax(self.model(crops.to(device)), dim=1).cpu().numpy()


@dataclass
class LandmarkPredictor:
    name: str
    model: torch.nn.Module
    with_distances: bool
    class_names: list[str]

    @torch.inference_mode()
    def probs(self, landmarks: np.ndarray, handedness: np.ndarray, aspect: np.ndarray) -> np.ndarray:
        feats = np.stack([landmark_features(lm, h, a, self.with_distances) for lm, h, a in zip(landmarks, handedness, aspect)])
        small = torch.softmax(self.model(torch.from_numpy(feats)), dim=1).numpy()
        full = np.zeros((len(feats), NUM_CLASSES), np.float32)
        full[:, [CLASS_NAMES.index(c) for c in self.class_names]] = small
        return full


def load_frozen_v2(data_root: Path, model_id: str, device: torch.device) -> torch.nn.Module:
    manifest = json.loads((data_root / "models" / "MANIFEST.json").read_text(encoding="utf-8-sig"))
    entry = manifest["models"][model_id]
    path = data_root / entry["file"]
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != entry["sha256"]:
        raise RuntimeError(f"Frozen checkpoint hash mismatch for {path.name}")
    return load_checkpoint(path, map_location=device)[0].model.to(device).eval()


def load_v3_cnn(path: Path, device: torch.device) -> torch.nn.Module:
    return load_checkpoint(path, map_location=device)[0].model.to(device).eval()


def build_predictors(data_root: Path, device: torch.device, v3_dir: Path):
    """Returns (crop predictors, landmark predictors); the v3 entries are skipped if not trained yet."""
    crop = []
    for model_id, short in (("mobilenet_v3_small", "mnv3"), ("resnet18", "resnet18")):
        net = load_frozen_v2(data_root, model_id, device)
        crop += [CropPredictor(f"v2_{short}@pad{pad}", net, pad) for pad in (0.25, 0.6)]
    landmark = []
    cnn_path = v3_dir / "crop_cnn_v3" / "mobilenet_v3_small_v3.pt"
    if cnn_path.exists():
        net = load_v3_cnn(cnn_path, device)
        crop += [CropPredictor(f"v3_mnv3@pad{pad}", net, pad) for pad in (0.25, 0.4)]
    mlp_path = v3_dir / "landmark_mlp" / "landmark_mlp.pt"
    if mlp_path.exists():
        model, payload = load_mlp(mlp_path)
        landmark.append(LandmarkPredictor("v3_landmark_mlp", model, payload["config"]["with_distances"], payload["class_names"]))
    return crop, landmark

