from __future__ import annotations

from itertools import combinations
from pathlib import Path

import numpy as np
import torch
from torch import nn

LEFT = 1
WRIST, MIDDLE_MCP = 0, 9
FINGERTIPS = (4, 8, 12, 16, 20)
PALM_POINTS = (0, 5, 9, 13, 17)
_TIP_PAIRS = tuple(combinations(range(len(FINGERTIPS)), 2))
MIN_PALM = 1e-4
MLP_SCHEMA = "landmark_mlp_v1"


def feature_dim(with_distances: bool) -> int:
    return 63 + (len(_TIP_PAIRS) + len(FINGERTIPS) if with_distances else 0)


def landmark_features(landmarks: np.ndarray, handedness, aspect: float = 1.0, with_distances: bool = False) -> np.ndarray:
    """Hand-pose features shared by training and the app.

    landmarks: [..., 21, 3] MediaPipe normalised coords; handedness: 1 = Left (mirrored, the
    same convention as the app's crop flip), anything else = Right. aspect = image width/height,
    so x and z (both normalised by width) become isotropic with y.
    """
    lm = np.array(landmarks, dtype=np.float32, copy=True)
    lm[..., 0] *= aspect
    lm[..., 2] *= aspect
    left = np.asarray(handedness) == LEFT
    lm[..., 0] = np.where(left[..., None], -lm[..., 0], lm[..., 0])
    lm -= lm[..., WRIST:WRIST + 1, :]
    palm = np.linalg.norm(lm[..., MIDDLE_MCP, :], axis=-1)
    lm /= np.maximum(palm, MIN_PALM)[..., None, None]
    feats = [lm.reshape(lm.shape[:-2] + (63,))]
    if with_distances:
        tips = lm[..., FINGERTIPS, :]
        centre = lm[..., PALM_POINTS, :].mean(axis=-2, keepdims=True)
        feats.append(np.stack([np.linalg.norm(tips[..., i, :] - tips[..., j, :], axis=-1) for i, j in _TIP_PAIRS], -1))
        feats.append(np.linalg.norm(tips - centre, axis=-1))
    return np.concatenate(feats, axis=-1).astype(np.float32)


def _rotation(axis: int, angles: np.ndarray) -> np.ndarray:
    c, s = np.cos(angles), np.sin(angles)
    one, zero = np.ones_like(c), np.zeros_like(c)
    if axis == 0:
        rows = [[one, zero, zero], [zero, c, -s], [zero, s, c]]
    elif axis == 1:
        rows = [[c, zero, s], [zero, one, zero], [-s, zero, c]]
    else:
        rows = [[c, -s, zero], [s, c, zero], [zero, zero, one]]
    return np.stack([np.stack(r, -1) for r in rows], -2)


def augment_landmarks(landmarks: np.ndarray, rng: np.random.Generator, roll_deg: float = 20.0, tilt_deg: float = 10.0,
                      scale: float = 0.10, jitter: float = 0.01) -> np.ndarray:
    """Random pose perturbation of [N,21,3] landmarks about the wrist; jitter is relative to palm size."""
    lm = np.asarray(landmarks, dtype=np.float32)
    n = lm.shape[0]
    wrist = lm[:, WRIST:WRIST + 1, :]
    centred = lm - wrist
    rot = (_rotation(2, np.deg2rad(rng.uniform(-roll_deg, roll_deg, n)))
           @ _rotation(0, np.deg2rad(rng.uniform(-tilt_deg, tilt_deg, n)))
           @ _rotation(1, np.deg2rad(rng.uniform(-tilt_deg, tilt_deg, n))))
    out = centred @ rot.transpose(0, 2, 1).astype(np.float32)
    out[..., :2] *= rng.uniform(1 - scale, 1 + scale, (n, 1, 2)).astype(np.float32)
    palm = np.linalg.norm(centred[:, MIDDLE_MCP, :], axis=-1)[:, None, None]
    out += rng.normal(0.0, 1.0, out.shape).astype(np.float32) * jitter * palm
    return out + wrist


class LandmarkMLP(nn.Module):
    def __init__(self, in_dim: int, num_classes: int, hidden: tuple[int, ...] = (256, 256), dropout: float = 0.3):
        super().__init__()
        layers: list[nn.Module] = []
        for width in hidden:
            layers += [nn.Linear(in_dim, width), nn.BatchNorm1d(width), nn.ReLU(inplace=True), nn.Dropout(dropout)]
            in_dim = width
        layers.append(nn.Linear(in_dim, num_classes))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def save_mlp(path: Path, model: LandmarkMLP, class_names: list[str], config: dict, metrics: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {"schema": MLP_SCHEMA, "class_names": list(class_names), "config": config, "metrics": metrics,
               "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()}}
    tmp = path.with_suffix(".tmp")
    torch.save(payload, tmp)
    tmp.replace(path)


def load_mlp(path: Path, device: str | torch.device = "cpu") -> tuple[LandmarkMLP, dict]:
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if payload.get("schema") != MLP_SCHEMA:
        raise ValueError(f"Not a {MLP_SCHEMA} checkpoint: {path}")
    cfg = payload["config"]
    model = LandmarkMLP(feature_dim(cfg["with_distances"]), len(payload["class_names"]), tuple(cfg["hidden"]), cfg["dropout"])
    model.load_state_dict(payload["state_dict"])
    return model.to(device).eval(), payload
