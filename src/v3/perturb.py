from __future__ import annotations

import cv2
import numpy as np

from src.v3.imageops import jpeg_roundtrip

MAX_SIDE = 960


def zoom_out(img: np.ndarray, factor: float = 0.6) -> np.ndarray:
    h, w = img.shape[:2]
    small = cv2.resize(img, (int(w * factor), int(h * factor)))
    backdrop = cv2.GaussianBlur(cv2.resize(img, (w * 2, h * 2)), (31, 31), 0)[h // 2:h // 2 + h, w // 2:w // 2 + w].copy()
    y, x = (h - small.shape[0]) // 2, (w - small.shape[1]) // 2
    backdrop[y:y + small.shape[0], x:x + small.shape[1]] = small
    return backdrop


def rotate(img: np.ndarray, degrees: float) -> np.ndarray:
    h, w = img.shape[:2]
    m = cv2.getRotationMatrix2D((w / 2, h / 2), degrees, 1.0)
    return cv2.warpAffine(img, m, (w, h), borderMode=cv2.BORDER_REPLICATE)


def warm_light(img: np.ndarray) -> np.ndarray:
    return np.clip(img.astype(np.float32) * np.array([1.12, 1.0, 0.82], np.float32), 0, 255).astype(np.uint8)


def limit_side(img: np.ndarray) -> np.ndarray:
    scale = MAX_SIDE / max(img.shape[:2])
    return img if scale >= 1 else cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)


PERTURBATIONS = {
    "clean": lambda x: x,
    "mirror_hand": lambda x: x[:, ::-1],
    "dark": lambda x: np.clip(x * 0.55, 0, 255).astype(np.uint8),
    "bright": lambda x: np.clip(x * 1.45 + 10, 0, 255).astype(np.uint8),
    "warm_light": warm_light,
    "blur": lambda x: cv2.GaussianBlur(x, (7, 7), 0),
    "rotate_15": lambda x: rotate(x, 15),
    "zoom_out": zoom_out,
    "jpeg_q25": lambda x: jpeg_roundtrip(x, 25),
    "limit_side": limit_side,
}
STRESS_NAMES = ("clean", "mirror_hand", "dark", "bright", "warm_light", "blur", "rotate_15", "zoom_out", "jpeg_q25")


def apply_perturbation(name: str, rgb: np.ndarray) -> np.ndarray:
    return np.ascontiguousarray(PERTURBATIONS[name](rgb))
