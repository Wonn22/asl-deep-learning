from __future__ import annotations

from typing import Callable

import cv2
import numpy as np
from PIL import Image
from torchvision.transforms import functional as TF

from src.v3.imageops import jpeg_roundtrip

PAD_RANGE = (0.15, 0.75)
CENTRE_JITTER = 0.10
MASK_DILATE = 0.10


def sample_crop_window(bbox, rng: np.random.Generator, pad_range=PAD_RANGE, jitter: float = CENTRE_JITTER):
    """Random pad and a bbox whose centre is shifted by up to `jitter` of the resulting crop side."""
    pad = float(rng.uniform(*pad_range))
    x1, y1, x2, y2 = map(float, bbox)
    side = max(x2 - x1, y2 - y1) * (1 + 2 * pad)
    dx, dy = rng.uniform(-jitter, jitter, 2) * side
    return (x1 + dx, y1 + dy, x2 + dx, y2 + dy), pad


def hand_mask(landmarks: np.ndarray, shape: tuple[int, int], bbox) -> np.ndarray:
    """Soft [H,W] float mask: hull of the landmarks plus a forearm wedge, dilated and feathered."""
    h, w = shape
    pts = landmarks[:, :2] * np.array([w, h], np.float32)
    wrist, mcp = pts[0], pts[9]
    d = wrist - mcp
    d /= max(float(np.linalg.norm(d)), 1e-6)
    perp = np.array([-d[1], d[0]], np.float32)
    half = 0.6 * float(np.linalg.norm(pts[5] - pts[17]))
    reach = 2.0 * max(h, w)
    arm = [wrist + perp * half, wrist - perp * half, wrist + perp * half + d * reach, wrist - perp * half + d * reach]
    hull = cv2.convexHull(np.vstack([pts, np.array(arm, np.float32)]).astype(np.float32))
    mask = np.zeros((h, w), np.uint8)
    cv2.fillConvexPoly(mask, np.round(hull).astype(np.int32), 255)
    side = max(bbox[2] - bbox[0], bbox[3] - bbox[1])
    radius = max(1, int(round(MASK_DILATE * side)))
    mask = cv2.dilate(mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1, 2 * radius + 1)))
    sigma = max(1.0, 0.04 * side)
    return cv2.GaussianBlur(mask, (0, 0), sigma).astype(np.float32) / 255.0


def random_background(shape: tuple[int, int], rng: np.random.Generator,
                      frame_source: Callable[[np.random.Generator], np.ndarray] | None = None) -> np.ndarray:
    h, w = shape
    kinds = ["gradient", "noise", "solid"] + (["frame"] if frame_source is not None else [])
    kind = kinds[rng.integers(len(kinds))]
    if kind == "frame":
        return cv2.resize(frame_source(rng), (w, h), interpolation=cv2.INTER_AREA)
    if kind == "solid":
        return np.broadcast_to(rng.integers(0, 256, 3, dtype=np.uint8), (h, w, 3)).copy()
    if kind == "gradient":
        a, b = rng.integers(0, 256, (2, 3)).astype(np.float32)
        theta = rng.uniform(0, 2 * np.pi)
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        t = ((xx - w / 2) * np.cos(theta) + (yy - h / 2) * np.sin(theta)) / max(h, w) + 0.5
        return np.clip(a + (b - a) * np.clip(t, 0, 1)[..., None], 0, 255).astype(np.uint8)
    base = rng.integers(40, 216, 3).astype(np.float32)
    noise = rng.normal(0, rng.uniform(8, 40), (h, w, 1)).astype(np.float32)
    if rng.random() < 0.5:
        noise = cv2.GaussianBlur(noise, (0, 0), rng.uniform(1, 6))[..., None]
    return np.clip(base + noise, 0, 255).astype(np.uint8)


def composite(frame: np.ndarray, background: np.ndarray, mask: np.ndarray) -> np.ndarray:
    alpha = mask[..., None]
    out = frame.astype(np.float32) * alpha + background.astype(np.float32) * (1.0 - alpha)
    return np.clip(out + 0.5, 0, 255).astype(np.uint8)


def rotate_image(img: np.ndarray, degrees: float) -> np.ndarray:
    h, w = img.shape[:2]
    m = cv2.getRotationMatrix2D((w / 2, h / 2), degrees, 1.0)
    return cv2.warpAffine(img, m, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)


def white_balance(img: np.ndarray, rng: np.random.Generator, spread: float = 0.25) -> np.ndarray:
    gains = rng.uniform(1 - spread, 1 + spread, 3).astype(np.float32)
    return np.clip(img.astype(np.float32) * gains, 0, 255).astype(np.uint8)


def photometric(img: Image.Image, rng: np.random.Generator) -> np.ndarray:
    """Colour, white-balance, grayscale, blur and JPEG degradation on an already resized crop."""
    img = TF.adjust_brightness(img, rng.uniform(0.5, 1.5))
    img = TF.adjust_contrast(img, rng.uniform(0.5, 1.5))
    img = TF.adjust_saturation(img, rng.uniform(0.5, 1.5))
    img = TF.adjust_hue(img, rng.uniform(-0.08, 0.08))
    out = white_balance(np.asarray(img), rng)
    if rng.random() < 0.1:
        out = np.repeat(cv2.cvtColor(out, cv2.COLOR_RGB2GRAY)[..., None], 3, axis=2)
    if rng.random() < 0.3:
        out = cv2.GaussianBlur(out, (0, 0), rng.uniform(0.5, 2.0))
    if rng.random() < 0.3:
        out = jpeg_roundtrip(out, rng.integers(15, 61))
    return out
