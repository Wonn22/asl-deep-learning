from __future__ import annotations

import numpy as np


def mirror_bbox(bbox, width: int) -> tuple[int, int, int, int]:
    """Map xyxy bounds from an image to its horizontally mirrored preview."""
    x1, y1, x2, y2 = map(int, bbox)
    return width - x2, y1, width - x1, y2


def square_crop(frame: np.ndarray, bbox, pad: float = 0.25) -> tuple[np.ndarray, tuple[int, int, int, int]]:
    """Crop a padded square around xyxy bounds, using replicated borders as needed."""
    if frame.ndim < 2:
        raise ValueError("Expected an image frame")
    if pad < 0:
        raise ValueError("pad must be non-negative")
    h, w = frame.shape[:2]
    if h == 0 or w == 0:
        raise ValueError("Cannot crop an empty frame")
    x1, y1, x2, y2 = map(float, bbox)
    if x2 <= x1 or y2 <= y1:
        raise ValueError("Bounding box must have positive area")
    side = max(1, int(np.ceil(max(x2 - x1, y2 - y1) * (1 + 2 * pad))))
    cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
    left = int(np.floor(cx - side / 2))
    top = int(np.floor(cy - side / 2))
    # Shift when the desired square fits; otherwise retain its center and replicate edges.
    if side <= w:
        left = min(max(left, 0), w - side)
    if side <= h:
        top = min(max(top, 0), h - side)
    right, bottom = left + side, top + side
    src_l, src_t = max(0, left), max(0, top)
    src_r, src_b = min(w, right), min(h, bottom)
    crop = frame[src_t:src_b, src_l:src_r]
    crop = np.pad(crop, ((max(0, -top), max(0, bottom - h)), (max(0, -left), max(0, right - w))) + (((0, 0),) if frame.ndim == 3 else ()), mode="edge")
    return np.ascontiguousarray(crop), (left, top, right, bottom)
