from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
from PIL import Image

from src.data.prepare_dataset import DEFAULT_PREPROCESSING_CONFIG, PRIMARY_CLASSES
from src.v3.imageops import load_rgb  # noqa: F401  (re-exported)

DEFAULT_DATA_ROOT = Path(__file__).resolve().parents[2]
CLASS_NAMES = tuple(PRIMARY_CLASSES)
NOTHING_ID = CLASS_NAMES.index("nothing")
LETTER_IDS = tuple(range(24))
SPLIT_CSVS = {
    "train": "data/splits/primary27_trainval_v2_seed42/train.csv",
    "val": "data/splits/primary27_trainval_v2_seed42/val.csv",
    "test": "data/splits/primary27_seed42/test.csv",
}

_NORM = DEFAULT_PREPROCESSING_CONFIG["normalization"]
_MEAN = np.array(_NORM["mean"], dtype=np.float32)
_STD = np.array(_NORM["std"], dtype=np.float32)
INPUT_SIDE = DEFAULT_PREPROCESSING_CONFIG["resize"]["height"]


def v3_dir(data_root: Path) -> Path:
    return Path(data_root) / "results" / "v3"


def cache_path(data_root: Path, split: str) -> Path:
    return v3_dir(data_root) / "cache" / f"{split}.npz"


def read_split(data_root: Path, split: str) -> list[dict]:
    with open(Path(data_root) / SPLIT_CSVS[split], newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def square_crop(frame: np.ndarray, bbox, pad: float = 0.25) -> tuple[np.ndarray, tuple[int, int, int, int]]:
    """Byte-for-byte port of src/app/crop.py square_crop, which is not tracked in git."""
    if pad < 0:
        raise ValueError("pad must be non-negative")
    h, w = frame.shape[:2]
    x1, y1, x2, y2 = map(float, bbox)
    if x2 <= x1 or y2 <= y1:
        raise ValueError("Bounding box must have positive area")
    side = max(1, int(np.ceil(max(x2 - x1, y2 - y1) * (1 + 2 * pad))))
    cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
    left = int(np.floor(cx - side / 2))
    top = int(np.floor(cy - side / 2))
    if side <= w:
        left = min(max(left, 0), w - side)
    if side <= h:
        top = min(max(top, 0), h - side)
    right, bottom = left + side, top + side
    crop = frame[max(0, top):min(h, bottom), max(0, left):min(w, right)]
    pads = ((max(0, -top), max(0, bottom - h)), (max(0, -left), max(0, right - w)))
    crop = np.pad(crop, pads + (((0, 0),) if frame.ndim == 3 else ()), mode="edge")
    return np.ascontiguousarray(crop), (left, top, right, bottom)


def resize_input(rgb: np.ndarray) -> Image.Image:
    """Matches the frozen preprocessing: PIL bilinear antialiased resize to 224x224."""
    return Image.fromarray(np.ascontiguousarray(rgb, dtype=np.uint8)).resize(
        (INPUT_SIDE, INPUT_SIDE), Image.BILINEAR)


def to_tensor(img: Image.Image | np.ndarray):
    import torch
    arr = np.asarray(img, dtype=np.float32) / 255.0
    return torch.from_numpy(((arr - _MEAN) / _STD).transpose(2, 0, 1).copy())


def model_input(rgb: np.ndarray):
    return to_tensor(resize_input(rgb))
