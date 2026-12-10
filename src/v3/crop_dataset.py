from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
from torch.utils.data import Dataset

from src.v3.augment import composite, hand_mask, random_background, rotate_image, photometric, sample_crop_window
from src.v3.common import NOTHING_ID, load_rgb, resize_input, square_crop, to_tensor
from src.v3.landmarks import LEFT

VAL_PAD = 0.4
BACKGROUND_PROB = 0.5
ROTATION_DEG = 15.0


class NothingFrames:
    """Picklable sampler over full 'nothing' frames, used as one of the synthetic background sources."""

    def __init__(self, paths: list[str]):
        self.paths = paths

    def __call__(self, rng: np.random.Generator) -> np.ndarray:
        return load_rgb(Path(self.paths[rng.integers(len(self.paths))]))


class CropDataset(Dataset):
    def __init__(self, image_root: Path, cache: dict[str, np.ndarray], train: bool, seed: int = 42,
                 frame_source: NothingFrames | None = None):
        self.paths = [str(image_root / p) for p in cache["relative_path"]]
        self.labels = cache["label"].astype(np.int64)
        self.landmarks = cache["landmarks"]
        self.handedness = cache["handedness"]
        self.bbox = cache["bbox"]
        self.use_hand = cache["detected"] & (self.labels != NOTHING_ID)
        self.train, self.seed, self.epoch, self.frame_source = train, seed, 0, frame_source

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def __len__(self) -> int:
        return len(self.paths)

    def render(self, i: int) -> np.ndarray:
        frame = load_rgb(Path(self.paths[i]))
        use_hand = bool(self.use_hand[i])
        flip = use_hand and int(self.handedness[i]) == LEFT
        if not self.train:
            crop = square_crop(frame, self.bbox[i], VAL_PAD)[0] if use_hand else frame
            return np.fliplr(crop) if flip else crop
        rng = np.random.default_rng([self.seed, self.epoch, i])
        if use_hand:
            if rng.random() < BACKGROUND_PROB:
                mask = hand_mask(self.landmarks[i], frame.shape[:2], self.bbox[i])
                frame = composite(frame, random_background(frame.shape[:2], rng, self.frame_source), mask)
            window, pad = sample_crop_window(self.bbox[i], rng)
            crop = square_crop(frame, window, pad)[0]
            crop = np.fliplr(crop) if flip else crop
        else:
            crop = frame
        crop = rotate_image(np.ascontiguousarray(crop), rng.uniform(-ROTATION_DEG, ROTATION_DEG))
        return photometric(resize_input(crop), rng)

    def __getitem__(self, i: int):
        out = self.render(i)
        img = out if out.shape[:2] == (224, 224) else resize_input(out)
        return to_tensor(img), int(self.labels[i])


def worker_init(_worker_id: int) -> None:
    cv2.setNumThreads(1)
