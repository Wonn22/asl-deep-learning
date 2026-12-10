from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from src.v3.common import INPUT_SIDE, _MEAN, _STD, resize_input, square_crop
from src.v3.hand_detect import HandResult
from src.v3.landmarks import LEFT
from src.v3.imageops import load_rgb
from src.v3.perturb import apply_perturbation
from src.v3.predictors import NUM_CLASSES, CropPredictor, LandmarkPredictor


class EvalCrops(Dataset):
    def __init__(self, tasks: list[tuple[str, str]], hands: list[HandResult | None], pads: list[float]):
        self.tasks, self.hands, self.pads = tasks, hands, pads

    def __len__(self) -> int:
        return len(self.tasks)

    def __getitem__(self, i: int):
        crops = np.zeros((len(self.pads), INPUT_SIDE, INPUT_SIDE, 3), np.uint8)
        hand = self.hands[i]
        if hand is None:
            return crops, 1.0, False
        path, perturb = self.tasks[i]
        rgb = apply_perturbation(perturb, load_rgb(Path(path)))
        for k, pad in enumerate(self.pads):
            crop = square_crop(rgb, hand.bbox, pad)[0]
            crops[k] = resize_input(np.fliplr(crop) if hand.handedness == LEFT else crop)
        return crops, rgb.shape[1] / rgb.shape[0], True


def _worker_init(_):
    import cv2
    cv2.setNumThreads(1)


def run_predictors(crop_preds: list[CropPredictor], lm_preds: list[LandmarkPredictor], tasks, hands,
                   device: torch.device, workers: int, batch_size: int = 64) -> dict[str, np.ndarray]:
    """Probabilities [N,27] per predictor; rows without a detected hand stay NaN."""
    pads = sorted({p.pad for p in crop_preds})
    loader = DataLoader(EvalCrops(tasks, hands, pads), batch_size, num_workers=workers, worker_init_fn=_worker_init)
    mean = torch.tensor(_MEAN, device=device).view(1, 3, 1, 1)
    std = torch.tensor(_STD, device=device).view(1, 3, 1, 1)
    out = {p.name: np.full((len(tasks), NUM_CLASSES), np.nan, np.float32) for p in [*crop_preds, *lm_preds]}
    cursor = 0
    for crops, aspect, valid in loader:
        n = len(valid)
        rows = np.arange(cursor, cursor + n)[valid.numpy()]
        if len(rows):
            sel = valid.to(device)
            for pred in crop_preds:
                x = crops[:, pads.index(pred.pad)].to(device)[sel].permute(0, 3, 1, 2).float() / 255.0
                out[pred.name][rows] = pred.probs((x - mean) / std, device)
            for pred in lm_preds:
                lms = np.stack([hands[r].landmarks for r in rows])
                hand = np.array([hands[r].handedness for r in rows])
                out[pred.name][rows] = pred.probs(lms, hand, aspect.numpy()[valid.numpy()])
        cursor += n
    return out
