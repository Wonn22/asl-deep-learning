from __future__ import annotations

import multiprocessing as mp
from pathlib import Path

from src.v3.hand_detect import HandResult, create_landmarker, detect_hand
from src.v3.imageops import load_rgb
from src.v3.perturb import apply_perturbation

_worker: dict = {}


def init_worker(model_path: str) -> None:
    import cv2
    cv2.setNumThreads(1)
    _worker["landmarker"] = create_landmarker(Path(model_path))


def _detect_task(task: tuple[str, str]):
    path, perturb = task
    found = detect_hand(_worker["landmarker"], apply_perturbation(perturb, load_rgb(Path(path))))
    return None if found is None else (found.landmarks, found.handedness, found.bbox)


def detect_many(tasks: list[tuple[str, str]], model_path: Path, workers: int) -> list[HandResult | None]:
    """Live detection on each (path, perturbation). Workers import only cv2/numpy/mediapipe, never torch,
    because every spawned Windows worker re-imports the main module and torch's DLLs exhaust the commit limit."""
    with mp.Pool(workers, initializer=init_worker, initargs=(str(model_path),)) as pool:
        raw = list(pool.imap(_detect_task, tasks, chunksize=16))
    return [None if r is None else HandResult(*r) for r in raw]
