from __future__ import annotations

import argparse
import multiprocessing as mp
import os
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.v3.common import CLASS_NAMES, DEFAULT_DATA_ROOT, cache_path, load_rgb, read_split
from src.v3.hand_detect import create_landmarker, detect_hand

CACHE_FIELDS = ("landmarks", "handedness", "detected", "bbox", "label", "relative_path")
_worker = {}


def _init_worker(model_path: str) -> None:
    import cv2
    cv2.setNumThreads(1)
    _worker["landmarker"] = create_landmarker(Path(model_path))


def _detect_file(path: str):
    found = detect_hand(_worker["landmarker"], load_rgb(Path(path)))
    if found is None:
        return None
    return found.landmarks, found.handedness, found.bbox


def assemble_cache(results: list, labels, relative_paths) -> dict[str, np.ndarray]:
    n = len(results)
    out = {
        "landmarks": np.zeros((n, 21, 3), np.float32),
        "handedness": np.full(n, -1, np.int8),
        "detected": np.zeros(n, bool),
        "bbox": np.zeros((n, 4), np.int32),
        "label": np.asarray(labels, np.int16),
        "relative_path": np.asarray(relative_paths, dtype=str),
    }
    for i, res in enumerate(results):
        if res is not None:
            out["landmarks"][i], out["handedness"][i], out["bbox"][i] = res
            out["detected"][i] = True
    return out


def save_cache(path: Path, cache: dict[str, np.ndarray]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.stem + ".tmp.npz")
    np.savez_compressed(tmp, **{k: cache[k] for k in CACHE_FIELDS})
    os.replace(tmp, path)


def load_cache(path: Path) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as data:
        return {k: data[k] for k in CACHE_FIELDS}


def extract(image_paths: list[str], model_path: Path, workers: int) -> list:
    if workers <= 0:
        _init_worker(str(model_path))
        return [_detect_file(p) for p in image_paths]
    with mp.Pool(workers, initializer=_init_worker, initargs=(str(model_path),)) as pool:
        return list(pool.imap(_detect_file, image_paths, chunksize=32))


def detection_report(cache: dict[str, np.ndarray]) -> dict[str, float]:
    total, hit = Counter(cache["label"].tolist()), Counter(cache["label"][cache["detected"]].tolist())
    return {CLASS_NAMES[c]: hit[c] / total[c] for c in sorted(total)}


def build_split(data_root: Path, split: str, workers: int, force: bool, limit: int | None) -> None:
    out = cache_path(data_root, split)
    if limit is not None:
        out = out.with_name(f"debug_{split}.npz")
    if out.exists() and not force:
        print(f"[{split}] cache exists at {out}; skipping (use --force to rebuild)")
        return
    rows = read_split(data_root, split)[:limit]
    paths = [str(data_root / "archive" / r["relative_path"]) for r in rows]
    started = time.time()
    results = extract(paths, data_root / "models" / "mediapipe" / "hand_landmarker.task", workers)
    cache = assemble_cache(results, [int(r["class_id"]) for r in rows], [r["relative_path"] for r in rows])
    save_cache(out, cache)
    rates = detection_report(cache)
    print(f"[{split}] {len(rows)} images in {time.time() - started:.0f}s, detected {cache['detected'].mean():.3f} -> {out}")
    print(f"[{split}] per-class detection: " + " ".join(f"{k}:{v:.2f}" for k, v in rates.items()))
    hands = Counter(cache["handedness"][cache["detected"]].tolist())
    print(f"[{split}] handedness among detected (0=Right,1=Left,-1=unknown): {dict(hands)}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract MediaPipe hand landmarks for each split into an npz cache.")
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--splits", nargs="+", default=["train", "val", "test"], choices=["train", "val", "test"])
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    parser.add_argument("--limit", type=int, default=None, help="Debug only: first N rows per split")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    for split in args.splits:
        build_split(args.data_root.resolve(), split, args.workers, args.force, args.limit)


if __name__ == "__main__":
    main()
