from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.v3.build_cache import assemble_cache, detection_report, save_cache
from src.v3.common import DEFAULT_DATA_ROOT, v3_dir
from src.v3.detect_pool import detect_many
from src.v3.external_data import list_asl_hg, locate_asl_hg

LIVE_CONDITION = "limit_side"


def external_cache_path(data_root: Path) -> Path:
    return v3_dir(data_root) / "cache" / "asl_hg.npz"


def isotropic(landmarks: np.ndarray, aspect: float) -> np.ndarray:
    """MediaPipe x and z are normalised by width, y by height; scale x and z so all three share one unit.
    Training features then use aspect=1, which is exactly what square Kaggle frames already have."""
    out = landmarks.copy()
    out[:, 0] *= aspect
    out[:, 2] *= aspect
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract MediaPipe landmarks for ASL-HG into results/v3/cache/asl_hg.npz.")
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    data_root = args.data_root.resolve()
    out = external_cache_path(data_root)
    if out.exists() and not args.force:
        print(f"cache exists at {out}; skipping (use --force to rebuild)")
        return
    root = locate_asl_hg(data_root, v3_dir(data_root) / "external")
    if root is None:
        raise SystemExit("ASL-HG not found under archive/external/asl_hg")
    items, _ = list_asl_hg(root)
    print(f"{len(items)} ASL-HG images")
    started = time.time()
    hands = detect_many([(p, LIVE_CONDITION) for p, _ in items],
                        data_root / "models" / "mediapipe" / "hand_landmarker.task", args.workers)
    results = []
    for (path, _), hand in zip(items, hands):
        if hand is None:
            results.append(None)
            continue
        with Image.open(path) as img:
            width, height = img.size
        results.append((isotropic(hand.landmarks, width / height), hand.handedness, hand.bbox))
    cache = assemble_cache(results, [c for _, c in items], [str(Path(p).relative_to(root)) for p, _ in items])
    save_cache(out, cache)
    print(f"detected {cache['detected'].mean():.3f} in {time.time() - started:.0f}s -> {out}")
    print("per-class detection: " + " ".join(f"{k}:{v:.2f}" for k, v in detection_report(cache).items()))


if __name__ == "__main__":
    main()
