from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import asdict
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.data.prepare_dataset import DEFAULT_PREPROCESSING_CONFIG
from src.models.model_zoo import build_model
from src.training.checkpoint import _canonical_class_mapping, save_checkpoint
from src.training.engine import TrainingConfig, select_device, train_epoch, validate_epoch
from src.v3.build_cache import load_cache
from src.v3.common import CLASS_NAMES, DEFAULT_DATA_ROOT, NOTHING_ID, cache_path, v3_dir
from src.v3.crop_dataset import BACKGROUND_PROB, ROTATION_DEG, VAL_PAD, CropDataset, NothingFrames, worker_init

AUGMENTATION = {
    "crop_pad_uniform": [0.15, 0.75], "centre_jitter_of_side": 0.10, "flip_when_left": True,
    "colour_jitter": {"brightness": 0.5, "contrast": 0.5, "saturation": 0.5, "hue": 0.08},
    "white_balance_gain_spread": 0.25, "grayscale_p": 0.1, "blur_p": 0.3, "jpeg_p": 0.3, "jpeg_quality": [15, 60],
    "rotation_deg": ROTATION_DEG, "background_replace_p": BACKGROUND_PROB, "val_pad": VAL_PAD,
}


def contact_sheet(dataset: CropDataset, path: Path, count: int = 32, columns: int = 8, tile: int = 160) -> None:
    rng = np.random.default_rng(0)
    idx = rng.choice(len(dataset), count, replace=False)
    tiles = []
    for i in idx:
        dataset.set_epoch(int(rng.integers(100)))
        img = cv2.resize(np.ascontiguousarray(dataset.render(int(i))), (tile, tile), interpolation=cv2.INTER_AREA)
        cv2.putText(img, CLASS_NAMES[dataset.labels[i]], (4, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
        tiles.append(img)
    rows = [np.hstack(tiles[r:r + columns]) for r in range(0, count, columns)]
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), cv2.cvtColor(np.vstack(rows), cv2.COLOR_RGB2BGR))


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the v3 crop-pipeline MobileNetV3-Small.")
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--patience", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--limit", type=int, default=None, help="Debug only: use the first N train/val samples")
    parser.add_argument("--contact-sheet-only", action="store_true")
    args = parser.parse_args()

    data_root = args.data_root.resolve()
    out_dir = args.out_dir or v3_dir(data_root) / "crop_cnn_v3"
    train_cache, val_cache = (load_cache(cache_path(data_root, s)) for s in ("train", "val"))
    if args.limit:
        train_cache, val_cache = ({k: v[:args.limit] for k, v in c.items()} for c in (train_cache, val_cache))
    nothing = [str(data_root / "archive" / p) for p, y in zip(train_cache["relative_path"], train_cache["label"]) if y == NOTHING_ID]
    train_ds = CropDataset(data_root / "archive", train_cache, True, args.seed, NothingFrames(nothing) if nothing else None)
    val_ds = CropDataset(data_root / "archive", val_cache, False, args.seed)
    contact_sheet(train_ds, out_dir / "augmentation_contact_sheet.png")
    print(f"contact sheet -> {out_dir / 'augmentation_contact_sheet.png'}; train {len(train_ds)} val {len(val_ds)} "
          f"hand-crop share train {train_ds.use_hand.mean():.3f}")
    if args.contact_sheet_only:
        return

    config = TrainingConfig(epochs=args.epochs, batch_size=args.batch_size, seed=args.seed)
    device = select_device(config.device)
    torch.manual_seed(args.seed)
    handle = build_model("mobilenet_v3_small", seed=args.seed)
    model = handle.model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay)
    train_loader = DataLoader(train_ds, args.batch_size, shuffle=True, num_workers=args.workers, drop_last=True,
                              worker_init_fn=worker_init, pin_memory=True)
    val_loader = DataLoader(val_ds, 128, shuffle=False, num_workers=max(2, args.workers // 2), worker_init_fn=worker_init)

    ckpt = out_dir / "mobilenet_v3_small_v3.pt"
    provenance = {"stage": "v3_crop_cnn", "augmentation": AUGMENTATION, "train_samples": len(train_ds),
                  "val_samples": len(val_ds), "selection": "validation loss only", "cache": "results/v3/cache"}
    history, best, bad, saved = [], float("inf"), 0, False
    for epoch in range(args.epochs):
        train_ds.set_epoch(epoch)
        started = time.monotonic()
        tr = train_epoch(model, train_loader, optimizer, device)
        va = validate_epoch(model, val_loader, device)
        improved = va["loss"] < best
        history.append({"epoch": epoch + 1, "train_loss": tr["loss"], "train_acc": tr["accuracy"], "val_loss": va["loss"],
                        "val_acc": va["accuracy"], "seconds": time.monotonic() - started, "improved": improved})
        print(json.dumps(history[-1]), flush=True)
        if improved:
            best, bad = va["loss"], 0
            save_checkpoint(ckpt, handle, model, {**asdict(config), "augmentation": AUGMENTATION, "patience": args.patience},
                            _canonical_class_mapping(), DEFAULT_PREPROCESSING_CONFIG, provenance, epoch + 1,
                            {k: va[k] for k in ("loss", "accuracy", "samples")}, overwrite=saved)
            saved = True
        else:
            bad += 1
            if bad >= args.patience:
                print(f"early stop at epoch {epoch + 1}")
                break
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "history.json").write_text(json.dumps(history, indent=1))
    best_row = min(history, key=lambda r: r["val_loss"])
    print(f"best epoch {best_row['epoch']} val_loss {best_row['val_loss']:.4f} val_acc {best_row['val_acc']:.4f} -> {ckpt}")


if __name__ == "__main__":
    main()
