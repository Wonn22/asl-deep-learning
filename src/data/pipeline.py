from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import os
import random
import re
import sys
from pathlib import Path

_root = Path(__file__).resolve().parents[2]
if str(_root) not in sys.path:
    sys.path.insert(0, str(_root))

import numpy as np
import torch
import torchvision.transforms.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from src.data.inspect_dataset import KNOWN_LABELS, check_ancestry, read_original
from src.data.prepare_dataset import (
    DEFAULT_PREPROCESSING_CONFIG,
    ID_TO_PRIMARY_CLASS,
    PRIMARY_CLASS_TO_ID,
    PRIMARY_CLASSES,
    validate_preprocessing_config,
    validate_safe_relative_path,
)

EXPECTED_CHANNELS = DEFAULT_PREPROCESSING_CONFIG["input_shape"][0]
TARGET_HEIGHT = DEFAULT_PREPROCESSING_CONFIG["resize"]["height"]
TARGET_WIDTH = DEFAULT_PREPROCESSING_CONFIG["resize"]["width"]
IMAGENET_MEAN = DEFAULT_PREPROCESSING_CONFIG["normalization"]["mean"]
IMAGENET_STD = DEFAULT_PREPROCESSING_CONFIG["normalization"]["std"]
NUM_PRIMARY_CLASSES = len(PRIMARY_CLASSES)


def seed_worker(worker_id: int) -> None:
    worker_seed = torch.initial_seed() % (2**32)
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def verify_bundle_integrity(bundle_dir: Path | str, dataset_root: Path | str) -> dict:
    bundle_path = Path(os.path.abspath(bundle_dir))
    check_ancestry(bundle_path)
    bundle_path = bundle_path.resolve(strict=True)

    raw_path = Path(os.path.abspath(dataset_root))
    check_ancestry(raw_path)

    summary_file = bundle_path / "summary.json"
    check_ancestry(summary_file)
    if not summary_file.is_file():
        raise FileNotFoundError(f"Bundle summary file not found: {summary_file}")

    with summary_file.open("r", encoding="utf-8") as stream:
        summary = json.load(stream)

    if summary.get("status") != "complete":
        raise ValueError(
            f"Split bundle is not marked complete (status: '{summary.get('status')}'); pipeline refuses incomplete bundle"
        )

    if not summary.get("ready") or summary.get("ready_for_training") is False:
        raise ValueError(
            f"Split bundle is not ready for training: {summary.get('readiness_reason')}"
        )

    output_artifact_sha256 = summary.get("output_artifact_sha256")
    if not isinstance(output_artifact_sha256, dict):
        raise ValueError("Bundle summary missing required output_artifact_sha256 mapping")

    required_artifacts = [
        "class_mapping.json",
        "preprocessing.json",
        "cleaning_manifest.csv",
        "split_manifest.csv",
        "train.csv",
        "val.csv",
        "test.csv",
    ]

    for name in required_artifacts:
        if name not in output_artifact_sha256:
            raise ValueError(f"Summary output_artifact_sha256 missing pinned hash for '{name}'")
        art_path = bundle_path / name
        check_ancestry(art_path)
        if not art_path.is_file():
            raise FileNotFoundError(f"Bundle artifact file not found: {art_path}")
        actual_sha = hashlib.sha256(art_path.read_bytes()).hexdigest()
        expected_sha = output_artifact_sha256[name]
        if actual_sha != expected_sha:
            raise ValueError(f"Artifact SHA-256 mismatch for {name}: disk={actual_sha}, expected={expected_sha}")

    mapping_file = bundle_path / "class_mapping.json"
    with mapping_file.open("r", encoding="utf-8") as stream:
        mapping = json.load(stream)

    classes = mapping.get("classes", [])
    if len(classes) != NUM_PRIMARY_CLASSES:
        raise ValueError(f"Class mapping must contain exactly {NUM_PRIMARY_CLASSES} classes, found {len(classes)}")

    if mapping.get("label_to_id") != PRIMARY_CLASS_TO_ID:
        raise ValueError("Class mapping label_to_id does not match expected canonical mapping")

    id_to_label = mapping.get("id_to_label", {})
    for idx, name in enumerate(PRIMARY_CLASSES):
        if id_to_label.get(str(idx)) != name and id_to_label.get(idx) != name:
            raise ValueError(f"Class mapping id_to_label bijection mismatch at index {idx}: expected {name}")

    for idx, c in enumerate(classes):
        lbl = c.get("source_label")
        cid = c.get("class_id")
        if lbl != PRIMARY_CLASSES[idx] or cid != idx:
            raise ValueError(f"Class mapping entry {idx} inconsistent: label={lbl}, class_id={cid}")

    prep_file = bundle_path / "preprocessing.json"
    with prep_file.open("r", encoding="utf-8") as stream:
        raw_prep_config = json.load(stream)
    prep_config = validate_preprocessing_config(raw_prep_config)

    split_files = {
        "train": bundle_path / "train.csv",
        "val": bundle_path / "val.csv",
        "test": bundle_path / "test.csv",
    }
    expected_cols = [
        "relative_path",
        "split",
        "class_id",
        "effective_label",
        "source_label",
        "group_id",
        "byte_sha256",
        "pixel_sha256",
    ]

    split_rows: dict[str, list[dict]] = {"train": [], "val": [], "test": []}
    split_paths: dict[str, set[str]] = {"train": set(), "val": set(), "test": set()}
    split_groups: dict[str, set[str]] = {"train": set(), "val": set(), "test": set()}

    for s_name, s_file in split_files.items():
        with s_file.open("r", newline="", encoding="utf-8") as stream:
            reader = csv.DictReader(stream)
            if reader.fieldnames != expected_cols:
                raise ValueError(f"Split CSV {s_file} columns must be {expected_cols}, got {reader.fieldnames}")

            for row in reader:
                rel = validate_safe_relative_path(row["relative_path"])
                if rel in split_paths[s_name]:
                    raise ValueError(f"Duplicate relative_path within {s_name} split: {rel}")
                split_paths[s_name].add(rel)

                if row["split"] != s_name:
                    raise ValueError(f"Row split '{row['split']}' does not match partition file '{s_name}' for {rel}")

                eff = row["effective_label"]
                if eff not in PRIMARY_CLASSES:
                    raise ValueError(f"Unknown effective_label '{eff}' in {s_name} for {rel}")

                cid = int(row["class_id"])
                if cid != PRIMARY_CLASS_TO_ID[eff]:
                    raise ValueError(f"Class ID {cid} inconsistent with label {eff} in {s_name}")

                src = row["source_label"]
                if src not in KNOWN_LABELS:
                    raise ValueError(f"Unknown source_label '{src}' in {s_name} for {rel}")

                b_sha = row["byte_sha256"].strip()
                if not b_sha or not re.fullmatch(r"[0-9a-f]{64}", b_sha):
                    raise ValueError(f"Missing or invalid 64-hex byte_sha256 for {rel} in {s_name}: '{b_sha}'")

                gid = row["group_id"].strip()
                if not gid or not re.fullmatch(r"[0-9a-f]{64}", gid):
                    raise ValueError(f"Invalid or empty 64-hex group_id for {rel} in {s_name}: '{gid}'")

                split_groups[s_name].add(gid)
                split_rows[s_name].append(row)

    for s_name in ("train", "val", "test"):
        if len(split_rows[s_name]) == 0:
            raise ValueError(f"Split partition '{s_name}' is empty; pipeline requires non-empty partitions")

    train_val_paths = split_paths["train"] & split_paths["val"]
    train_test_paths = split_paths["train"] & split_paths["test"]
    val_test_paths = split_paths["val"] & split_paths["test"]
    if train_val_paths or train_test_paths or val_test_paths:
        raise ValueError(
            f"Cross-split duplicate paths detected: tv={len(train_val_paths)}, tt={len(train_test_paths)}, vt={len(val_test_paths)}"
        )

    train_val_groups = split_groups["train"] & split_groups["val"]
    train_test_groups = split_groups["train"] & split_groups["test"]
    val_test_groups = split_groups["val"] & split_groups["test"]
    if train_val_groups or train_test_groups or val_test_groups:
        raise ValueError(
            f"Leaked group overlap detected across splits: tv={len(train_val_groups)}, tt={len(train_test_groups)}, vt={len(val_test_groups)}"
        )

    split_manifest_file = bundle_path / "split_manifest.csv"
    split_manifest_rows: list[dict] = []
    with split_manifest_file.open("r", newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames != expected_cols:
            raise ValueError(f"split_manifest.csv columns must be {expected_cols}, got {reader.fieldnames}")
        for row in reader:
            split_manifest_rows.append(row)

    all_partition_rows = split_rows["train"] + split_rows["val"] + split_rows["test"]
    if len(split_manifest_rows) != len(all_partition_rows):
        raise ValueError(
            f"split_manifest.csv count ({len(split_manifest_rows)}) does not match sum of partition rows ({len(all_partition_rows)})"
        )

    partition_by_path = {r["relative_path"]: r for r in all_partition_rows}
    for row in split_manifest_rows:
        rel = row["relative_path"]
        if rel not in partition_by_path:
            raise ValueError(f"Record {rel} in split_manifest.csv not found in partitions")
        if row != partition_by_path[rel]:
            raise ValueError(f"Row in split_manifest.csv differed from partition row for {rel}")

    counts = summary.get("counts", {})
    if counts.get("train_samples") != len(split_rows["train"]):
        raise ValueError(f"Train sample count mismatch: summary={counts.get('train_samples')}, csv={len(split_rows['train'])}")
    if counts.get("val_samples") != len(split_rows["val"]):
        raise ValueError(f"Val sample count mismatch: summary={counts.get('val_samples')}, csv={len(split_rows['val'])}")
    if counts.get("test_samples") != len(split_rows["test"]):
        raise ValueError(f"Test sample count mismatch: summary={counts.get('test_samples')}, csv={len(split_rows['test'])}")
    if counts.get("accepted_primary_records") != len(split_manifest_rows):
        raise ValueError(
            f"Accepted count mismatch: summary={counts.get('accepted_primary_records')}, csv={len(split_manifest_rows)}"
        )

    cleaning_file = bundle_path / "cleaning_manifest.csv"
    cleaning_accepted: list[dict] = []
    with cleaning_file.open("r", newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        for row in reader:
            validate_safe_relative_path(row["relative_path"])
            if row.get("status") == "accepted":
                cleaning_accepted.append(row)

    if len(cleaning_accepted) != len(split_manifest_rows):
        raise ValueError(
            f"Accepted count in cleaning_manifest ({len(cleaning_accepted)}) does not match split_manifest ({len(split_manifest_rows)})"
        )

    split_map = {r["relative_path"]: r for r in split_manifest_rows}
    for c_row in cleaning_accepted:
        rel = c_row["relative_path"]
        if rel not in split_map:
            raise ValueError(f"Accepted cleaning row {rel} not found in split_manifest")
        s_row = split_map[rel]
        for key in ("effective_label", "source_label", "byte_sha256", "pixel_sha256", "group_id"):
            if c_row.get(key) != s_row.get(key):
                raise ValueError(f"Cleaning manifest field '{key}' mismatch for {rel}: cleaning={c_row.get(key)}, split={s_row.get(key)}")

    return {
        "summary": summary,
        "class_mapping": mapping,
        "preprocessing_config": prep_config,
        "split_rows": split_rows,
    }


class ASLDataset(Dataset):
    """PyTorch Dataset loading ASL images verified against stored split bundle manifests."""

    def __init__(
        self,
        dataset_root: Path | str,
        records: list[dict],
        is_train: bool = False,
        seed: int = 42,
        config: dict | None = None,
    ) -> None:
        self.dataset_root = Path(os.path.abspath(dataset_root))
        check_ancestry(self.dataset_root)
        self.dataset_root = self.dataset_root.resolve(strict=True)

        if config is None:
            self.config = DEFAULT_PREPROCESSING_CONFIG
        else:
            self.config = validate_preprocessing_config(config)

        self.records = records
        self.is_train = is_train
        self.seed = seed
        self.epoch = 0

        self.target_height = self.config["resize"]["height"]
        self.target_width = self.config["resize"]["width"]
        self.mean = self.config["normalization"]["mean"]
        self.std = self.config["normalization"]["std"]

        if self.is_train:
            aug = self.config["train_augmentation"]
            self.affine_deg = aug["affine_degrees"]
            self.translate_pct = aug["translate_percent"]
            self.scale_range = aug["scale_range"]
            self.brightness_jitter = aug["brightness_jitter"]
            self.contrast_jitter = aug["contrast_jitter"]

        for idx, rec in enumerate(records):
            if not isinstance(rec, dict):
                raise ValueError(f"Record at index {idx} must be a dictionary")
            rel = rec.get("relative_path", "")
            validate_safe_relative_path(rel)

            cid_raw = rec.get("class_id")
            if cid_raw is None:
                raise ValueError(f"Missing class_id in record {idx}")
            try:
                cid = int(cid_raw)
            except (ValueError, TypeError):
                raise ValueError(f"Invalid class_id {cid_raw} in record {idx} (expected integer 0..{NUM_PRIMARY_CLASSES - 1})")
            if cid < 0 or cid >= NUM_PRIMARY_CLASSES:
                raise ValueError(f"Invalid class_id {cid} in record {idx} (expected 0..{NUM_PRIMARY_CLASSES - 1})")

            b_sha = rec.get("byte_sha256", "")
            if not b_sha or not isinstance(b_sha, str) or not re.fullmatch(r"[0-9a-f]{64}", b_sha):
                raise ValueError(f"Record {idx} missing valid 64-hex byte_sha256: '{b_sha}'")

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int]:
        item = self.records[index]
        rel_path = item["relative_path"]
        expected_sha = item["byte_sha256"]

        data, stat_res, changed = read_original(self.dataset_root, rel_path)
        if changed:
            raise RuntimeError(f"Source file changed during read: {rel_path} ({changed})")

        digest = hashlib.sha256(data).hexdigest()
        if digest != expected_sha:
            raise ValueError(f"Byte SHA-256 mismatch for {rel_path}: disk={digest}, expected={expected_sha}")

        with Image.open(io.BytesIO(data)) as img:
            img.load()
            img = img.convert(self.config["color_mode"])

        if self.is_train:
            key = f"{self.seed}:{self.epoch}:{rel_path}"
            sample_seed = int(hashlib.sha256(key.encode("utf-8")).hexdigest()[:16], 16)
            rng = random.Random(sample_seed)

            angle = rng.uniform(self.affine_deg[0], self.affine_deg[1])
            max_dx = max(abs(self.translate_pct[0]), abs(self.translate_pct[1])) * self.target_width
            max_dy = max(abs(self.translate_pct[0]), abs(self.translate_pct[1])) * self.target_height
            translate = [round(rng.uniform(-max_dx, max_dx)), round(rng.uniform(-max_dy, max_dy))]
            scale = rng.uniform(self.scale_range[0], self.scale_range[1])
            brightness = 1.0 + rng.uniform(-self.brightness_jitter, self.brightness_jitter)
            contrast = 1.0 + rng.uniform(-self.contrast_jitter, self.contrast_jitter)

            img = F.resize(
                img,
                [self.target_height, self.target_width],
                interpolation=F.InterpolationMode.BILINEAR,
                antialias=True,
            )
            img = F.affine(
                img,
                angle=angle,
                translate=translate,
                scale=scale,
                shear=[0.0, 0.0],
                interpolation=F.InterpolationMode.BILINEAR,
            )
            img = F.adjust_brightness(img, brightness)
            img = F.adjust_contrast(img, contrast)
            tensor = F.to_tensor(img).to(dtype=torch.float32)
            tensor = F.normalize(tensor, mean=self.mean, std=self.std)
        else:
            img = F.resize(
                img,
                [self.target_height, self.target_width],
                interpolation=F.InterpolationMode.BILINEAR,
                antialias=True,
            )
            tensor = F.to_tensor(img).to(dtype=torch.float32)
            tensor = F.normalize(tensor, mean=self.mean, std=self.std)

        target = int(item["class_id"])
        return tensor, target


def build_loaders(
    dataset_root: Path | str,
    bundle_dir: Path | str,
    batch_size: int = 32,
    num_workers: int = 0,
    seed: int = 42,
) -> tuple[DataLoader, DataLoader, DataLoader]:
    raw_path = Path(os.path.abspath(dataset_root))
    bundle_path = Path(os.path.abspath(bundle_dir))

    verified = verify_bundle_integrity(bundle_path, raw_path)
    split_rows = verified["split_rows"]
    prep_config = verified["preprocessing_config"]

    train_dataset = ASLDataset(raw_path, split_rows["train"], is_train=True, seed=seed, config=prep_config)
    val_dataset = ASLDataset(raw_path, split_rows["val"], is_train=False, seed=seed, config=prep_config)
    test_dataset = ASLDataset(raw_path, split_rows["test"], is_train=False, seed=seed, config=prep_config)

    generator = torch.Generator()
    generator.manual_seed(seed)

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        generator=generator,
        worker_init_fn=seed_worker,
        persistent_workers=False,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        persistent_workers=False,
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        persistent_workers=False,
    )

    return train_loader, val_loader, test_loader


def run_pipeline_smoke(
    dataset_root: Path | str,
    bundle_dir: Path | str,
    output_path: Path | str,
    batch_size: int = 8,
    num_workers: int = 0,
    seed: int = 42,
) -> dict:
    raw_path = Path(os.path.abspath(dataset_root))
    bundle_path = Path(os.path.abspath(bundle_dir))
    out_file = Path(os.path.abspath(output_path))

    check_ancestry(raw_path)
    check_ancestry(bundle_path)
    check_ancestry(out_file)

    for name, p in [("raw", raw_path), ("splits", bundle_path)]:
        if out_file == p or out_file.is_relative_to(p) or p.is_relative_to(out_file):
            raise ValueError(f"Output must be outside {name} and must not be an ancestor/descendant of {name}")

    if out_file.exists():
        raise FileExistsError(f"Smoke output file already exists; refusing overwrite: {out_file}")

    train_loader, val_loader, test_loader = build_loaders(
        raw_path, bundle_path, batch_size=batch_size, num_workers=num_workers, seed=seed
    )

    batches_verified = []

    for split_name, loader in [("train", train_loader), ("val", val_loader), ("test", test_loader)]:
        loader_iter = iter(loader)
        for b_idx in range(3):
            try:
                images, targets = next(loader_iter)
            except StopIteration:
                break

            if images.dtype != torch.float32:
                raise ValueError(f"Expected float32 tensor, got {images.dtype}")
            if targets.dtype != torch.int64:
                raise ValueError(f"Expected int64 targets, got {targets.dtype}")

            if len(images.shape) != 4 or images.shape[1] != EXPECTED_CHANNELS or images.shape[2] != TARGET_HEIGHT or images.shape[3] != TARGET_WIDTH:
                raise ValueError(f"Unexpected image tensor shape: {images.shape}")
            if len(targets.shape) != 1 or targets.shape[0] != images.shape[0]:
                raise ValueError(f"Unexpected targets tensor shape: {targets.shape}")

            if not torch.isfinite(images).all():
                raise ValueError(f"Non-finite values found in {split_name} batch {b_idx} images")
            if not torch.isfinite(targets).all():
                raise ValueError(f"Non-finite values found in {split_name} batch {b_idx} targets")

            if (targets < 0).any() or (targets >= NUM_PRIMARY_CLASSES).any():
                raise ValueError(f"Target outside range [0, {NUM_PRIMARY_CLASSES - 1}] in {split_name} batch {b_idx}")

            batches_verified.append({
                "split": split_name,
                "batch_index": b_idx,
                "batch_size": int(images.shape[0]),
                "image_shape": list(images.shape),
                "target_shape": list(targets.shape),
            })

    val_loader_1 = DataLoader(val_loader.dataset, batch_size=batch_size, shuffle=False)
    val_loader_2 = DataLoader(val_loader.dataset, batch_size=batch_size, shuffle=False)
    images_1, targets_1 = next(iter(val_loader_1))
    images_2, targets_2 = next(iter(val_loader_2))
    if not torch.equal(images_1, images_2) or not torch.equal(targets_1, targets_2):
        raise RuntimeError("Evaluation loader failed determinism check across repeated iterations")

    train_ds = train_loader.dataset
    train_ds.set_epoch(0)
    img_ep0_a, _ = train_ds[0]
    train_ds.set_epoch(0)
    img_ep0_b, _ = train_ds[0]
    if not torch.equal(img_ep0_a, img_ep0_b):
        raise RuntimeError("Training dataset failed reproducibility check for identical epoch and seed")

    train_ds.set_epoch(1)
    img_ep1, _ = train_ds[0]
    diff_norm = float(torch.norm(img_ep0_a - img_ep1))
    train_ds.set_epoch(0)

    report = {
        "status": "pass",
        "batches_verified_count": len(batches_verified),
        "batches": batches_verified,
        "eval_deterministic": True,
        "train_epoch_reproducible": True,
        "epoch_diff_norm": diff_norm,
        "normalization_constants": {
            "mean": IMAGENET_MEAN,
            "std": IMAGENET_STD,
        },
        "target_tensor_shape": [EXPECTED_CHANNELS, TARGET_HEIGHT, TARGET_WIDTH],
        "primary_classes_count": NUM_PRIMARY_CLASSES,
    }

    out_file.parent.mkdir(parents=True, exist_ok=True)
    with out_file.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, sort_keys=True)

    return report


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Verify PyTorch data pipeline and smoke-test split bundle batches."
    )
    parser.add_argument("--dataset-root", required=True, help="Path to raw dataset archive.")
    parser.add_argument("--splits", required=True, help="Path to prepared split bundle directory.")
    parser.add_argument("--output", required=True, help="Path to write smoke test report JSON.")
    parser.add_argument("--batch-size", type=int, default=8, help="Batch size for loader verification.")
    parser.add_argument("--num-workers", type=int, default=0, help="Number of DataLoader worker processes.")
    parser.add_argument("--seed", type=int, default=42, help="Seed for reproducibility.")

    args = parser.parse_args()

    try:
        run_pipeline_smoke(
            dataset_root=args.dataset_root,
            bundle_dir=args.splits,
            output_path=args.output,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            seed=args.seed,
        )
        print(f"Pipeline smoke test passed: {args.output}")
    except Exception as exc:
        print(f"Pipeline smoke test failed: {type(exc).__name__}: {exc}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
