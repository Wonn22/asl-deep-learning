from __future__ import annotations

import csv
import hashlib
import json
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from src.data.pipeline import ASLDataset, seed_worker
from src.data.inspect_dataset import KNOWN_LABELS, check_ancestry
from src.data.prepare_dataset import (
    DEFAULT_PREPROCESSING_CONFIG,
    PRIMARY_CLASSES,
    PRIMARY_CLASS_TO_ID,
    validate_preprocessing_config,
    validate_safe_relative_path,
)

TRAIN_VAL_ARTIFACTS = ("class_mapping.json", "preprocessing.json", "train.csv", "val.csv")
FORBIDDEN_PARTITION_ARTIFACTS = ("test.csv", "split_manifest.csv", "cleaning_manifest.csv")
SPLIT_COLUMNS = ["relative_path", "split", "class_id", "effective_label", "source_label", "group_id", "byte_sha256", "pixel_sha256"]


@dataclass(frozen=True)
class VerifiedTrainVal:
    train_rows: list[dict]
    val_rows: list[dict]
    class_mapping: dict
    preprocessing: dict
    artifact_sha256: dict[str, str]
    summary_sha256: str


@dataclass(frozen=True)
class TrainValLoaders:
    train: DataLoader
    val: DataLoader
    verified: VerifiedTrainVal


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _read_split(path: Path, expected_split: str) -> list[dict]:
    rows: list[dict] = []
    seen_paths: set[str] = set()
    with path.open("r", newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames != SPLIT_COLUMNS:
            raise ValueError(f"{path.name} columns differ from the locked split contract")
        for row in reader:
            rel = validate_safe_relative_path(row["relative_path"])
            if rel in seen_paths:
                raise ValueError(f"Duplicate relative path in {path.name}: {rel}")
            seen_paths.add(rel)
            path_parts = Path(rel).parts
            if any(part.casefold() in {"asl_alphabet_test", "supplied_test"} for part in path_parts):
                raise ValueError(f"{expected_split} row points into the supplied test set: {rel}")
            if not path_parts or path_parts[0].casefold() != "asl_alphabet_train":
                raise ValueError(f"{expected_split} row is outside the training image tree: {rel}")
            label = row["effective_label"]
            if row["split"] != expected_split or label not in PRIMARY_CLASS_TO_ID:
                raise ValueError(f"Invalid split or label in {path.name}: {rel}")
            if row["source_label"] not in KNOWN_LABELS:
                raise ValueError(f"Unknown source label in {path.name}: {rel}")
            if int(row["class_id"]) != PRIMARY_CLASS_TO_ID[label]:
                raise ValueError(f"class_id does not match mapping for {rel}")
            if not re.fullmatch(r"[0-9a-f]{64}", row["byte_sha256"]):
                raise ValueError(f"Missing valid byte SHA-256 for {rel}")
            if not re.fullmatch(r"[0-9a-f]{64}", row["pixel_sha256"]):
                raise ValueError(f"Missing valid pixel SHA-256 for {rel}")
            if not re.fullmatch(r"[0-9a-f]{64}", row["group_id"]):
                raise ValueError(f"Missing valid group id for {rel}")
            rows.append(row)
    if not rows:
        raise ValueError(f"{expected_split} partition is empty")
    return rows


def verify_train_val_bundle(bundle_dir: Path | str) -> VerifiedTrainVal:
    """Verify pinned metadata and exact isolation, not near-image or signer independence."""
    bundle = Path(bundle_dir).absolute()
    check_ancestry(bundle)
    bundle = bundle.resolve(strict=True)
    summary_path = bundle / "summary.json"
    summary_bytes = summary_path.read_bytes()
    summary = json.loads(summary_bytes)
    if summary.get("status") != "complete" or not summary.get("ready") or not summary.get("ready_for_training"):
        raise ValueError("Split bundle is not complete and ready for training")
    pins = summary.get("output_artifact_sha256")
    if not isinstance(pins, dict):
        raise ValueError("Bundle summary has no artifact hash map")
    hashes: dict[str, str] = {}
    for name in TRAIN_VAL_ARTIFACTS:
        expected = pins.get(name)
        if not isinstance(expected, str) or not re.fullmatch(r"[0-9a-f]{64}", expected):
            raise ValueError(f"Missing pinned hash for train/validation artifact {name}")
        artifact_path = bundle / name
        check_ancestry(artifact_path)
        actual = _sha256(artifact_path)
        if actual != expected:
            raise ValueError(f"SHA-256 mismatch for {name}")
        hashes[name] = actual

    mapping = json.loads((bundle / "class_mapping.json").read_text(encoding="utf-8"))
    expected_id_to_label = {str(idx): label for idx, label in enumerate(PRIMARY_CLASSES)}
    if (
        mapping.get("label_to_id") != PRIMARY_CLASS_TO_ID
        or mapping.get("id_to_label") != expected_id_to_label
        or len(mapping.get("classes", [])) != len(PRIMARY_CLASSES)
    ):
        raise ValueError("Bundle class mapping differs from canonical primary-27 mapping")
    for idx, item in enumerate(mapping["classes"]):
        if item.get("source_label") != PRIMARY_CLASSES[idx] or item.get("class_id") != idx:
            raise ValueError("Bundle class mapping is not a reversible canonical mapping")
    preprocessing = validate_preprocessing_config(json.loads((bundle / "preprocessing.json").read_text(encoding="utf-8")))
    if preprocessing != DEFAULT_PREPROCESSING_CONFIG:
        raise ValueError("Bundle preprocessing differs from locked shared preprocessing")

    train_rows = _read_split(bundle / "train.csv", "train")
    val_rows = _read_split(bundle / "val.csv", "val")
    # Group IDs alone cannot prove isolation: malformed/re-pinned metadata can
    # assign distinct groups to identical source files or decoded images.
    for key, description in (
        ("relative_path", "paths"), ("group_id", "groups"),
        ("byte_sha256", "byte hashes"), ("pixel_sha256", "pixel hashes"),
    ):
        if {row[key] for row in train_rows} & {row[key] for row in val_rows}:
            raise ValueError(f"Train and validation {description} overlap")
    for name, rows in (("train", train_rows), ("val", val_rows)):
        if {row["effective_label"] for row in rows} != set(PRIMARY_CLASSES):
            raise ValueError(f"{name} partition does not contain all 27 primary classes")
        expected_count = summary.get("counts", {}).get(f"{name}_samples")
        if expected_count != len(rows):
            raise ValueError(f"{name} row count differs from summary")
        declared_counts = summary.get("class_distribution", {}).get("actuals", {}).get(name)
        if declared_counts is not None and dict(Counter(row["effective_label"] for row in rows)) != declared_counts:
            raise ValueError(f"{name} per-class counts differ from summary")
    return VerifiedTrainVal(
        train_rows, val_rows, mapping, preprocessing, hashes,
        hashlib.sha256(summary_bytes).hexdigest(),
    )


def build_train_val_loaders(
    dataset_root: Path | str,
    bundle_dir: Path | str,
    batch_size: int = 8,
    num_workers: int = 0,
    seed: int = 42,
) -> TrainValLoaders:
    if batch_size < 1 or num_workers < 0:
        raise ValueError("batch_size must be positive and num_workers nonnegative")
    verified = verify_train_val_bundle(bundle_dir)
    train_dataset = ASLDataset(dataset_root, verified.train_rows, is_train=True, seed=seed, config=verified.preprocessing)
    val_dataset = ASLDataset(dataset_root, verified.val_rows, is_train=False, seed=seed, config=verified.preprocessing)
    generator = torch.Generator().manual_seed(seed)
    common = {"num_workers": num_workers, "worker_init_fn": seed_worker, "persistent_workers": False}
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, generator=generator, **common)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, **common)
    return TrainValLoaders(train_loader, val_loader, verified)
