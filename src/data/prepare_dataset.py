from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import platform
import re
import sys
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

_root = Path(__file__).resolve().parents[2]
if str(_root) not in sys.path:
    sys.path.insert(0, str(_root))

from src.data.inspect_dataset import (
    KNOWN_LABELS,
    check_ancestry,
    csv_write,
    inventory,
    read_original,
)

STATIC_LETTERS_24 = tuple(sorted(c for c in "ABCDEFGHIJKLMNOPQRSTUVWXYZ" if c not in ("J", "Z")))
AUXILIARY_CLASSES_3 = ("del", "nothing", "space")
PRIMARY_CLASSES = STATIC_LETTERS_24 + AUXILIARY_CLASSES_3
PRIMARY_CLASS_TO_ID = {name: idx for idx, name in enumerate(PRIMARY_CLASSES)}
ID_TO_PRIMARY_CLASS = {idx: name for idx, name in enumerate(PRIMARY_CLASSES)}
EXCLUDED_MOTION_CLASSES = ("J", "Z")

DEFAULT_SEED = 42
DEFAULT_RATIOS = {"train": 0.70, "val": 0.15, "test": 0.15}

DEFAULT_PREPROCESSING_CONFIG = {
    "protocol": "shared_primary27_common_protocol",
    "input_shape": [3, 224, 224],
    "resize": {
        "height": 224,
        "width": 224,
        "interpolation": "bilinear",
        "antialias": True,
    },
    "color_mode": "RGB",
    "normalization": {
        "scale": "0..1",
        "mean": [0.485, 0.456, 0.406],
        "std": [0.229, 0.224, 0.225],
    },
    "train_augmentation": {
        "affine_degrees": [-10.0, 10.0],
        "translate_percent": [-0.05, 0.05],
        "scale_range": [0.95, 1.05],
        "brightness_jitter": 0.1,
        "contrast_jitter": 0.1,
        "horizontal_flip": False,
    },
    "eval_augmentation": {
        "type": "deterministic_none",
    },
}

REQUIRED_AUDIT_COLUMNS = {
    "relative_path",
    "source_set",
    "label",
    "byte_sha256",
    "pixel_sha256",
    "decode_status",
    "size_bytes",
    "mtime_ns",
}

DECISION_COLUMNS = [
    "relative_path",
    "action",
    "target_label",
    "source_sha256",
    "approval_status",
    "reviewer",
    "reviewed_at_utc",
    "reason",
]


@dataclass(frozen=True)
class SourceRecord:
    relative_path: str
    source_label: str
    source_set: str
    byte_sha256: str
    pixel_sha256: str
    decode_status: str
    size_bytes: int | None = None
    mtime_ns: int | None = None
    layout_warning: str = ""


@dataclass(frozen=True)
class FileDecision:
    relative_path: str
    action: str
    target_label: str
    source_sha256: str
    approval_status: str
    reviewer: str
    reviewed_at_utc: str
    reason: str


@dataclass
class Group:
    group_id: str
    member_paths: list[str]
    effective_labels: dict[str, int]
    size: int


@dataclass(frozen=True)
class SplitRecord:
    relative_path: str
    split: str
    class_id: int
    effective_label: str
    source_label: str
    group_id: str
    byte_sha256: str
    pixel_sha256: str


@dataclass
class SplitBundle:
    class_mapping: dict
    preprocessing_config: dict
    cleaning_rows: list[dict]
    split_rows: list[dict]
    summary: dict


class DisjointSetUnion:
    def __init__(self) -> None:
        self.parent: dict[str, str] = {}
        self.rank: dict[str, int] = {}

    def find(self, item: str) -> str:
        if item not in self.parent:
            self.parent[item] = item
            self.rank[item] = 0
            return item
        path: list[str] = []
        curr = item
        while self.parent[curr] != curr:
            path.append(curr)
            curr = self.parent[curr]
        for node in path:
            self.parent[node] = curr
        return curr

    def union(self, a: str, b: str) -> None:
        root_a = self.find(a)
        root_b = self.find(b)
        if root_a != root_b:
            if self.rank[root_a] < self.rank[root_b]:
                self.parent[root_a] = root_b
            elif self.rank[root_a] > self.rank[root_b]:
                self.parent[root_b] = root_a
            else:
                self.parent[root_b] = root_a
                self.rank[root_a] += 1


def validate_safe_relative_path(path_str: str) -> str:
    if not path_str or not isinstance(path_str, str):
        raise ValueError(f"Empty or invalid path string: {path_str}")
    if "\\" in path_str:
        raise ValueError(f"Path contains backslashes; must use POSIX '/': {path_str}")
    if path_str.startswith("/") or path_str.startswith("\\"):
        raise ValueError(f"Path must not start with slash: {path_str}")
    if ":" in path_str:
        raise ValueError(f"Path must not contain drive colon: {path_str}")
    p = Path(path_str)
    if p.is_absolute():
        raise ValueError(f"Path must be relative, not absolute: {path_str}")
    if ".." in p.parts:
        raise ValueError(f"Path must not contain '..': {path_str}")
    return path_str


def parse_iso8601_with_timezone(ts: str) -> datetime:
    if not ts or not isinstance(ts, str):
        raise ValueError(f"Empty or non-string timestamp: {ts}")
    normalized = ts.strip()
    if normalized.endswith("Z") or normalized.endswith("z"):
        normalized = normalized[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(normalized)
    except Exception as exc:
        raise ValueError(f"Invalid ISO8601 timestamp '{ts}': {exc}") from exc
    if dt.tzinfo is None:
        raise ValueError(f"Timestamp missing timezone offset: {ts}")
    return dt


def validate_preprocessing_config(config: dict) -> dict:
    if not isinstance(config, dict):
        raise ValueError(f"Preprocessing config must be a dict, got {type(config).__name__}")

    if config.get("protocol") != "shared_primary27_common_protocol":
        raise ValueError(f"Unsupported preprocessing protocol: '{config.get('protocol')}'")

    input_shape = config.get("input_shape")
    if input_shape != [3, 224, 224]:
        raise ValueError(f"Unsupported input_shape: {input_shape}; expected [3, 224, 224]")

    resize = config.get("resize", {})
    if not isinstance(resize, dict):
        raise ValueError("Preprocessing config 'resize' must be a dict")
    if resize.get("height") != 224 or resize.get("width") != 224:
        raise ValueError(f"Resize dimensions must be 224x224, got {resize.get('height')}x{resize.get('width')}")
    if resize.get("interpolation") != "bilinear":
        raise ValueError(f"Resize interpolation must be 'bilinear', got '{resize.get('interpolation')}'")
    if resize.get("antialias") is not True:
        raise ValueError(f"Resize antialias must be True, got {resize.get('antialias')}")

    if config.get("color_mode") != "RGB":
        raise ValueError(f"Unsupported color_mode: '{config.get('color_mode')}'; expected 'RGB'")

    norm = config.get("normalization", {})
    if not isinstance(norm, dict):
        raise ValueError("Preprocessing config 'normalization' must be a dict")
    if norm.get("scale") != "0..1":
        raise ValueError(f"Normalization scale must be '0..1', got '{norm.get('scale')}'")
    mean = norm.get("mean")
    std = norm.get("std")
    if not isinstance(mean, list) or len(mean) != 3 or not all(isinstance(v, (int, float)) and math.isfinite(v) for v in mean):
        raise ValueError(f"Normalization mean must be 3 finite floats, got {mean}")
    if not isinstance(std, list) or len(std) != 3 or not all(isinstance(v, (int, float)) and math.isfinite(v) and v > 0 for v in std):
        raise ValueError(f"Normalization std must be 3 finite positive floats, got {std}")

    aug = config.get("train_augmentation", {})
    if not isinstance(aug, dict):
        raise ValueError("Preprocessing config 'train_augmentation' must be a dict")
    deg = aug.get("affine_degrees")
    if not isinstance(deg, list) or len(deg) != 2 or not all(isinstance(v, (int, float)) and math.isfinite(v) for v in deg) or deg[0] > deg[1]:
        raise ValueError(f"Invalid affine_degrees: {deg}")
    trans = aug.get("translate_percent")
    if not isinstance(trans, list) or len(trans) != 2 or not all(isinstance(v, (int, float)) and math.isfinite(v) for v in trans) or trans[0] > trans[1]:
        raise ValueError(f"Invalid translate_percent: {trans}")
    scale = aug.get("scale_range")
    if not isinstance(scale, list) or len(scale) != 2 or not all(isinstance(v, (int, float)) and math.isfinite(v) and v > 0 for v in scale) or scale[0] > scale[1]:
        raise ValueError(f"Invalid scale_range: {scale}")
    b_jit = aug.get("brightness_jitter")
    if not isinstance(b_jit, (int, float)) or not math.isfinite(b_jit) or b_jit < 0:
        raise ValueError(f"Invalid brightness_jitter: {b_jit}")
    c_jit = aug.get("contrast_jitter")
    if not isinstance(c_jit, (int, float)) or not math.isfinite(c_jit) or c_jit < 0:
        raise ValueError(f"Invalid contrast_jitter: {c_jit}")
    if aug.get("horizontal_flip") is not False:
        raise ValueError(f"horizontal_flip must be False, got {aug.get('horizontal_flip')}")

    eval_aug = config.get("eval_augmentation", {})
    if not isinstance(eval_aug, dict) or eval_aug.get("type") != "deterministic_none":
        raise ValueError(f"eval_augmentation must be {{'type': 'deterministic_none'}}, got {eval_aug}")

    return config


def validate_paths(
    dataset_root: Path,
    audit_dir: Path,
    review_dir: Path,
    output_dir: Path,
) -> tuple[Path, Path, Path, Path]:
    raw = Path(os.path.abspath(dataset_root))
    audit = Path(os.path.abspath(audit_dir))
    review = Path(os.path.abspath(review_dir))
    dest = Path(os.path.abspath(output_dir))

    check_ancestry(raw)
    check_ancestry(audit)
    check_ancestry(review)
    check_ancestry(dest)

    raw = raw.resolve(strict=True)
    audit = audit.resolve(strict=True)
    review = review.resolve(strict=True)
    dest = dest.resolve(strict=False)

    if not raw.is_dir():
        raise ValueError("Dataset root must be a directory")
    if not audit.is_dir():
        raise ValueError("Audit directory must be a directory")
    if not review.is_dir():
        raise ValueError("Review directory must be a directory")

    for name, path in [("raw", raw), ("audit", audit), ("review", review)]:
        if dest == path or dest.is_relative_to(path) or path.is_relative_to(dest):
            raise ValueError(f"Output must be outside {name} and must not be an ancestor or descendant of {name}")

    if dest.exists():
        raise FileExistsError(f"Output already exists; refusing overwrite: {dest}")

    return raw, audit, review, dest


def validate_hash_pins(audit_dir: Path, review_dir: Path) -> dict[str, str]:
    review_summary_path = review_dir / "summary.json"
    check_ancestry(review_summary_path)
    if not review_summary_path.is_file():
        raise FileNotFoundError(f"Review summary not found: {review_summary_path}")

    with review_summary_path.open("r", encoding="utf-8") as stream:
        review_summary = json.load(stream)

    if review_summary.get("status") != "complete":
        raise ValueError(f"Review summary status must be 'complete', got '{review_summary.get('status')}'")

    inputs = review_summary.get("inputs", {})
    pinned_manifest_sha = inputs.get("manifest_sha256")
    pinned_near_sha = inputs.get("near_duplicates_sha256")

    if not pinned_manifest_sha or not isinstance(pinned_manifest_sha, str):
        raise ValueError(f"Review summary missing required pinned manifest_sha256: {review_summary_path}")
    if not pinned_near_sha or not isinstance(pinned_near_sha, str):
        raise ValueError(f"Review summary missing required pinned near_duplicates_sha256: {review_summary_path}")

    manifest_path = audit_dir / "manifest.csv"
    near_path = audit_dir / "near_duplicates.csv"
    check_ancestry(manifest_path)
    check_ancestry(near_path)

    if not manifest_path.is_file():
        raise FileNotFoundError(f"Audit manifest not found: {manifest_path}")
    if not near_path.is_file():
        raise FileNotFoundError(f"Near duplicates not found: {near_path}")

    actual_manifest_sha = hashlib.sha256(manifest_path.read_bytes()).hexdigest()
    actual_near_sha = hashlib.sha256(near_path.read_bytes()).hexdigest()

    if actual_manifest_sha != pinned_manifest_sha:
        raise ValueError(
            f"Audit manifest SHA-256 {actual_manifest_sha} does not match review pinned hash {pinned_manifest_sha}"
        )
    if actual_near_sha != pinned_near_sha:
        raise ValueError(
            f"Near duplicates SHA-256 {actual_near_sha} does not match review pinned hash {pinned_near_sha}"
        )

    review_candidates_path = review_dir / "review_candidates.csv"
    check_ancestry(review_candidates_path)
    if not review_candidates_path.is_file():
        raise FileNotFoundError(f"Review candidates not found: {review_candidates_path}")

    return {
        "manifest_sha256": actual_manifest_sha,
        "near_duplicates_sha256": actual_near_sha,
        "review_candidates_sha256": hashlib.sha256(review_candidates_path.read_bytes()).hexdigest(),
        "review_summary_sha256": hashlib.sha256(review_summary_path.read_bytes()).hexdigest(),
    }


def parse_audit_manifest(manifest_path: Path) -> list[SourceRecord]:
    check_ancestry(manifest_path)
    records: list[SourceRecord] = []
    seen_paths: set[str] = set()

    with manifest_path.open("r", newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames is None or not REQUIRED_AUDIT_COLUMNS.issubset(set(reader.fieldnames)):
            missing = REQUIRED_AUDIT_COLUMNS - set(reader.fieldnames or [])
            raise ValueError(f"Audit manifest missing required columns: {missing}")

        for row in reader:
            rel = validate_safe_relative_path(row["relative_path"])
            if rel in seen_paths:
                raise ValueError(f"Duplicate relative_path in audit manifest: {rel}")
            seen_paths.add(rel)

            source_set = row.get("source_set", "")
            if source_set not in ("train", "supplied_test"):
                raise ValueError(f"Unknown or invalid source_set '{source_set}' for {rel}")

            label = row.get("label", "")
            if label not in KNOWN_LABELS:
                raise ValueError(f"Unknown label '{label}' for {rel}; expected one of KNOWN_LABELS")

            warning = row.get("layout_warning", "").strip()
            if warning:
                anomalies = [w for w in warning.split(";") if "unexpected" in w or "unresolved" in w]
                if anomalies:
                    raise ValueError(f"Layout anomaly in audit manifest for {rel}: {warning}")

            byte_sha = row.get("byte_sha256", "").strip()
            if not byte_sha or not re.fullmatch(r"[0-9a-f]{64}", byte_sha):
                raise ValueError(f"Invalid or missing 64-hex byte_sha256 for {rel}: '{byte_sha}'")

            decode_status = row.get("decode_status", "unreadable").strip()
            pixel_sha = row.get("pixel_sha256", "").strip()

            if decode_status == "valid":
                if not pixel_sha or not re.fullmatch(r"[0-9a-f]{64}", pixel_sha):
                    raise ValueError(f"Valid decode_status requires 64-hex pixel_sha256 for {rel}: '{pixel_sha}'")

            size_str = row.get("size_bytes", "").strip()
            if not size_str or not size_str.isdigit():
                raise ValueError(f"Invalid size_bytes for {rel}: '{size_str}'")
            size_val = int(size_str)

            mtime_str = row.get("mtime_ns", "").strip()
            if not mtime_str or (not mtime_str.isdigit() and not (mtime_str.startswith("-") and mtime_str[1:].isdigit())):
                raise ValueError(f"Invalid mtime_ns for {rel}: '{mtime_str}'")
            mtime_val = int(mtime_str)

            rec = SourceRecord(
                relative_path=rel,
                source_label=label,
                source_set=source_set,
                byte_sha256=byte_sha,
                pixel_sha256=pixel_sha,
                decode_status=decode_status,
                size_bytes=size_val,
                mtime_ns=mtime_val,
                layout_warning=warning,
            )
            records.append(rec)

    return records


def load_file_decisions(
    decisions_path: Path | None,
    records_by_path: dict[str, SourceRecord],
) -> tuple[dict[str, FileDecision], dict[str, int], str | None]:
    if decisions_path is None:
        return {}, {"approved_applied": 0, "unapproved_ignored": 0, "total": 0}, None

    path = Path(os.path.abspath(decisions_path))
    check_ancestry(path)
    if not path.is_file():
        raise FileNotFoundError(f"Decisions file not found: {path}")

    decisions_sha = hashlib.sha256(path.read_bytes()).hexdigest()
    decisions: dict[str, FileDecision] = {}
    seen_paths: set[str] = set()
    approved_applied = 0
    unapproved_ignored = 0

    with path.open("r", newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames != DECISION_COLUMNS:
            raise ValueError(f"Decisions CSV columns must be exactly {DECISION_COLUMNS}, got {reader.fieldnames}")

        for row in reader:
            rel = row["relative_path"]
            if rel in seen_paths:
                raise ValueError(f"Duplicate decision row for path: {rel}")
            seen_paths.add(rel)

            if rel not in records_by_path:
                raise ValueError(f"Unknown relative_path in decisions: {rel}")

            action = row["action"].strip()
            target_label = row["target_label"].strip()
            source_sha = row["source_sha256"].strip()
            approval_status = row["approval_status"].strip()
            reviewer = row["reviewer"].strip()
            reviewed_at = row["reviewed_at_utc"].strip()
            reason = row["reason"].strip()

            if action not in ("keep", "exclude", "relabel"):
                raise ValueError(f"Invalid decision action '{action}' for path: {rel}")

            decision = FileDecision(
                relative_path=rel,
                action=action,
                target_label=target_label,
                source_sha256=source_sha,
                approval_status=approval_status,
                reviewer=reviewer,
                reviewed_at_utc=reviewed_at,
                reason=reason,
            )

            if approval_status == "approved":
                if not reviewer or not reviewed_at or not reason:
                    raise ValueError(f"Approved decision for '{rel}' missing reviewer/timestamp/reason")
                parse_iso8601_with_timezone(reviewed_at)
                current_sha = records_by_path[rel].byte_sha256
                if source_sha != current_sha:
                    raise ValueError(
                        f"Decision source_sha256 mismatch for '{rel}': decision={source_sha}, current={current_sha}"
                    )
                if action == "relabel" and target_label not in KNOWN_LABELS:
                    raise ValueError(f"Relabel decision target_label '{target_label}' is not in KNOWN_LABELS")
                approved_applied += 1
                decisions[rel] = decision
            else:
                if action in ("exclude", "relabel"):
                    unapproved_ignored += 1
                decisions[rel] = decision

    counts = {
        "approved_applied": approved_applied,
        "unapproved_ignored": unapproved_ignored,
        "total": len(seen_paths),
    }
    return decisions, counts, decisions_sha


def load_groups_file(
    groups_path: Path | None,
    records_by_path: dict[str, SourceRecord],
    dsu: DisjointSetUnion,
) -> tuple[dict, str | None]:
    if groups_path is None:
        return {
            "supplied": False,
            "total_records": len(records_by_path),
            "covered_records": 0,
            "missing_coverage": len(records_by_path),
            "signer_groups": 0,
            "session_groups": 0,
        }, None

    path = Path(os.path.abspath(groups_path))
    check_ancestry(path)
    if not path.is_file():
        raise FileNotFoundError(f"Groups file not found: {path}")

    groups_sha = hashlib.sha256(path.read_bytes()).hexdigest()
    expected_cols = ["relative_path", "signer_id", "session_id"]
    signer_to_paths: dict[str, list[str]] = defaultdict(list)
    session_to_paths: dict[str, list[str]] = defaultdict(list)
    covered: set[str] = set()

    with path.open("r", newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames != expected_cols:
            raise ValueError(f"Groups CSV columns must be exactly {expected_cols}, got {reader.fieldnames}")

        for row in reader:
            rel = row["relative_path"]
            if rel not in records_by_path:
                raise ValueError(f"Unknown relative_path in groups file: {rel}")

            signer_id = row["signer_id"].strip()
            session_id = row["session_id"].strip()

            if signer_id:
                signer_to_paths[signer_id].append(rel)
                covered.add(rel)
            if session_id:
                session_to_paths[session_id].append(rel)
                covered.add(rel)

    for paths in signer_to_paths.values():
        for p in paths[1:]:
            dsu.union(paths[0], p)

    for paths in session_to_paths.values():
        for p in paths[1:]:
            dsu.union(paths[0], p)

    info = {
        "supplied": True,
        "total_records": len(records_by_path),
        "covered_records": len(covered),
        "missing_coverage": len(records_by_path) - len(covered),
        "signer_groups": len(signer_to_paths),
        "session_groups": len(session_to_paths),
    }
    return info, groups_sha


def build_isolation_graph(
    records: list[SourceRecord],
    audit_dir: Path,
    review_dir: Path,
    groups_path: Path | None = None,
) -> tuple[DisjointSetUnion, dict, list[tuple[str, str]], dict[str, str], str | None]:
    dsu = DisjointSetUnion()
    records_by_path = {r.relative_path: r for r in records}

    for r in records:
        dsu.find(r.relative_path)

    byte_to_paths: dict[str, list[str]] = defaultdict(list)
    for r in records:
        if r.byte_sha256:
            byte_to_paths[r.byte_sha256].append(r.relative_path)
    for paths in byte_to_paths.values():
        for p in paths[1:]:
            dsu.union(paths[0], p)

    pixel_to_paths: dict[str, list[str]] = defaultdict(list)
    for r in records:
        if r.pixel_sha256:
            pixel_to_paths[r.pixel_sha256].append(r.relative_path)
    for paths in pixel_to_paths.values():
        for p in paths[1:]:
            dsu.union(paths[0], p)

    all_stored_near_edges: list[tuple[str, str]] = []
    unique_near_pairs: set[tuple[str, str]] = set()

    near_path = audit_dir / "near_duplicates.csv"
    check_ancestry(near_path)
    with near_path.open("r", newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        for row in reader:
            pa, pb = row["path_a"], row["path_b"]
            if pa not in records_by_path:
                raise ValueError(f"Near candidate endpoint path_a not in manifest: {pa}")
            if pb not in records_by_path:
                raise ValueError(f"Near candidate endpoint path_b not in manifest: {pb}")
            dsu.union(pa, pb)
            all_stored_near_edges.append((pa, pb))
            unique_near_pairs.add((min(pa, pb), max(pa, pb)))

    review_path = review_dir / "review_candidates.csv"
    check_ancestry(review_path)
    review_file_status: dict[str, str] = {}
    unresolved_candidates_count = 0
    approved_candidates_count = 0

    with review_path.open("r", newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        for row in reader:
            pa, pb = row["path_a"], row["path_b"]
            if pa not in records_by_path:
                raise ValueError(f"Review candidate endpoint path_a not in manifest: {pa}")
            if pb not in records_by_path:
                raise ValueError(f"Review candidate endpoint path_b not in manifest: {pb}")

            rec_a = records_by_path[pa]
            rec_b = records_by_path[pb]

            if row["byte_sha256_a"] != rec_a.byte_sha256 or row["byte_sha256_b"] != rec_b.byte_sha256:
                raise ValueError(f"Byte SHA mismatch in review candidate for pair ({pa}, {pb})")
            if row["pixel_sha256_a"] != rec_a.pixel_sha256 or row["pixel_sha256_b"] != rec_b.pixel_sha256:
                raise ValueError(f"Pixel SHA mismatch in review candidate for pair ({pa}, {pb})")
            if row["label_a"] != rec_a.source_label or row["label_b"] != rec_b.source_label:
                raise ValueError(f"Label mismatch in review candidate for pair ({pa}, {pb})")
            if row["source_a"] != rec_a.source_set or row["source_b"] != rec_b.source_set:
                raise ValueError(f"Source set mismatch in review candidate for pair ({pa}, {pb})")

            dsu.union(pa, pb)
            all_stored_near_edges.append((pa, pb))
            unique_near_pairs.add((min(pa, pb), max(pa, pb)))

            approval_val = row.get("approval_status", "").strip()
            if approval_val == "approved":
                approved_candidates_count += 1
            else:
                unresolved_candidates_count += 1
                review_file_status[pa] = "unresolved_candidate"
                review_file_status[pb] = "unresolved_candidate"

    groups_info, groups_sha = load_groups_file(groups_path, records_by_path, dsu)

    link_counts = {
        "exact_byte_groups": sum(1 for paths in byte_to_paths.values() if len(paths) > 1),
        "exact_pixel_groups": sum(1 for paths in pixel_to_paths.values() if len(paths) > 1),
        "stored_near_pairs_deduped": len(unique_near_pairs),
        "stored_near_row_incidence": len(all_stored_near_edges),
        "stored_near_edges_total": len(unique_near_pairs),
        "groups_file": groups_info,
        "review_candidates": {
            "total_candidates": approved_candidates_count + unresolved_candidates_count,
            "unresolved_candidates": unresolved_candidates_count,
            "approved_candidates": approved_candidates_count,
            "files_with_unresolved_review": len(review_file_status),
        },
    }

    return dsu, link_counts, list(unique_near_pairs), review_file_status, groups_sha


def verify_raw_integrity(
    dataset_root: Path,
    manifest_records: list[SourceRecord],
    max_workers: int = 4,
) -> tuple[bool, str, dict]:
    try:
        files, directories, issues = inventory(dataset_root)
        if issues:
            return False, f"Inventory encountered {len(issues)} issues during traversal", {"issues": issues}

        disk_path_set = {f[0] for f in files}
        manifest_path_set = {r.relative_path for r in manifest_records}

        if disk_path_set != manifest_path_set:
            missing = sorted(manifest_path_set - disk_path_set)
            extra = sorted(disk_path_set - manifest_path_set)
            return False, f"Path set mismatch: {len(missing)} missing, {len(extra)} extra", {
                "missing": missing[:5],
                "extra": extra[:5],
            }

        records_map = {r.relative_path: r for r in manifest_records}

        def verify_one(item: tuple[str, os.stat_result]) -> tuple[bool, str]:
            rel, info = item
            expected = records_map[rel]
            if expected.size_bytes is not None and info.st_size != expected.size_bytes:
                return False, f"Size mismatch for {rel}: disk={info.st_size}, expected={expected.size_bytes}"
            if expected.mtime_ns is not None and info.st_mtime_ns != expected.mtime_ns:
                return False, f"mtime mismatch for {rel}: disk={info.st_mtime_ns}, expected={expected.mtime_ns}"

            try:
                data, stat_res, changed = read_original(dataset_root, rel)
                if changed:
                    return False, f"Source changed during read for {rel}: {changed}"
                if expected.mtime_ns is not None and stat_res.st_mtime_ns != expected.mtime_ns:
                    return False, f"mtime mismatch during read for {rel}: disk={stat_res.st_mtime_ns}, expected={expected.mtime_ns}"

                digest = hashlib.sha256(data).hexdigest()
                if digest != expected.byte_sha256:
                    return False, f"Byte hash mismatch for {rel}: disk={digest}, expected={expected.byte_sha256}"
            except Exception as exc:
                return False, f"Exception reading {rel}: {type(exc).__name__}: {exc}"
            return True, ""

        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            results = list(executor.map(verify_one, files))

        failures = [msg for ok, msg in results if not ok]
        if failures:
            return False, f"{len(failures)} files failed byte-integrity verification: {failures[0]}", {"failures": failures[:5]}

        return True, "", {
            "verified_file_count": len(files),
            "point_in_time_caveat": "Integrity checks confirm size, mtime_ns, and SHA-256 at scan time; they cannot detect modifications followed by restoration between reads.",
        }
    except Exception as exc:
        return False, f"Raw integrity verification failed: {type(exc).__name__}: {exc}", {}


def allocate_groups(
    groups: list[Group],
    seed: int = DEFAULT_SEED,
    ratios: dict[str, float] = DEFAULT_RATIOS,
) -> tuple[dict[str, str], dict[str, Counter], dict[str, dict[str, float]]]:
    class_totals: Counter[str] = Counter()
    for g in groups:
        for lbl, count in g.effective_labels.items():
            class_totals[lbl] += count

    splits = ["train", "val", "test"]
    split_ratios = [ratios[s] for s in splits]
    targets = {s: {c: class_totals[c] * r for c in class_totals} for s, r in zip(splits, split_ratios)}

    def sort_key(g: Group) -> tuple[int, str]:
        h = hashlib.sha256(f"{seed}:{g.group_id}".encode("utf-8")).hexdigest()
        return (-g.size, h)

    sorted_groups = sorted(groups, key=sort_key)

    current_counts = {s: Counter() for s in splits}
    group_assignment: dict[str, str] = {}

    for g in sorted_groups:
        best_split: str = splits[0]
        best_delta: float | None = None

        for s in splits:
            delta = 0.0
            for c in sorted(g.effective_labels.keys()):
                v = g.effective_labels[c]
                tgt = targets[s][c]
                denom = max(tgt, 1.0)
                curr = current_counts[s][c]
                delta += (((curr + v - tgt) ** 2 - (curr - tgt) ** 2) / denom)

            if best_delta is None or delta < best_delta:
                best_delta = delta
                best_split = s

        group_assignment[g.group_id] = best_split
        for c, v in g.effective_labels.items():
            current_counts[best_split][c] += v

    return group_assignment, current_counts, targets


def compute_group_structure(
    split_records: list[SplitRecord],
    all_stored_near_edges: list[tuple[str, str]],
) -> dict:
    records_by_split: dict[str, list[SplitRecord]] = defaultdict(list)
    path_to_split: dict[str, str] = {}
    for r in split_records:
        records_by_split[r.split].append(r)
        path_to_split[r.relative_path] = r.split

    split_near_pairs: dict[str, set[tuple[str, str]]] = defaultdict(set)
    for pa, pb in all_stored_near_edges:
        split_a = path_to_split.get(pa)
        split_b = path_to_split.get(pb)
        if split_a and split_a == split_b:
            split_near_pairs[split_a].add((min(pa, pb), max(pa, pb)))

    structure: dict[str, dict] = {}
    for s in ["train", "val", "test"]:
        recs = records_by_split[s]
        groups_in_split: dict[str, list[SplitRecord]] = defaultdict(list)
        for r in recs:
            groups_in_split[r.group_id].append(r)

        singleton_groups = sum(1 for g in groups_in_split.values() if len(g) == 1)
        multi_groups = sum(1 for g in groups_in_split.values() if len(g) > 1)
        singleton_samples = sum(len(g) for g in groups_in_split.values() if len(g) == 1)
        multi_samples = sum(len(g) for g in groups_in_split.values() if len(g) > 1)
        largest_group = max((len(g) for g in groups_in_split.values()), default=0)

        edge_count = len(split_near_pairs[s])
        degree_mean = (2.0 * edge_count / len(recs)) if recs else 0.0

        structure[s] = {
            "total_samples": len(recs),
            "total_groups": len(groups_in_split),
            "singleton_groups": singleton_groups,
            "singleton_samples": singleton_samples,
            "multi_member_groups": multi_groups,
            "multi_member_samples": multi_samples,
            "largest_group_size": largest_group,
            "stored_near_pairs_deduped": edge_count,
            "stored_near_edge_count": edge_count,
            "stored_near_edge_degree_mean": round(degree_mean, 4),
        }

    return structure


def prepare_dataset(
    dataset_root: Path | str,
    audit_dir: Path | str,
    review_dir: Path | str,
    output_dir: Path | str,
    decisions_path: Path | str | None = None,
    groups_path: Path | str | None = None,
    seed: int = DEFAULT_SEED,
) -> SplitBundle:
    raw_path, audit_path, review_path, dest_path = validate_paths(
        Path(dataset_root), Path(audit_dir), Path(review_dir), Path(output_dir)
    )

    hash_pins = validate_hash_pins(audit_path, review_path)
    manifest_records = parse_audit_manifest(audit_path / "manifest.csv")
    records_by_path = {r.relative_path: r for r in manifest_records}

    raw_ok_before, raw_err_before, raw_details_before = verify_raw_integrity(
        raw_path, manifest_records, max_workers=4
    )
    if not raw_ok_before:
        raise RuntimeError(f"Raw archive integrity check failed BEFORE generation: {raw_err_before}")

    decisions, decision_counts, decisions_sha = load_file_decisions(
        Path(decisions_path) if decisions_path else None, records_by_path
    )

    dsu, link_counts, all_stored_near_edges, review_file_status, groups_sha = build_isolation_graph(
        manifest_records,
        audit_path,
        review_path,
        Path(groups_path) if groups_path else None,
    )

    component_all_members: dict[str, list[SourceRecord]] = defaultdict(list)
    for r in manifest_records:
        root = dsu.find(r.relative_path)
        component_all_members[root].append(r)

    path_to_group_id: dict[str, str] = {}
    for root, members in component_all_members.items():
        canonical_all_paths = sorted(m.relative_path for m in members)
        full_gid = hashlib.sha256("\n".join(canonical_all_paths).encode("utf-8")).hexdigest()
        for m in members:
            path_to_group_id[m.relative_path] = full_gid

    cleaning_manifest_rows: list[dict] = []
    accepted_records: list[SourceRecord] = []
    record_effective_label: dict[str, str] = {}

    for r in manifest_records:
        rel = r.relative_path
        eff_label = r.source_label
        provenance = "default_policy"

        if rel in decisions:
            d = decisions[rel]
            if d.approval_status == "approved":
                provenance = json.dumps({
                    "action": d.action,
                    "target_label": d.target_label,
                    "source_sha256": d.source_sha256,
                    "reviewer": d.reviewer,
                    "reviewed_at_utc": d.reviewed_at_utc,
                    "reason": d.reason,
                }, sort_keys=True)
                if d.action == "relabel":
                    eff_label = d.target_label

        record_effective_label[rel] = eff_label

        status = "accepted"
        reason = "accepted_primary"

        if r.decode_status != "valid":
            status = "excluded"
            reason = f"decode_status_{r.decode_status}"
        elif r.source_set == "supplied_test":
            status = "excluded"
            reason = "supplied_test_leakage_exclusion"
        elif eff_label in EXCLUDED_MOTION_CLASSES:
            status = "excluded"
            reason = f"motion_class_exclusion_{eff_label.lower()}"
        elif rel in decisions and decisions[rel].action == "exclude" and decisions[rel].approval_status == "approved":
            status = "excluded"
            reason = f"approved_decision_exclude: {decisions[rel].reason}"
        elif eff_label not in PRIMARY_CLASSES:
            status = "excluded"
            reason = f"unknown_class_exclusion_{eff_label}"

        gid = path_to_group_id[rel]
        rev_status = review_file_status.get(rel, "none")
        if rel in decisions and decisions[rel].approval_status == "approved":
            rev_status = "approved_decision"

        cleaning_manifest_rows.append({
            "relative_path": rel,
            "source_label": r.source_label,
            "effective_label": eff_label,
            "source_set": r.source_set,
            "status": status,
            "reason": reason,
            "provenance": provenance,
            "byte_sha256": r.byte_sha256,
            "pixel_sha256": r.pixel_sha256,
            "group_id": gid,
            "review_status": rev_status,
        })

        if status == "accepted":
            accepted_records.append(r)

    exact_byte_effective: dict[str, set[str]] = defaultdict(set)
    exact_pixel_effective: dict[str, set[str]] = defaultdict(set)
    for r in accepted_records:
        eff = record_effective_label[r.relative_path]
        if r.byte_sha256:
            exact_byte_effective[r.byte_sha256].add(eff)
        if r.pixel_sha256:
            exact_pixel_effective[r.pixel_sha256].add(eff)

    for b_sha, labels in exact_byte_effective.items():
        if len(labels) > 1:
            raise ValueError(
                f"Exact byte hash accepted members have conflicting effective labels without approved resolution: {labels} for hash {b_sha}"
            )
    for p_sha, labels in exact_pixel_effective.items():
        if len(labels) > 1:
            raise ValueError(
                f"Exact pixel hash accepted members have conflicting effective labels without approved resolution: {labels} for hash {p_sha}"
            )

    component_accepted: dict[str, list[SourceRecord]] = defaultdict(list)
    for r in accepted_records:
        gid = path_to_group_id[r.relative_path]
        component_accepted[gid].append(r)

    groups: list[Group] = []
    for gid, members in component_accepted.items():
        sorted_paths = sorted(m.relative_path for m in members)
        counts: Counter[str] = Counter()
        for m in members:
            counts[record_effective_label[m.relative_path]] += 1
        groups.append(Group(group_id=gid, member_paths=sorted_paths, effective_labels=dict(counts), size=len(members)))

    group_assignment, current_counts, targets = allocate_groups(groups, seed=seed, ratios=DEFAULT_RATIOS)

    class_totals: Counter[str] = Counter()
    for g in groups:
        for lbl, count in g.effective_labels.items():
            class_totals[lbl] += count

    split_manifest_rows: list[dict] = []
    train_rows: list[dict] = []
    val_rows: list[dict] = []
    test_rows: list[dict] = []

    for r in sorted(accepted_records, key=lambda item: item.relative_path):
        rel = r.relative_path
        gid = path_to_group_id[rel]
        assigned_split = group_assignment[gid]
        eff_label = record_effective_label[rel]
        cid = PRIMARY_CLASS_TO_ID[eff_label]

        row = {
            "relative_path": rel,
            "split": assigned_split,
            "class_id": cid,
            "effective_label": eff_label,
            "source_label": r.source_label,
            "group_id": gid,
            "byte_sha256": r.byte_sha256,
            "pixel_sha256": r.pixel_sha256,
        }
        split_manifest_rows.append(row)
        if assigned_split == "train":
            train_rows.append(row)
        elif assigned_split == "val":
            val_rows.append(row)
        elif assigned_split == "test":
            test_rows.append(row)

    full_comp_sizes: Counter[str] = Counter()
    for r in manifest_records:
        full_comp_sizes[path_to_group_id[r.relative_path]] += 1
    full_singletons = sum(1 for sz in full_comp_sizes.values() if sz == 1)
    full_multi_groups = sum(1 for sz in full_comp_sizes.values() if sz > 1)
    full_multi_samples = sum(sz for sz in full_comp_sizes.values() if sz > 1)
    full_largest = sorted(full_comp_sizes.values(), reverse=True)[:10]

    prim_singletons = sum(1 for g in groups if g.size == 1)
    prim_multi_groups = sum(1 for g in groups if g.size > 1)
    prim_multi_samples = sum(g.size for g in groups if g.size > 1)
    prim_largest = [
        {"size": g.size, "labels": g.effective_labels}
        for g in sorted(groups, key=lambda item: item.size, reverse=True)[:10]
    ]

    split_records_objs = [
        SplitRecord(
            relative_path=r["relative_path"],
            split=r["split"],
            class_id=r["class_id"],
            effective_label=r["effective_label"],
            source_label=r["source_label"],
            group_id=r["group_id"],
            byte_sha256=r["byte_sha256"],
            pixel_sha256=r["pixel_sha256"],
        )
        for r in split_manifest_rows
    ]
    per_split_structure = compute_group_structure(split_records_objs, all_stored_near_edges)

    deviations: dict[str, dict[str, dict[str, float]]] = {}
    any_nonzero_deviation = False
    for s in ["train", "val", "test"]:
        deviations[s] = {}
        for c in PRIMARY_CLASSES:
            cnt = current_counts[s][c]
            real_tgt = targets[s].get(c, 0.0)
            diff = round(float(cnt - real_tgt), 4)
            tot = class_totals[c]
            pct = round((float(cnt) / tot * 100.0), 4) if tot > 0 else 0.0
            if abs(diff) > 1e-4:
                any_nonzero_deviation = True
            deviations[s][c] = {
                "count": cnt,
                "target": round(float(real_tgt), 4),
                "delta": diff,
                "percentage": pct,
            }

    missing_classes_per_split: dict[str, list[str]] = {}
    for s in ["train", "val", "test"]:
        missing_classes_per_split[s] = [c for c in PRIMARY_CLASSES if current_counts[s][c] == 0]

    has_empty_partitions = (len(train_rows) == 0 or len(val_rows) == 0 or len(test_rows) == 0)
    has_missing_classes = any(len(missing_classes_per_split[s]) > 0 for s in ["train", "val", "test"])
    is_ready = not (has_empty_partitions or has_missing_classes)

    isolation_explanation = ""
    if any_nonzero_deviation:
        isolation_explanation = (
            "Atomic group isolation prioritizes keeping connected component members together in the same partition "
            "over exact ratio matching. Due to multi-sample groups and component granularity, exact partition ratios "
            "are not guaranteed."
        )

    class_mapping = {
        "classes": [
            {"source_label": name, "class_id": idx, "display_name": name}
            for idx, name in enumerate(PRIMARY_CLASSES)
        ],
        "label_to_id": PRIMARY_CLASS_TO_ID,
        "id_to_label": ID_TO_PRIMARY_CLASS,
        "excluded_classes": [
            {"label": "J", "reason": "motion_dependent_sign_excluded_from_static_primary"},
            {"label": "Z", "reason": "motion_dependent_sign_excluded_from_static_primary"},
        ],
    }

    preprocessing_config = dict(DEFAULT_PREPROCESSING_CONFIG)

    summary = {
        "schema_version": 1,
        "status": "incomplete",
        "ready": is_ready,
        "ready_for_training": is_ready,
        "readiness_status": "ready" if is_ready else "blocked",
        "readiness_reason": (
            "coverage satisfied across all splits and classes"
            if is_ready
            else f"Readiness blocked; empty partitions={has_empty_partitions}; missing classes={missing_classes_per_split}"
        ),
        "missing_classes_per_split": missing_classes_per_split,
        "atomic_groups_priority_reason": isolation_explanation or "exact ratio matched",
        "atomic_group_isolation_explanation": isolation_explanation,
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "environment": {
            "python_version": sys.version,
            "platform": platform.platform(),
        },
        "inputs": {
            "dataset_root": str(raw_path),
            "audit_dir": str(audit_path),
            "review_dir": str(review_path),
            "manifest_sha256": hash_pins["manifest_sha256"],
            "near_duplicates_sha256": hash_pins["near_duplicates_sha256"],
            "review_candidates_sha256": hash_pins["review_candidates_sha256"],
            "review_summary_sha256": hash_pins["review_summary_sha256"],
            "decisions_sha256": decisions_sha,
            "groups_sha256": groups_sha,
        },
        "parameters": {
            "seed": seed,
            "ratios": DEFAULT_RATIOS,
            "primary_class_count": len(PRIMARY_CLASSES),
        },
        "preprocessing_config": preprocessing_config,
        "review_decisions_summary": {
            "approved_applied_count": decision_counts["approved_applied"],
            "unapproved_ignored_count": decision_counts["unapproved_ignored"],
            "total_decision_rows": decision_counts["total"],
        },
        "counts": {
            "total_raw_records": len(manifest_records),
            "accepted_primary_records": len(accepted_records),
            "excluded_records": len(manifest_records) - len(accepted_records),
            "train_samples": len(train_rows),
            "val_samples": len(val_rows),
            "test_samples": len(test_rows),
        },
        "class_distribution": {
            "targets": {s: {c: round(targets[s].get(c, 0.0), 4) for c in PRIMARY_CLASSES} for s in ["train", "val", "test"]},
            "actuals": {s: {c: current_counts[s][c] for c in PRIMARY_CLASSES} for s in ["train", "val", "test"]},
            "deviations": deviations,
        },
        "graph_full_universe": {
            "total_records": len(manifest_records),
            "total_components": len(full_comp_sizes),
            "singleton_components": full_singletons,
            "multi_member_components": full_multi_groups,
            "multi_member_records": full_multi_samples,
            "top_component_sizes": full_largest,
        },
        "graph_primary_universe": {
            "primary_records": len(accepted_records),
            "primary_components": len(groups),
            "singleton_components": prim_singletons,
            "multi_member_components": prim_multi_groups,
            "multi_member_records": prim_multi_samples,
            "largest_components": prim_largest,
        },
        "per_split_group_structure": per_split_structure,
        "group_link_counts": link_counts,
        "raw_integrity": {
            "before_generation": "passed",
            "after_generation": "pending",
        },
    }

    dest_path.mkdir(parents=True, exist_ok=False)

    with (dest_path / "class_mapping.json").open("x", encoding="utf-8") as stream:
        json.dump(class_mapping, stream, indent=2, sort_keys=True)

    with (dest_path / "preprocessing.json").open("x", encoding="utf-8") as stream:
        json.dump(preprocessing_config, stream, indent=2, sort_keys=True)

    cleaning_cols = [
        "relative_path",
        "source_label",
        "effective_label",
        "source_set",
        "status",
        "reason",
        "provenance",
        "byte_sha256",
        "pixel_sha256",
        "group_id",
        "review_status",
    ]
    csv_write(dest_path / "cleaning_manifest.csv", sorted(cleaning_manifest_rows, key=lambda item: item["relative_path"]), cleaning_cols)

    split_cols = [
        "relative_path",
        "split",
        "class_id",
        "effective_label",
        "source_label",
        "group_id",
        "byte_sha256",
        "pixel_sha256",
    ]
    csv_write(dest_path / "split_manifest.csv", split_manifest_rows, split_cols)
    csv_write(dest_path / "train.csv", train_rows, split_cols)
    csv_write(dest_path / "val.csv", val_rows, split_cols)
    csv_write(dest_path / "test.csv", test_rows, split_cols)

    artifact_names = [
        "class_mapping.json",
        "preprocessing.json",
        "cleaning_manifest.csv",
        "split_manifest.csv",
        "train.csv",
        "val.csv",
        "test.csv",
    ]
    output_artifact_sha256 = {}
    for name in artifact_names:
        output_artifact_sha256[name] = hashlib.sha256((dest_path / name).read_bytes()).hexdigest()

    summary["output_artifact_sha256"] = output_artifact_sha256

    summary_path = dest_path / "summary.json"
    with summary_path.open("x", encoding="utf-8") as stream:
        json.dump(summary, stream, indent=2, sort_keys=True)

    raw_ok_after, raw_err_after, raw_details_after = verify_raw_integrity(
        raw_path, manifest_records, max_workers=4
    )
    if not raw_ok_after:
        summary["status"] = "incomplete"
        summary["raw_integrity"]["after_generation"] = f"failed: {raw_err_after}"
        with summary_path.open("w", encoding="utf-8") as stream:
            json.dump(summary, stream, indent=2, sort_keys=True)
        raise RuntimeError(f"Raw archive integrity check failed AFTER generation: {raw_err_after}")

    summary["status"] = "complete"
    summary["raw_integrity"]["after_generation"] = "passed"
    with summary_path.open("w", encoding="utf-8") as stream:
        json.dump(summary, stream, indent=2, sort_keys=True)

    return SplitBundle(
        class_mapping=class_mapping,
        preprocessing_config=preprocessing_config,
        cleaning_rows=cleaning_manifest_rows,
        split_rows=split_manifest_rows,
        summary=summary,
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Prepare deterministic group-aware data splits for primary 27 ASL task."
    )
    parser.add_argument("--dataset-root", required=True, help="Path to immutable raw dataset archive.")
    parser.add_argument("--audit", required=True, help="Path to dataset inspection audit directory.")
    parser.add_argument("--review", required=True, help="Path to dataset review directory.")
    parser.add_argument("--output", required=True, help="Path to fresh output directory.")
    parser.add_argument("--decisions", default=None, help="Optional CSV file of approved file decisions.")
    parser.add_argument("--groups", default=None, help="Optional CSV file of signer/session metadata.")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED, help="Random seed for group tie-breaking.")

    args = parser.parse_args()

    try:
        prepare_dataset(
            dataset_root=args.dataset_root,
            audit_dir=args.audit,
            review_dir=args.review,
            output_dir=args.output,
            decisions_path=args.decisions,
            groups_path=args.groups,
            seed=args.seed,
        )
        print(f"Dataset preparation complete: {args.output}")
    except Exception as exc:
        print(f"Error during dataset preparation: {type(exc).__name__}: {exc}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
