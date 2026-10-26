"""Bounded, read-only similarity diagnostic over verified train/validation rows.

Filename neighborhoods deliberately target related captures. Candidate counts
are not estimates of population prevalence and cannot certify an independent
split. This utility never relabels, resplits, or opens held-out artifacts.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from src.data.inspect_dataset import check_ancestry, csv_write, inspect_file
from src.data.trainval import verify_train_val_bundle


def _number(row: dict) -> int:
    match = re.search(r"(\d+)$", Path(row["relative_path"]).stem)
    if match is None:
        raise ValueError(f"Filename-neighborhood sampling requires a numeric suffix: {row['relative_path']}")
    return int(match.group(1))


def select_pairs(train_rows: list[dict], val_rows: list[dict], samples_per_class: int,
                 neighbors: int, extra_val_paths: tuple[str, ...] = ()) -> tuple[list[dict], list[tuple[dict, dict]]]:
    if samples_per_class < 1 or neighbors < 1:
        raise ValueError("samples_per_class and neighbors must be positive")
    train_by_label: dict[str, list[dict]] = defaultdict(list)
    val_by_label: dict[str, list[dict]] = defaultdict(list)
    for row in train_rows:
        train_by_label[row["effective_label"]].append(row)
    for row in val_rows:
        val_by_label[row["effective_label"]].append(row)
    selected: dict[str, dict] = {}
    for label in sorted(val_by_label):
        ordered = sorted(val_by_label[label], key=lambda row: (_number(row), row["relative_path"]))
        count = min(samples_per_class, len(ordered))
        indices = [0] if count == 1 else [round(i * (len(ordered) - 1) / (count - 1)) for i in range(count)]
        for index in indices:
            row = ordered[index]
            selected[row["relative_path"]] = row
    val_by_path = {row["relative_path"]: row for row in val_rows}
    for path in extra_val_paths:
        if path not in val_by_path:
            raise ValueError(f"Extra path is not a verified validation member: {path}")
        selected[path] = val_by_path[path]
    targets = sorted(selected.values(), key=lambda row: (int(row["class_id"]), row["relative_path"]))
    pairs = []
    for target in targets:
        candidates = train_by_label.get(target["effective_label"], [])
        closest = sorted(candidates, key=lambda row: (abs(_number(row) - _number(target)), row["relative_path"]))[:neighbors]
        pairs.extend((target, neighbor) for neighbor in closest)
    return targets, pairs


def audit(dataset_root: Path, bundle_dir: Path, output_dir: Path, *, samples_per_class: int = 5,
          neighbors: int = 6, hamming_threshold: int = 4, mae_threshold: float = 8.0,
          extra_val_paths: tuple[str, ...] = ()) -> dict:
    if not 0 <= hamming_threshold <= 64 or not np.isfinite(mae_threshold) or not 0 <= mae_threshold <= 255:
        raise ValueError("Hamming threshold must be 0..64 and MAE threshold finite in 0..255")
    for path in (dataset_root.absolute(), bundle_dir.absolute(), output_dir.absolute()):
        check_ancestry(path)
    raw = dataset_root.resolve(strict=True)
    bundle = bundle_dir.resolve(strict=True)
    output = output_dir.resolve(strict=False)
    for protected in (raw, bundle):
        if output == protected or output.is_relative_to(protected) or protected.is_relative_to(output):
            raise ValueError("Audit output must be separate from the raw dataset and locked bundle")
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite an existing audit: {output}")
    verified = verify_train_val_bundle(bundle)
    targets, scheduled = select_pairs(verified.train_rows, verified.val_rows, samples_per_class,
                                      neighbors, extra_val_paths)
    # inspect_file shares the original audit's byte/pixel hashing, dHash and
    # RGBA thumbnail policy. Every image comes from these verified rows only.
    cache = {}
    def feature(row):
        rel = row["relative_path"]
        if rel not in cache:
            record, thumbnail = inspect_file(raw, (len(cache), rel, (raw / rel).lstat()))
            if (record.decode_status != "valid" or thumbnail is None
                    or record.byte_sha256 != row["byte_sha256"]
                    or record.pixel_sha256 != row["pixel_sha256"]):
                raise ValueError(f"Source image no longer matches its pinned audit: {rel}")
            cache[rel] = (int(record.dhash64, 16), np.frombuffer(thumbnail, dtype=np.uint8).astype(np.int16))
        return cache[rel]
    matches = []
    for target, neighbor in scheduled:
        ha, ta = feature(target)
        hb, tb = feature(neighbor)
        distance = (ha ^ hb).bit_count()
        mae = float(np.abs(ta - tb).mean())
        if distance <= hamming_threshold and mae <= mae_threshold:
            matches.append({
                "validation_path": target["relative_path"], "training_path": neighbor["relative_path"],
                "label": target["effective_label"], "dhash_hamming": distance, "thumbnail_mae": mae,
                "validation_group_id": target["group_id"], "training_group_id": neighbor["group_id"],
                "different_group_ids": target["group_id"] != neighbor["group_id"],
                "review_status": "unresolved_similarity_candidate",
            })
    project = Path(__file__).resolve().parents[2]
    source_paths = ("src/data/audit_trainval_similarity.py", "src/data/inspect_dataset.py", "src/data/trainval.py")
    report = {
        "schema_version": 1, "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "scope": "verified_train_validation_only", "test_partition_access": "not_used",
        "status": "review_required" if matches else "no_candidates_in_bounded_audit",
        "independence_certified": False,
        "interpretation": "Targeted filename neighborhoods; no population prevalence or near-duplicate recall guarantee. Candidates do not prove wrong labels.",
        "split_remediation": "No membership changes. Resolve the data protocol before new comparison experiments or generalization claims.",
        "method": {"name": "same_label_numeric_filename_neighborhood", "samples_per_class": samples_per_class,
                   "training_neighbors_per_target": neighbors, "extra_val_paths": list(extra_val_paths),
                   "hamming_threshold": hamming_threshold, "rgba_thumbnail_mae_threshold": mae_threshold,
                   "dhash": "9x8 grayscale LANCZOS, 64 horizontal comparisons", "thumbnail": "16x16 RGBA LANCZOS"},
        "counts": {"train_rows": len(verified.train_rows), "validation_rows": len(verified.val_rows),
                   "validation_targets": len(targets), "pairs_compared": len(scheduled),
                   "matching_pairs": len(matches),
                   "validation_targets_with_training_match": len({row["validation_path"] for row in matches}),
                   "source_images_verified": len(cache)},
        "dataset_root": str(raw), "split_bundle": str(bundle),
        "bundle_summary_sha256": verified.summary_sha256, "artifact_sha256": verified.artifact_sha256,
        "source_sha256": {path: hashlib.sha256((project / path).read_bytes()).hexdigest() for path in source_paths},
        "selected_validation_paths": [row["relative_path"] for row in targets],
        "candidate_file": "cross_split_similarity_candidates.csv",
    }
    output.mkdir(parents=True, exist_ok=False)
    fields = ["validation_path", "training_path", "label", "dhash_hamming", "thumbnail_mae",
              "validation_group_id", "training_group_id", "different_group_ids", "review_status"]
    csv_write(output / report["candidate_file"], matches, fields)
    (output / "summary.json").write_text(json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, default=Path("archive"))
    parser.add_argument("--bundle", type=Path, default=Path("data/splits/primary27_seed42"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--samples-per-class", type=int, default=5)
    parser.add_argument("--neighbors", type=int, default=6)
    parser.add_argument("--hamming-threshold", type=int, default=4)
    parser.add_argument("--mae-threshold", type=float, default=8.0)
    parser.add_argument("--extra-val-path", action="append", default=[])
    args = parser.parse_args()
    report = audit(args.dataset_root, args.bundle, args.output, samples_per_class=args.samples_per_class,
                   neighbors=args.neighbors, hamming_threshold=args.hamming_threshold, mae_threshold=args.mae_threshold,
                   extra_val_paths=tuple(args.extra_val_path))
    print(json.dumps({key: report[key] for key in ("status", "counts", "independence_certified", "interpretation")}, indent=2))


if __name__ == "__main__":
    main()
