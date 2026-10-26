"""Prepare an UNAPPROVED train/validation candidate from the closed source pool.

Preserves legacy isolation groups and proposes extra within-class similarity
links. Exhaustive coverage means all pairs under this specified criterion, not
all semantic near-duplicates or signer/session identities. Never reads test.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import platform
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from src.data.inspect_dataset import check_ancestry, csv_write, inspect_file
from src.data.prepare_dataset import DisjointSetUnion, PRIMARY_CLASSES
from src.data.trainval import SPLIT_COLUMNS, VerifiedTrainVal, verify_train_val_bundle


def _hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _json(path: Path, value: dict) -> None:
    temporary = path.with_name("." + path.name + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def _source_pins(verified: VerifiedTrainVal) -> dict:
    return {"summary.json": verified.summary_sha256, **verified.artifact_sha256}


def extract_features(raw: Path, rows: list[dict], workers: int) -> tuple[np.ndarray, np.ndarray]:
    hashes = np.empty(len(rows), dtype=np.uint64)
    thumbnails = np.empty((len(rows), 1024), dtype=np.uint8)
    def read(item):
        index, row = item
        rel = row["relative_path"]
        record, thumbnail = inspect_file(raw, (index, rel, (raw / rel).lstat()))
        if (record.decode_status != "valid" or thumbnail is None
                or record.byte_sha256 != row["byte_sha256"]
                or record.pixel_sha256 != row["pixel_sha256"]):
            raise ValueError(f"Source image no longer matches its pinned audit: {rel}")
        return index, int(record.dhash64, 16), thumbnail
    # Executor.map preserves source ordering; only compact features are retained.
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for count, (index, value, thumbnail) in enumerate(pool.map(read, enumerate(rows)), 1):
            hashes[index] = value
            thumbnails[index] = np.frombuffer(thumbnail, dtype=np.uint8)
            if count % 5000 == 0:
                print(json.dumps({"phase": "features", "verified_images": count, "total": len(rows)}), flush=True)
    return hashes, thumbnails


def propose_components(rows: list[dict], hashes: np.ndarray, thumbnails: np.ndarray,
                       hamming: int = 4, mae: float = 8.0, chunk_size: int = 256) -> tuple[dict[str, str], list[dict], dict]:
    """Return proposed components and forest witnesses; never approve sessions."""
    if hashes.shape != (len(rows),) or thumbnails.shape != (len(rows), 1024):
        raise ValueError("Feature arrays do not match the source membership")
    dsu = DisjointSetUnion()
    forest = []
    def link(a, b, kind, distance=None, error=None):
        pa, pb = a["relative_path"], b["relative_path"]
        if dsu.find(pa) == dsu.find(pb):
            return
        dsu.union(pa, pb)
        forest.append({"edge_id": len(forest) + 1, "kind": kind, "path_a": pa, "path_b": pb,
                       "source_group_a": a["group_id"], "source_group_b": b["group_id"],
                       "legacy_split_a": a["split"], "legacy_split_b": b["split"],
                       "cross_legacy_split": a["split"] != b["split"],
                       "hamming_distance": distance, "thumbnail_mae": error,
                       "review_status": "preserved_legacy_isolation" if kind == "legacy_group" else "unreviewed_similarity_link"})
    old_first = {}
    by_label = defaultdict(list)
    for index, row in enumerate(rows):
        dsu.find(row["relative_path"])
        if row["group_id"] in old_first:
            link(old_first[row["group_id"]], row, "legacy_group")
        else:
            old_first[row["group_id"]] = row
        by_label[row["effective_label"]].append(index)
    coverage = {}
    for label in sorted(by_label):
        indices = np.asarray(by_label[label], dtype=np.int64)
        values = hashes[indices]
        tiny = thumbnails[indices].astype(np.int16)
        n = len(indices)
        stats = {"samples": n, "eligible_pairs": n * (n - 1) // 2,
                 "hamming_evaluated": 0, "mae_evaluated": 0,
                 "matching_pairs": 0, "cross_legacy_split_matches": 0}
        for i in range(n - 1):
            distances = np.bitwise_count(values[i + 1:] ^ values[i])
            stats["hamming_evaluated"] += len(distances)
            candidates = np.flatnonzero(distances <= hamming) + i + 1
            stats["mae_evaluated"] += len(candidates)
            for offset in range(0, len(candidates), chunk_size):
                subset = candidates[offset:offset + chunk_size]
                errors = np.abs(tiny[subset] - tiny[i]).mean(axis=1)
                for j, error in zip(subset[errors <= mae], errors[errors <= mae]):
                    a, b = rows[int(indices[i])], rows[int(indices[j])]
                    stats["matching_pairs"] += 1
                    stats["cross_legacy_split_matches"] += a["split"] != b["split"]
                    link(a, b, "proposed_same_label_near", int(distances[int(j) - i - 1]), float(error))
        if stats["hamming_evaluated"] != stats["eligible_pairs"]:
            raise RuntimeError("Incomplete within-class pair scan")
        coverage[label] = stats
        print(json.dumps({"phase": "near_scan", "label": label, **stats}), flush=True)
    members = defaultdict(list)
    for row in rows:
        members[dsu.find(row["relative_path"])].append(row["relative_path"])
    group_by_path = {}
    for paths in members.values():
        group_id = hashlib.sha256(("asl-candidate-trainval-v1\n" + "\n".join(sorted(paths))).encode()).hexdigest()
        for path in paths:
            group_by_path[path] = group_id
    return group_by_path, forest, coverage


def allocate_candidate(rows: list[dict], group_by_path: dict[str, str], seed: int) -> tuple[list[dict], list[dict], list[dict], dict]:
    groups = defaultdict(list)
    for row in rows:
        groups[group_by_path[row["relative_path"]]].append(row)
    targets = {split: Counter(row["effective_label"] for row in rows if row["split"] == split)
               for split in ("train", "val")}
    counts = {split: Counter() for split in targets}
    assigned = {}
    details = []
    ordered = sorted(groups, key=lambda group: (-len(groups[group]), hashlib.sha256(f"{seed}:{group}".encode()).hexdigest()))
    for group in ordered:
        labels = Counter(row["effective_label"] for row in groups[group])
        def delta(split):
            return sum(((counts[split][label] + amount - targets[split][label]) ** 2
                        - (counts[split][label] - targets[split][label]) ** 2) / max(targets[split][label], 1)
                       for label, amount in labels.items())
        split = min(("train", "val"), key=delta)
        assigned[group] = split
        counts[split].update(labels)
        details.append({"proposed_group_id": group, "size": len(groups[group]),
                        "label_counts": json.dumps(dict(sorted(labels.items())), sort_keys=True),
                        "legacy_split_counts": json.dumps(dict(Counter(row["split"] for row in groups[group])), sort_keys=True),
                        "proposed_split": split, "review_status": "unapproved_component"})
    output = {"train": [], "val": []}
    for row in rows:
        group = group_by_path[row["relative_path"]]
        output[assigned[group]].append({**row, "split": assigned[group], "group_id": group})
    label_components = {label: sum(any(row["effective_label"] == label for row in members) for members in groups.values())
                        for label in PRIMARY_CLASSES}
    impossible = [label for label, count in label_components.items() if count < 2]
    missing = {split: [label for label in PRIMARY_CLASSES if not counts[split][label]] for split in output}
    feasible = all(output.values()) and not any(missing.values())
    reason = ("class_coverage_impossible_under_proposed_components" if impossible
              else "allocation_failed_without_proof_of_infeasibility" if not feasible
              else "whole_group_allocation_available_pending_review")
    diagnostics = {"reason": reason, "single_component_classes": impossible,
                   "component_counts_per_class": label_components, "missing_classes": missing,
                   "coverage_satisfied": bool(feasible), "group_count": len(groups),
                   "largest_group_size": max(map(len, groups.values())),
                   "multi_label_components": sum(len(json.loads(d["label_counts"])) > 1 for d in details),
                   "targets": {s: dict(c) for s, c in targets.items()},
                   "actuals": {s: {label: counts[s][label] for label in PRIMARY_CLASSES} for s in counts}}
    return output["train"], output["val"], details, diagnostics


def validate_candidate(source_rows: list[dict], train_rows: list[dict], val_rows: list[dict], forest: list[dict]) -> dict:
    source = {row["relative_path"]: row for row in source_rows}
    output_rows = train_rows + val_rows
    output = {row["relative_path"]: row for row in output_rows}
    if len(source) != len(source_rows) or len(output) != len(output_rows) or set(output) != set(source):
        raise ValueError("Candidate must preserve the exact unique source pool")
    for split, records in (("train", train_rows), ("val", val_rows)):
        if any(row["split"] != split for row in records):
            raise ValueError("Candidate row split differs from its partition file")
    old_group_splits = defaultdict(set)
    for path, row in output.items():
        for key in ("class_id", "source_label", "effective_label", "byte_sha256", "pixel_sha256"):
            if row[key] != source[path][key]:
                raise ValueError(f"Candidate changed source metadata {key}: {path}")
        old_group_splits[source[path]["group_id"]].add(row["split"])
    if any(len(splits) != 1 for splits in old_group_splits.values()):
        raise ValueError("Candidate split an original isolation group")
    for key in ("relative_path", "group_id", "byte_sha256", "pixel_sha256"):
        if {row[key] for row in train_rows} & {row[key] for row in val_rows}:
            raise ValueError(f"Candidate train/validation {key} overlap")
    for edge in forest:
        if edge["path_a"] not in output or edge["path_b"] not in output:
            raise ValueError("Forest witness references a path outside the source pool")
        a, b = output[edge["path_a"]], output[edge["path_b"]]
        if a["split"] != b["split"] or a["group_id"] != b["group_id"]:
            raise ValueError("Candidate split a forest witness edge/component")
    return {"exact_pool_preserved": True, "source_metadata_preserved": True,
            "old_groups_isolated": True, "proposed_groups_isolated": True,
            "forest_edges_isolated": True, "exact_hash_isolation": True}


def verify_candidate_bundle(output_dir: Path) -> dict:
    """Validate a saved unapproved candidate without weakening production gates."""
    check_ancestry(output_dir.absolute())
    output = output_dir.resolve(strict=True)
    summary = json.loads((output / "summary.json").read_text(encoding="utf-8"))
    if (summary.get("status") not in {"candidate_review_required", "candidate_blocked"}
            or summary.get("ready") is not False or summary.get("ready_for_training") is not False
            or summary.get("approval_status") != "not_approved"):
        raise ValueError("Candidate must remain explicitly unapproved and not ready for training")
    expected_files = {"source_train.csv", "source_val.csv", "class_mapping.json", "preprocessing.json",
                      "features.npz", "train.csv", "val.csv", "group_witness_forest.csv", "proposed_groups.csv",
                      "membership_provenance.csv", "README.md"}
    pins = summary.get("output_artifact_sha256", {})
    if set(pins) != expected_files:
        raise ValueError("Candidate artifact hash map differs from the permitted file set")
    for name, digest in pins.items():
        check_ancestry(output / name)
        if _hash(output / name) != digest:
            raise ValueError(f"Candidate artifact SHA-256 mismatch: {name}")
    for source, snapshot in (("train.csv", "source_train.csv"), ("val.csv", "source_val.csv"),
                             ("class_mapping.json", "class_mapping.json"), ("preprocessing.json", "preprocessing.json")):
        if pins[snapshot] != summary["input_pins"][source]:
            raise ValueError(f"Source snapshot differs from its original pinned artifact: {source}")
    def read(name, fields=None):
        with (output / name).open(newline="", encoding="utf-8") as stream:
            reader = csv.DictReader(stream)
            if fields is not None and reader.fieldnames != fields:
                raise ValueError(f"Candidate CSV columns differ: {name}")
            return list(reader)
    source = read("source_train.csv", SPLIT_COLUMNS) + read("source_val.csv", SPLIT_COLUMNS)
    train, val = read("train.csv", SPLIT_COLUMNS), read("val.csv", SPLIT_COLUMNS)
    verification = validate_candidate(source, train, val, read("group_witness_forest.csv"))
    if summary["counts"]["source_pool"] != len(source) or summary["counts"]["train_samples"] != len(train) or summary["counts"]["val_samples"] != len(val):
        raise ValueError("Candidate counts differ from stored membership")
    coverage = bool(train and val) and all({row["effective_label"] for row in part} == set(PRIMARY_CLASSES) for part in (train, val))
    expected_status = "candidate_review_required" if coverage else "candidate_blocked"
    if summary["status"] != expected_status or summary["allocation"]["coverage_satisfied"] != coverage:
        raise ValueError("Candidate coverage/status differs from actual membership")
    verification.update(unapproved_gate_verified=True, artifact_hashes_verified=True,
                        source_snapshot_pins_verified=True, counts_and_status_verified=True)
    return verification


def prepare(dataset_root: Path, bundle_dir: Path, output_dir: Path, *, workers: int = 4,
            seed: int = 42, hamming: int = 4, mae: float = 8.0, chunk_size: int = 256) -> dict:
    if not 1 <= workers <= 16 or not 1 <= chunk_size <= 4096 or not 0 <= hamming <= 64 or not math.isfinite(mae) or not 0 <= mae <= 255:
        raise ValueError("Invalid workers, chunk size or similarity thresholds")
    for path in (dataset_root.absolute(), bundle_dir.absolute(), output_dir.absolute()):
        check_ancestry(path)
    raw, bundle = dataset_root.resolve(strict=True), bundle_dir.resolve(strict=True)
    output = output_dir.resolve(strict=False)
    for protected in (raw, bundle):
        if output == protected or output.is_relative_to(protected) or protected.is_relative_to(output):
            raise ValueError("Candidate output must be separate from raw/source bundle")
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite candidate directory: {output}")
    verified = verify_train_val_bundle(bundle)
    rows = sorted(verified.train_rows + verified.val_rows, key=lambda row: row["relative_path"])
    output.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    summary = {"schema_version": 1, "status": "candidate_incomplete", "ready": False,
               "ready_for_training": False, "approval_status": "not_approved",
               "created_at_utc": datetime.now(timezone.utc).isoformat(),
               "dependencies": {"python": platform.python_version(), "numpy": np.__version__},
               "scope": "closed_source_train_validation_pool_only", "test_partition_access": "not_used",
               "source_bundle": str(bundle), "dataset_root": str(raw), "input_pins": _source_pins(verified),
               "parameters": {"seed": seed, "workers": workers, "hamming_threshold": hamming,
                              "rgba_thumbnail_mae_threshold": mae, "mae_chunk_size": chunk_size},
               "interpretation": "Machine-proposed components are unreviewed; no signer/session or held-out independence certification.",
               "pair_scope": "All within-effective-class unordered pairs; cross-class constraints preserved only through legacy groups.",
               "groups_policy": "Preserve legacy multi-label isolation groups; propose extra same-label near links. Do not infer wrong labels.",
               "edge_output": "Spanning forest only; full evaluated/matching edge counts retained per class. No claim every matching edge is listed.",
               "feature_row_order": "Lexicographic relative_path order; identical to membership_provenance.csv row order.",
               "source_count": len(rows)}
    _json(output / "summary.json", summary)
    try:
        for name in ("train.csv", "val.csv"):
            (output / ("source_" + name)).write_bytes((bundle / name).read_bytes())
        for name in ("class_mapping.json", "preprocessing.json"):
            (output / name).write_bytes((bundle / name).read_bytes())
        hashes, thumbnails = extract_features(raw, rows, workers)
        np.savez_compressed(output / "features.npz", dhash64=hashes, rgba_thumbnail=thumbnails)
        groups, forest, coverage = propose_components(rows, hashes, thumbnails, hamming, mae, chunk_size)
        train, val, details, diagnostics = allocate_candidate(rows, groups, seed)
        verification = validate_candidate(rows, train, val, forest)
        if _source_pins(verify_train_val_bundle(bundle)) != summary["input_pins"]:
            raise ValueError("Source bundle changed during candidate generation")
        csv_write(output / "train.csv", train, SPLIT_COLUMNS)
        csv_write(output / "val.csv", val, SPLIT_COLUMNS)
        edge_fields = ["edge_id", "kind", "path_a", "path_b", "source_group_a", "source_group_b", "legacy_split_a",
                       "legacy_split_b", "cross_legacy_split", "hamming_distance", "thumbnail_mae", "review_status"]
        csv_write(output / "group_witness_forest.csv", forest, edge_fields)
        csv_write(output / "proposed_groups.csv", details,
                  ["proposed_group_id", "size", "label_counts", "legacy_split_counts", "proposed_split", "review_status"])
        provenance_rows = [{"relative_path": row["relative_path"], "legacy_split": row["split"],
                            "legacy_group_id": row["group_id"], "proposed_group_id": groups[row["relative_path"]]}
                           for row in rows]
        csv_write(output / "membership_provenance.csv", provenance_rows,
                  ["relative_path", "legacy_split", "legacy_group_id", "proposed_group_id"])
        summary.update({"status": "candidate_review_required" if diagnostics["coverage_satisfied"] else "candidate_blocked",
                        "counts": {"source_pool": len(rows), "train_samples": len(train), "val_samples": len(val),
                                   "eligible_same_class_pairs": sum(x["eligible_pairs"] for x in coverage.values()),
                                   "matching_same_class_pairs": sum(x["matching_pairs"] for x in coverage.values()),
                                   "matching_cross_legacy_split_pairs": sum(x["cross_legacy_split_matches"] for x in coverage.values()),
                                   "forest_witness_edges": len(forest)},
                        "pair_coverage": coverage, "allocation": diagnostics, "verification": verification,
                        "source_pins_unchanged_after": True, "elapsed_seconds": time.monotonic() - started})
        (output / "README.md").write_text(
            "# UNAPPROVED train/validation candidate\n\nStatus: " + summary["status"] +
            "\n\nDo not train or promote this candidate. No test partition is included or inspected.\n"
            "Near links are heuristic proposals, not approved capture/session labels.\n"
            "See summary.json for class coverage, proof of any blockage and complete defined-criterion pair counts.\n",
            encoding="utf-8")
        summary["output_artifact_sha256"] = {p.name: _hash(p) for p in sorted(output.iterdir()) if p.is_file() and p.name != "summary.json"}
        summary["source_sha256"] = {name: _hash(Path(__file__).resolve().parents[2] / name) for name in
                                    ("src/data/prepare_trainval_candidate.py", "src/data/inspect_dataset.py", "src/data/trainval.py")}
        _json(output / "summary.json", summary)
        summary["verification"].update(verify_candidate_bundle(output))
        _json(output / "summary.json", summary)
        return summary
    except BaseException as error:
        summary.update(status="candidate_failed", error=repr(error), elapsed_seconds=time.monotonic() - started)
        _json(output / "summary.json", summary)
        raise


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, default=Path("archive"))
    parser.add_argument("--bundle", type=Path, default=Path("data/splits/primary27_seed42"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    result = prepare(args.dataset_root, args.bundle, args.output, workers=args.workers)
    print(json.dumps({key: result[key] for key in ("status", "ready", "ready_for_training", "counts", "allocation", "elapsed_seconds")}, indent=2), flush=True)


if __name__ == "__main__":
    main()
