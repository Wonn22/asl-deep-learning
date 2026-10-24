from __future__ import annotations

import argparse
import base64
import csv
import hashlib
import html
import io
import json
import os
import re
import stat
import struct
import sys
import threading
import warnings
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFile


ImageFile.LOAD_TRUNCATED_IMAGES = False
ORDINARY_MODES = {"1", "L", "LA", "P", "PA", "RGB", "RGBA", "RGBX", "CMYK", "YCbCr", "HSV"}
KNOWN_LABELS = set("ABCDEFGHIJKLMNOPQRSTUVWXYZ") | {"del", "nothing", "space"}
DECODE_WARNING_LOCK = threading.Lock()
PIXEL_POLICY = (
    "asl-pixels-v1; SHA256; big-endian uint64 length-delimited domain, frame count, "
    "per-frame width/height, representation and payload; ordinary 8-bit modes become RGBA8; "
    "other modes use native mode and bytes; Pillow displayed/composited frames in order; "
    "alpha preserved; no EXIF transpose, ICC transform or resizing; timing excluded; "
    "only complete verified and fully loaded sequences receive a pixel hash"
)


@dataclass
class FileRecord:
    id: int
    source_set: str
    relative_path: str
    folder_label: str = ""
    label: str = ""
    label_origin: str = "unknown"
    layout_warning: str = ""
    extension: str = ""
    size_bytes: int | None = None
    mtime_ns: int | None = None
    byte_sha256: str = ""
    decode_status: str = "unreadable"
    error_stage: str = ""
    error: str = ""
    format: str = ""
    original_mode: str = ""
    width: int | None = None
    height: int | None = None
    frame_count: int = 0
    decoded_frame_count: int = 0
    frames: list[dict] = field(default_factory=list)
    warnings: list[dict] = field(default_factory=list)
    pixel_sha256: str = ""
    pixel_policy: str = PIXEL_POLICY
    exact_group: str = ""
    pixel_group: str = ""
    exact_crosslabel: bool = False
    pixel_crosslabel: bool = False
    exact_crosssource: bool = False
    pixel_crosssource: bool = False
    exact_unknownlabel: bool = False
    pixel_unknownlabel: bool = False
    dhash64: str = ""


@dataclass
class DuplicateGroup:
    id: str
    kind: str
    hash: str
    member_indices: list[int]
    labels: list[str]
    source_sets: list[str]
    crosslabel: bool
    crosssource: bool
    unknownlabel: bool


@dataclass
class NearCandidate:
    path_a: str
    path_b: str
    distance: int
    thumbnail_mae: float
    crossclass: bool
    crosssource: bool
    review_status: str = "unresolved_candidate"


def is_reparse(info: os.stat_result) -> bool:
    return stat.S_ISLNK(info.st_mode) or bool(getattr(info, "st_file_attributes", 0) & 0x400)


def check_ancestry(path: Path) -> None:
    for ancestor in reversed((path, *path.parents)):
        try:
            info = ancestor.lstat()
        except FileNotFoundError:
            continue
        if is_reparse(info):
            raise ValueError(f"Symlink/reparse-point ancestry refused: {ancestor}")


def validate_paths(dataset_root: Path, output: Path) -> tuple[Path, Path]:
    raw = Path(os.path.abspath(dataset_root))
    dest = Path(os.path.abspath(output))
    check_ancestry(raw)
    check_ancestry(dest)
    raw = raw.resolve(strict=True)
    dest = dest.resolve(strict=False)
    if not raw.is_dir():
        raise ValueError("Dataset root must be a directory")
    if dest == raw or dest.is_relative_to(raw) or raw.is_relative_to(dest):
        raise ValueError("Output must be outside raw and must not be an ancestor of raw")
    if dest.exists():
        raise FileExistsError(f"Output already exists; refusing overwrite: {dest}")
    return raw, dest


def layout(relative: str) -> dict:
    parts = Path(relative).parts
    result = dict(source_set="unknown", folder_label="", label="", label_origin="unknown")
    problems = []
    if parts[0] == "asl_alphabet_train":
        result["source_set"] = "train"
        if len(parts) >= 4 and parts[1] == "asl_alphabet_train":
            result.update(folder_label=parts[2], label=parts[2], label_origin="folder")
            if len(parts) != 4:
                problems.append("unexpected_nested_train_path")
        else:
            problems.append("unexpected_train_layout")
    elif parts[0] == "asl_alphabet_test":
        result["source_set"] = "supplied_test"
        if len(parts) == 3 and parts[1] == "asl_alphabet_test":
            match = re.fullmatch(r"(.+)_test\.[^.]+", parts[2])
            if match:
                result.update(label=match[1], label_origin="inferred_filename")
            else:
                problems.append("unresolved_test_filename")
        else:
            problems.append("unexpected_test_layout")
    else:
        problems.append("unexpected_source_path")
    if not result["label"]:
        problems.append("unresolved_label")
    elif result["label"] not in KNOWN_LABELS:
        problems.append("unexpected_label")
    result["layout_warning"] = ";".join(problems)
    return result


def inventory(root: Path) -> tuple[list[tuple[str, os.stat_result]], list[dict], list[dict]]:
    files, directories, issues = [], [], []
    pending = [root]
    while pending:
        folder = pending.pop()
        relative = folder.relative_to(root).as_posix()
        try:
            check_ancestry(folder)
            if not folder.resolve(strict=True).is_relative_to(root):
                raise ValueError("Traversal escaped dataset root")
            with os.scandir(folder) as iterator:
                entries = sorted(iterator, key=lambda entry: entry.name)
            parts = folder.relative_to(root).parts
            warning, label = "", ""
            if parts and parts[0] == "asl_alphabet_train":
                if len(parts) >= 3 and parts[1] == "asl_alphabet_train":
                    label = parts[2]
                    warning = "unexpected_label" if label not in KNOWN_LABELS else ""
                    if len(parts) > 3:
                        warning += ";unexpected_nested_train_directory"
                elif len(parts) > 1 and parts[1] != "asl_alphabet_train":
                    warning = "unexpected_train_directory"
            elif parts and parts[0] == "asl_alphabet_test":
                if len(parts) > 2 or (len(parts) == 2 and parts[1] != "asl_alphabet_test"):
                    warning = "unexpected_test_directory"
            elif parts:
                warning = "unexpected_source_directory"
            directories.append({"relative_path": relative, "entry_count": len(entries),
                                "empty": not entries, "folder_label": label,
                                "layout_warning": warning.strip(";")})
        except (OSError, ValueError) as exc:
            issues.append({"relative_path": relative, "stage": "traversal", "error": str(exc)})
            continue
        for entry in entries:
            path = Path(entry.path)
            rel = path.relative_to(root).as_posix()
            try:
                info = path.lstat()
                if is_reparse(info):
                    issues.append({"relative_path": rel, "stage": "traversal", "error": "symlink_or_reparse_point_not_followed"})
                elif stat.S_ISDIR(info.st_mode):
                    pending.append(path)
                elif stat.S_ISREG(info.st_mode):
                    files.append((rel, info))
                else:
                    issues.append({"relative_path": rel, "stage": "traversal", "error": "non_regular_entry_not_read"})
            except OSError as exc:
                issues.append({"relative_path": rel, "stage": "stat", "error": str(exc)})
    return sorted(files, key=lambda item: item[0]), sorted(directories, key=lambda item: item["relative_path"]), issues


def signature(info: os.stat_result) -> tuple:
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns


def read_original(root: Path, relative: str) -> tuple[bytes, os.stat_result, str]:
    path = root / relative
    check_ancestry(path)
    if not path.resolve(strict=True).is_relative_to(root):
        raise ValueError("Source escaped dataset root")
    before = path.lstat()
    if not stat.S_ISREG(before.st_mode) or is_reparse(before):
        raise ValueError("Source is no longer a regular non-reparse file")
    descriptor = os.open(path, os.O_RDONLY | getattr(os, "O_BINARY", 0) | getattr(os, "O_NOFOLLOW", 0))
    with os.fdopen(descriptor, "rb") as stream:
        opened = os.fstat(stream.fileno())
        data = stream.read()
        after_open = os.fstat(stream.fileno())
    after = path.lstat()
    changed = len({signature(info) for info in (before, opened, after_open, after)}) != 1
    changed = changed or len(data) != before.st_size or is_reparse(after)
    return data, before, "source_changed_during_read" if changed else ""


def inspect_file(root: Path, item: tuple[int, str, os.stat_result]) -> tuple[FileRecord, bytes | None]:
    index, relative, initial = item
    record = FileRecord(index, relative_path=relative, extension=Path(relative).suffix.lower(),
                        size_bytes=initial.st_size, mtime_ns=initial.st_mtime_ns, **layout(relative))
    thumbnail = None
    try:
        data, info, changed = read_original(root, relative)
        record.byte_sha256 = hashlib.sha256(data).hexdigest()
        if signature(info) != signature(initial):
            changed = "source_changed_since_inventory"
        if changed:
            record.decode_status, record.error_stage, record.error = "source_changed", "read", changed
            return record, None
    except (OSError, ValueError, MemoryError) as exc:
        record.decode_status = "resource_error" if isinstance(exc, MemoryError) else "unreadable"
        record.error_stage, record.error = "read", f"{type(exc).__name__}: {exc}"
        return record, None
    caught = []
    stage = "verify"
    try:
        with DECODE_WARNING_LOCK, warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            with Image.open(io.BytesIO(data)) as image:
                record.format, record.original_mode = image.format or "", image.mode
                record.width, record.height = image.size
                image.verify()
            stage = "decode_frames"
            digest = hashlib.sha256()
            domain = b"asl-pixels-v1"
            digest.update(struct.pack(">Q", len(domain)) + domain)
            with Image.open(io.BytesIO(data)) as image:
                record.frame_count = getattr(image, "n_frames", 1)
                digest.update(struct.pack(">Q", record.frame_count))
                for number in range(record.frame_count):
                    image.seek(number)
                    image.load()
                    representation = "RGBA8" if image.mode in ORDINARY_MODES else "native:" + image.mode
                    pixels = image.convert("RGBA").tobytes() if image.mode in ORDINARY_MODES else image.tobytes()
                    tag = representation.encode("utf-8")
                    digest.update(struct.pack(">QQQ", image.width, image.height, len(tag)) + tag)
                    digest.update(struct.pack(">Q", len(pixels)) + pixels)
                    record.frames.append({"index": number, "width": image.width, "height": image.height,
                                          "mode": image.mode, "representation": representation})
                    record.decoded_frame_count += 1
                    if record.frame_count == 1 and image.mode in ORDINARY_MODES:
                        rgba = image.convert("RGBA")
                        tiny = rgba.convert("L").resize((9, 8), Image.Resampling.LANCZOS).tobytes()
                        value = 0
                        for y in range(8):
                            for x in range(8):
                                value = (value << 1) | (tiny[y * 9 + x] > tiny[y * 9 + x + 1])
                        record.dhash64 = f"{value:016x}"
                        thumbnail = rgba.resize((16, 16), Image.Resampling.LANCZOS).tobytes()
            record.pixel_sha256, record.decode_status = digest.hexdigest(), "valid"
    except (MemoryError, Image.DecompressionBombError) as exc:
        record.decode_status, record.error_stage, record.error = "resource_error", stage, f"{type(exc).__name__}: {exc}"
    except Exception as exc:
        record.decode_status, record.error_stage, record.error = "invalid", stage, f"{type(exc).__name__}: {exc}"
    record.warnings = [{"category": warning.category.__name__, "message": str(warning.message)} for warning in caught]
    if record.decode_status != "valid":
        record.pixel_sha256, record.dhash64, thumbnail = "", "", None
    return record, thumbnail


def duplicate_groups(records: list[FileRecord]) -> list[DuplicateGroup]:
    groups = []
    for kind, attribute in (("exact", "byte_sha256"), ("pixel", "pixel_sha256")):
        index = defaultdict(list)
        for record in records:
            if getattr(record, attribute):
                index[getattr(record, attribute)].append(record)
        for digest, members in sorted(index.items()):
            if len(members) < 2:
                continue
            labels = sorted({member.label for member in members})
            sources = sorted({member.source_set for member in members})
            known = {label for label in labels if label}
            group = DuplicateGroup(f"{kind}_{len(groups) + 1:06d}", kind, digest,
                                   [member.id for member in members], labels, sources, len(known) > 1,
                                   len(sources) > 1, any(label not in KNOWN_LABELS for label in labels))
            groups.append(group)
            for member in members:
                setattr(member, kind + "_group", group.id)
                for flag in ("crosslabel", "crosssource", "unknownlabel"):
                    setattr(member, kind + "_" + flag, getattr(group, flag))
    return groups


def near_search(records: list[FileRecord], thumbnails: dict[int, bytes], *, candidate_cap: int,
                output_cap: int, successors: int = 8) -> tuple[list[NearCandidate], dict]:
    eligible = [record for record in records if record.dhash64]
    buckets = defaultdict(list)
    for record in eligible:
        value = int(record.dhash64, 16)
        for band in range(4):
            buckets[(band, (value >> (16 * band)) & 0xffff)].append(record)
    possible = sum(len(bucket) * (len(bucket) - 1) // 2 for bucket in buckets.values())
    scheduled = sum(sum(min(successors, len(bucket) - i - 1) for i in range(len(bucket))) for bucket in buckets.values())
    coverage = dict(method="bounded heuristic; no recall guarantee; not exhaustive; candidates require review",
                    bands=4, band_bits=16, successors=successors, hamming_threshold=4,
                    dhash_size=[9, 8], dhash_mode="L", resampling="LANCZOS",
                    bucket_sort=["dhash64", "relative_path"],
                    thumbnail_size=[16, 16], thumbnail_mode="RGBA", thumbnail_mae_threshold=8,
                    candidate_cap=candidate_cap, output_cap=output_cap, eligible=len(eligible),
                    skipped=len(records) - len(eligible), bucket_count=len(buckets),
                    crowded_buckets=sum(len(bucket) > successors + 1 for bucket in buckets.values()),
                    bucket_pair_occurrences=possible, bounded_pair_occurrences=scheduled,
                    possible_omitted_bucket_comparisons=possible - scheduled,
                    total_eligible_pairs=len(eligible) * (len(eligible) - 1) // 2,
                    pairs_not_evaluated=len(eligible) * (len(eligible) - 1) // 2,
                    comparisons_evaluated=0, hamming_comparisons=0, thumbnail_comparisons=0, canonical_pixel_pairs_excluded=0,
                    matching_candidates=0, output_truncated=False, cap_exhausted=False)
    seen, candidates = set(), []
    for key in sorted(buckets):
        bucket = sorted(buckets[key], key=lambda record: (record.dhash64, record.relative_path))
        for i, first in enumerate(bucket):
            for second in bucket[i + 1:i + 1 + successors]:
                pair = (min(first.id, second.id), max(first.id, second.id))
                if pair in seen:
                    continue
                if len(seen) >= candidate_cap:
                    coverage["cap_exhausted"] = True
                    coverage["unique_pairs_tracked"] = len(seen)
                    coverage["returned_pairs"] = len(candidates)
                    return candidates, coverage
                seen.add(pair)
                coverage["comparisons_evaluated"] += 1
                coverage["pairs_not_evaluated"] -= 1
                if len(seen) % 100_000 == 0:
                    print(f"Near search evaluated {len(seen)} unique pairs", file=sys.stderr, flush=True)
                if first.pixel_sha256 == second.pixel_sha256:
                    coverage["canonical_pixel_pairs_excluded"] += 1
                    continue
                coverage["hamming_comparisons"] += 1
                distance = (int(first.dhash64, 16) ^ int(second.dhash64, 16)).bit_count()
                if distance > 4:
                    continue
                coverage["thumbnail_comparisons"] += 1
                a, b = thumbnails[first.id], thumbnails[second.id]
                mae = float(np.abs(np.frombuffer(a, dtype=np.uint8).astype(np.int16)
                                   - np.frombuffer(b, dtype=np.uint8)).mean())
                if mae <= 8:
                    coverage["matching_candidates"] += 1
                    if len(candidates) < output_cap:
                        candidates.append(NearCandidate(first.relative_path, second.relative_path, distance, mae,
                                                        first.label != second.label, first.source_set != second.source_set))
                    else:
                        coverage["output_truncated"] = True
    coverage["unique_pairs_tracked"], coverage["returned_pairs"] = len(seen), len(candidates)
    return candidates, coverage


def csv_write(path: Path, rows: list[dict], columns: list[str]) -> None:
    with path.open("x", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: json.dumps(value, ensure_ascii=True) if isinstance(value, (list, dict)) else value
                             for key, value in row.items()})


def load_baseline(path: Path) -> dict[str, dict]:
    check_ancestry(path.absolute())
    with path.open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        required = {"relative_path", "size_bytes", "mtime_ns", "sha256"}
        if not required.issubset(reader.fieldnames or []):
            raise ValueError("Baseline must contain relative_path,size_bytes,mtime_ns,sha256")
        baseline = {}
        for row in reader:
            relative = row["relative_path"].replace("\\", "/")
            if Path(relative).is_absolute() or ".." in Path(relative).parts or relative in baseline:
                raise ValueError(f"Unsafe or repeated baseline path: {relative}")
            if not re.fullmatch(r"[0-9a-fA-F]{64}", row["sha256"]):
                raise ValueError(f"Invalid baseline SHA256: {relative}")
            baseline[relative] = dict(size_bytes=int(row["size_bytes"]), mtime_ns=int(row["mtime_ns"]),
                                      sha256=row["sha256"].lower())
        return baseline


def compare_snapshots(expected: dict, actual: dict) -> dict:
    before, after = set(expected), set(actual)
    changed = sorted(path for path in before & after if expected[path] != actual[path])
    unreadable = sorted(path for path, row in actual.items() if not row.get("sha256"))
    return {"passed": not (before ^ after or changed or unreadable), "additions": sorted(after - before),
            "removals": sorted(before - after), "modifications": changed, "unreadables": unreadable}


def source_thumbnail(root: Path, record: FileRecord, size: tuple[int, int]) -> Image.Image:
    data, _, changed = read_original(root, record.relative_path)
    if changed or hashlib.sha256(data).hexdigest() != record.byte_sha256:
        raise ValueError("Source changed before gallery read")
    with Image.open(io.BytesIO(data)) as image:
        image.seek(0)
        image.load()
        rgba = image.convert("RGBA")
        rgba.thumbnail(size, Image.Resampling.LANCZOS)
        canvas = Image.new("RGB", size, "#dedede")
        canvas.paste(rgba, ((size[0] - rgba.width) // 2, (size[1] - rgba.height) // 2), rgba.getchannel("A"))
        return canvas


def make_gallery(root: Path, output: Path, records: list[FileRecord], directories: list[dict]) -> tuple[list[dict], list[dict]]:
    grouped = defaultdict(list)
    for record in records:
        if record.source_set in {"train", "supplied_test"} and record.label:
            grouped[(record.source_set, record.label)]
            if record.decode_status == "valid":
                grouped[(record.source_set, record.label)].append(record)
    for folder in directories:
        parts = Path(folder["relative_path"]).parts
        if len(parts) == 3 and parts[:2] == ("asl_alphabet_train", "asl_alphabet_train"):
            grouped[("train", parts[2])]
    rows = sorted(grouped, key=lambda key: (key[0] != "train", key[1]))
    pages, samples, errors = [], [], []
    for start in range(0, max(1, len(rows)), 18):
        subset = rows[start:start + 18]
        page = Image.new("RGB", (1000, 70 + max(1, len(subset)) * 156), "white")
        draw = ImageDraw.Draw(page)
        draw.text((16, 12), "Observed classes. Train and supplied_test remain separate. Three spaced samples per class.", fill="black")
        if not subset:
            draw.text((16, 75), "No observed labeled classes or no readable dataset entries.", fill="black")
        page_name = "gallery.jpg" if not pages else f"gallery_{len(pages) + 1:03d}.jpg"
        for row_index, (source, label) in enumerate(subset):
            y = 50 + row_index * 156
            draw.text((12, y), f"{source} / {label}", fill="black")
            valid = sorted(grouped[(source, label)], key=lambda record: record.relative_path)
            if not valid:
                draw.text((180, y + 45), "No valid decoded samples for this observed class.", fill="black")
                continue
            indices = sorted({round(i * (len(valid) - 1) / 2) for i in range(3)})
            for slot, index in enumerate(indices):
                record = valid[index]
                x = 180 + slot * 270
                try:
                    page.paste(source_thumbnail(root, record, (120, 112)), (x, y))
                    draw.text((x, y + 114), Path(record.relative_path).name, fill="black")
                    samples.append(dict(gallery_file=page_name, source_set=source, label=label,
                                        manifest_id=record.id, relative_path=record.relative_path,
                                        x=x, y=y, width=120, height=112))
                except (OSError, ValueError, MemoryError) as exc:
                    errors.append({"relative_path": record.relative_path, "stage": "gallery", "error": str(exc)})
                    draw.text((x, y + 25), "Sample unavailable", fill="black")
        with (output / page_name).open("xb") as stream:
            page.save(stream, "JPEG", quality=88)
        pages.append(page_name)
    return samples, errors


def html_table(rows: list[dict]) -> str:
    if not rows:
        return "<p>None observed.</p>"
    columns = list(rows[0])
    return "<table><thead><tr>" + "".join(f"<th>{html.escape(column)}</th>" for column in columns) + "</tr></thead><tbody>" + "".join(
        "<tr>" + "".join(f"<td>{html.escape(str(row.get(column, '')))}</td>" for column in columns) + "</tr>" for row in rows) + "</tbody></table>"


def build_report(root: Path, output: Path, records: list[FileRecord], groups: list[DuplicateGroup],
                 near: list[NearCandidate], summary: dict) -> tuple[str, list[dict]]:
    escape = html.escape
    distribution = []
    maximum = max(1, max((row["files"] for row in summary["counts_by_source_label"]), default=0))
    for row in summary["counts_by_source_label"]:
        caption = f"{row['source_set']} / {row['label'] or '(unresolved)'}"
        distribution.append(f'<div class="barrow"><span>{escape(caption)}</span><meter min="0" max="{maximum}" value="{row["files"]}"></meter> {row["files"]} files, {row["valid"]} valid</div>')
    gallery = []
    for name in sorted(path.name for path in output.glob("gallery*.jpg")):
        encoded = base64.b64encode((output / name).read_bytes()).decode("ascii")
        gallery.append(f'<img class="gallery" src="data:image/jpeg;base64,{encoded}" alt="Class sample gallery {escape(name)}">')
    by_path = {record.relative_path: record for record in records}
    review_pairs, review_errors = [], []
    preview = sorted(near, key=lambda pair: (not pair.crossclass, not pair.crosssource,
                                            pair.distance, pair.thumbnail_mae, pair.path_a, pair.path_b))[:12]
    for pair in preview:
        parts = []
        for relative in (pair.path_a, pair.path_b):
            try:
                image = source_thumbnail(root, by_path[relative], (110, 110))
                buffer = io.BytesIO()
                image.save(buffer, "JPEG", quality=80)
                encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
                parts.append(f'<figure><img src="data:image/jpeg;base64,{encoded}" alt="Review sample"><figcaption>{escape(relative)}</figcaption></figure>')
            except (OSError, ValueError, MemoryError) as exc:
                review_errors.append({"relative_path": relative, "stage": "review_thumbnail", "error": str(exc)})
                parts.append(f"<p>{escape(relative)}. Thumbnail unavailable.</p>")
        review_pairs.append('<div class="pair">' + "".join(parts) + f"<p>Hamming {pair.distance}, RGBA MAE {pair.thumbnail_mae:.3f}. Unresolved candidate.</p></div>")
    sections = ["<!doctype html><html lang='en'><meta charset='utf-8'><title>Dataset inspection</title>",
                "<style>body{font:15px system-ui;margin:32px;max-width:1250px;color:#17212b}table{border-collapse:collapse;display:block;overflow:auto;max-height:460px}td,th{padding:6px;border:1px solid #bbb;text-align:left;overflow-wrap:anywhere}pre{white-space:pre-wrap;overflow-wrap:anywhere}meter{width:40%}.barrow span{display:inline-block;min-width:230px}.gallery{max-width:100%;height:auto}.pair{display:flex;gap:12px;align-items:center;flex-wrap:wrap}figure{margin:8px;max-width:300px}figcaption{overflow-wrap:anywhere}</style>",
                "<h1>Dataset inspection</h1><p>Inspection only. Every regular source file remains in the manifest. Invalid files and label conflicts are findings for review. No cleaning, exclusions, class indices, splitting or training.</p>",
                "<h2>Methods</h2><p>All non-reparse directories and regular files are inventoried recursively. Source labels remain verbatim. Train labels come from folders. Supplied test labels are explicitly inferred from filenames. Unexpected paths and labels remain unresolved findings. Byte hashes include invalid images. Pillow verifies and then reopens original bytes and loads every frame with strict truncation handling.</p>",
                f"<p>{escape(PIXEL_POLICY)}</p><p>dHash uses 9 by 8 grayscale LANCZOS. Near scoring uses a 16 by 16 RGBA LANCZOS thumbnail. Alpha contributes to MAE. Four 16-bit bands and sorted bounded successors select candidates. This bounded heuristic has no recall guarantee. Near pairs are review candidates, never mislabeled verdicts.</p>",
                "<h2>Status and raw preservation</h2><pre id='preservation'>__PRESERVATION__</pre>",
                "<h2>Class distribution</h2>" + "".join(distribution),
                "<h2>Counts</h2>" + html_table(summary["counts_by_source_label"])]
    for name in ("dimension", "mode", "extension", "source", "decode_status"):
        sections.append(f"<h3>{name}</h3>" + html_table(summary["counts_by_" + name]))
    sections.extend(["<h2>Source anomalies</h2>" + html_table(summary["source_anomalies"]),
                     "<h2>Directory inventory</h2>" + html_table(summary["directories"]),
                     "<h2>Near coverage</h2><pre>" + escape(json.dumps(summary["near_coverage"], indent=2)) + "</pre>",
                     "<h2>Exact byte and decoded-pixel duplicate groups</h2>"
                     + f"<p>Byte duplicate groups: {sum(group.kind == 'exact' for group in groups)}. "
                     + f"Decoded pixel duplicate groups: {sum(group.kind == 'pixel' for group in groups)}. "
                     + "All members remain unresolved. Cross-source overlap does not provide an independent evaluation set.</p>" + html_table([
                         dict(group_id=group.id, kind=group.kind, labels=group.labels, source_sets=group.source_sets,
                              crosslabel=group.crosslabel, crosssource=group.crosssource, unknownlabel=group.unknownlabel,
                              members=[records[index].relative_path for index in group.member_indices], review_status="unresolved")
                         for group in groups]),
                     "<h2>Near pairs for review</h2><p>Preview prioritizes retained cross-class pairs. Full retained candidates remain in near_duplicates.csv. These are not confirmed label errors.</p>" + ("".join(review_pairs) or "<p>No retained candidates.</p>"),
                     "<h2>Observed class gallery</h2><p>gallery_samples.csv links every thumbnail to its manifest row. Extra gallery pages remain separate local JPEG outputs. Empty or invalid-only classes have placeholders.</p>" + "".join(gallery),
                     "<h2>Output files</h2><p>manifest.csv, duplicate_members.csv, invalid_files.csv, near_duplicates.csv, summary.json, gallery_samples.csv and gallery JPEG pages are local companion artifacts.</p></html>"])
    return "\n".join(sections), review_errors


def audit(dataset_root: str | Path, output: str | Path, baseline: str | Path | None = None, *,
          workers: int = 4, near_candidate_cap: int = 2_000_000, near_output_cap: int = 10_000,
          near_successors: int = 8) -> dict:
    if not 1 <= workers <= 64 or near_candidate_cap < 1 or near_output_cap < 1 or not 1 <= near_successors <= 8:
        raise ValueError("workers must be 1..64, caps positive, near_successors 1..8")
    root, destination = validate_paths(Path(dataset_root), Path(output))
    reference = load_baseline(Path(baseline)) if baseline is not None else None
    print("Inventorying all regular files and actual directories", file=sys.stderr, flush=True)
    initial, directories, traversal_issues = inventory(root)
    validate_paths(root, destination)
    destination.mkdir(parents=True, exist_ok=False)
    records, thumbnails = [], {}
    items = [(index, relative, info) for index, (relative, info) in enumerate(initial)]
    with ThreadPoolExecutor(max_workers=workers) as executor:
        for record, thumbnail in executor.map(lambda item: inspect_file(root, item), items):
            records.append(record)
            if thumbnail is not None:
                thumbnails[record.id] = thumbnail
            if len(records) % 5000 == 0:
                print(f"Inspected {len(records)}/{len(initial)} files", file=sys.stderr, flush=True)
    during = {record.relative_path: dict(size_bytes=record.size_bytes, mtime_ns=record.mtime_ns, sha256=record.byte_sha256) for record in records}
    baseline_result = compare_snapshots(reference, during) if reference is not None else {"provided": False, "passed": None}
    baseline_result["provided"] = reference is not None
    groups = duplicate_groups(records)
    print(f"Bounded near search on {len(thumbnails)} eligible images", file=sys.stderr, flush=True)
    near, coverage = near_search(records, thumbnails, candidate_cap=near_candidate_cap,
                                 output_cap=near_output_cap, successors=near_successors)
    del thumbnails
    manifest_rows = [asdict(record) for record in records]
    columns = [item.name for item in fields(FileRecord)]
    csv_write(destination / "manifest.csv", manifest_rows, columns)
    csv_write(destination / "invalid_files.csv", [row for row in manifest_rows if row["decode_status"] != "valid"], columns)
    member_rows = []
    for group in groups:
        for index in group.member_indices:
            record = records[index]
            member_rows.append(dict(group_id=group.id, kind=group.kind, hash=group.hash, manifest_id=index,
                                    relative_path=record.relative_path, label=record.label, source_set=record.source_set,
                                    crosslabel=group.crosslabel, crosssource=group.crosssource,
                                    unknownlabel=group.unknownlabel, review_status="unresolved"))
    csv_write(destination / "duplicate_members.csv", member_rows,
              ["group_id", "kind", "hash", "manifest_id", "relative_path", "label", "source_set", "crosslabel", "crosssource", "unknownlabel", "review_status"])
    csv_write(destination / "near_duplicates.csv", [asdict(pair) for pair in near], [item.name for item in fields(NearCandidate)])
    samples, gallery_errors = make_gallery(root, destination, records, directories)
    csv_write(destination / "gallery_samples.csv", samples,
              ["gallery_file", "source_set", "label", "manifest_id", "relative_path", "x", "y", "width", "height"])
    classes = defaultdict(lambda: [0, 0])
    for record in records:
        classes[(record.source_set, record.label)][0] += 1
        classes[(record.source_set, record.label)][1] += record.decode_status == "valid"
    for folder in directories:
        parts = Path(folder["relative_path"]).parts
        if len(parts) == 3 and parts[:2] == ("asl_alphabet_train", "asl_alphabet_train"):
            classes[("train", parts[2])]
    summary = dict(schema_version=1, status="incomplete", file_count=len(records),
                   valid_files=sum(record.decode_status == "valid" for record in records),
                   invalid_or_unreadable_files=sum(record.decode_status != "valid" for record in records),
                   workers=workers, execution_policy="Parallel original-byte reads and SHA256; Pillow decode serialized to isolate Python 3.12 warning capture",
                   pixel_policy=PIXEL_POLICY, directories=directories,
                   source_anomalies=[dict(relative_path=record.relative_path, stage="layout", error=record.layout_warning)
                                     for record in records if record.layout_warning]
                                    + [dict(relative_path=folder["relative_path"], stage="directory_layout", error=folder["layout_warning"])
                                       for folder in directories if folder["layout_warning"]] + traversal_issues,
                   traversal_issues=traversal_issues, gallery_errors=gallery_errors,
                   counts_by_source_label=[dict(source_set=source, label=label, files=count[0], valid=count[1])
                                           for (source, label), count in sorted(classes.items())],
                   duplicate_groups=[asdict(group) for group in groups], near_coverage=coverage,
                   baseline_reconciliation=baseline_result,
                   raw_preservation={"passed": False, "final_check": "pending"})
    for name, getter in (("dimension", lambda r: f"{r.width}x{r.height}" if r.width is not None else "unknown"),
                         ("mode", lambda r: r.original_mode or "unknown"),
                         ("extension", lambda r: r.extension or "(none)"),
                         ("source", lambda r: r.source_set), ("decode_status", lambda r: r.decode_status)):
        summary["counts_by_" + name] = [{name: value, "files": count} for value, count in sorted(Counter(getter(record) for record in records).items())]
    report, review_errors = build_report(root, destination, records, groups, near, summary)
    summary["gallery_errors"].extend(review_errors)
    print("Re-enumerating and SHA256 hashing every raw file for preservation check", file=sys.stderr, flush=True)
    final_entries, final_directories, final_issues = inventory(root)
    final = {}
    read_issues = []
    for index, (relative, info) in enumerate(final_entries):
        row = dict(size_bytes=info.st_size, mtime_ns=info.st_mtime_ns, sha256="")
        try:
            data, before, changed = read_original(root, relative)
            if changed or signature(info) != signature(before):
                raise ValueError(changed or "Source changed since final inventory")
            row["sha256"] = hashlib.sha256(data).hexdigest()
        except (OSError, ValueError, MemoryError) as exc:
            read_issues.append({"relative_path": relative, "stage": "final_read", "error": str(exc)})
        final[relative] = row
        if (index + 1) % 5000 == 0:
            print(f"Rehashed {index + 1}/{len(final_entries)} files", file=sys.stderr, flush=True)
    preservation = compare_snapshots(during, final)
    preservation["baseline_to_final"] = compare_snapshots(reference, final) if reference is not None else None
    preservation["directory_inventory_unchanged"] = directories == final_directories
    preservation["issues"] = traversal_issues + final_issues + read_issues + summary["gallery_errors"]
    preservation["read_changes"] = [record.relative_path for record in records if record.decode_status == "source_changed"]
    preservation["passed"] = (preservation["passed"] and not preservation["issues"] and not preservation["read_changes"]
                              and preservation["directory_inventory_unchanged"]
                              and (reference is None or (baseline_result["passed"] and preservation["baseline_to_final"]["passed"])))
    preservation["evidence"] = "All regular-file relative paths, sizes, mtime_ns and SHA256 at audit read versus final full re-enumeration/rehash; independent baseline also reconciled when provided. Directory entries and traversal errors checked. No source writes or utime calls."
    preservation["limitation"] = "Point-in-time checks cannot detect a concurrent change and restoration between reads or changes after final reads. Path checks reject observed reparse ancestry; an adversarial concurrent path swap cannot be ruled out by portable path checks. atime is not preservation evidence."
    summary["raw_preservation"] = preservation
    summary["status"] = "complete" if preservation["passed"] else "incomplete"
    summary["exit_code"] = 0 if preservation["passed"] else 1
    with (destination / "report.html").open("x", encoding="utf-8") as stream:
        stream.write(report.replace("__PRESERVATION__", html.escape(json.dumps(
            dict(status=summary["status"], raw_preservation=preservation, baseline_reconciliation=baseline_result), indent=2)), 1))
    with (destination / "summary.json").open("x", encoding="utf-8") as stream:
        json.dump(summary, stream, ensure_ascii=True, indent=2)
    print(f"Audit {summary['status']}. {len(records)} files, {summary['valid_files']} valid. Exit {summary['exit_code']}", file=sys.stderr, flush=True)
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Read-only ASL dataset audit with bounded near-duplicate review candidates.")
    parser.add_argument("--dataset-root", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--baseline", type=Path)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--near-candidate-cap", type=int, default=2_000_000)
    parser.add_argument("--near-output-cap", type=int, default=10_000)
    parser.add_argument("--near-successors", type=int, default=8)
    args = parser.parse_args(argv)
    try:
        result = audit(args.dataset_root, args.output, args.baseline, workers=args.workers,
                       near_candidate_cap=args.near_candidate_cap, near_output_cap=args.near_output_cap,
                       near_successors=args.near_successors)
        return result["exit_code"]
    except (OSError, ValueError, MemoryError) as exc:
        print(f"Audit refused or incomplete: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
