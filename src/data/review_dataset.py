from __future__ import annotations

import argparse
import csv
import hashlib
import html
import io
import json
import os
import platform
import stat
import sys
import urllib.parse
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path

# Handle import when run directly as script from arbitrary working directories
try:
    from src.data.inspect_dataset import (
        check_ancestry,
        csv_write,
        read_original,
    )
except ModuleNotFoundError:
    _root = Path(__file__).resolve().parents[2]
    if str(_root) not in sys.path:
        sys.path.insert(0, str(_root))
    from src.data.inspect_dataset import (
        check_ancestry,
        csv_write,
        read_original,
    )

import numpy as np
from PIL import Image


@dataclass
class ReviewCandidate:
    pair_id: str
    pair_type: str
    path_a: str
    path_b: str
    label_a: str
    label_b: str
    label_pair: str
    source_a: str
    source_b: str
    byte_sha256_a: str
    byte_sha256_b: str
    pixel_sha256_a: str
    pixel_sha256_b: str
    dhash64_a: str
    dhash64_b: str
    distance: int
    thumbnail_mae: float
    in_old_near_duplicates: bool
    decision: str = "unresolved"
    proposed_action: str = "needs_manual_review"
    rationale: str = ""
    reviewer: str = ""
    reviewed_at_utc: str = ""
    review_note: str = ""
    approval_status: str = "not_approved"


REVIEW_CANDIDATE_COLUMNS = [
    "pair_id",
    "pair_type",
    "path_a",
    "path_b",
    "label_a",
    "label_b",
    "label_pair",
    "source_a",
    "source_b",
    "byte_sha256_a",
    "byte_sha256_b",
    "pixel_sha256_a",
    "pixel_sha256_b",
    "dhash64_a",
    "dhash64_b",
    "distance",
    "thumbnail_mae",
    "in_old_near_duplicates",
    "decision",
    "proposed_action",
    "rationale",
    "reviewer",
    "reviewed_at_utc",
    "review_note",
    "approval_status",
]

RESPONSIVE_CSS = """
* { box-sizing: border-box; }
.pair-info { min-width: 0; overflow-wrap: anywhere; }
.pair-images { max-width: 100%; flex-wrap: wrap; }
.nav-bar { gap: 8px; flex-wrap: wrap; }
code { overflow-wrap: anywhere; }
"""


def validate_review_paths(dataset_root: Path, audit_dir: Path, output_dir: Path) -> tuple[Path, Path, Path]:
    raw = Path(os.path.abspath(dataset_root))
    audit = Path(os.path.abspath(audit_dir))
    dest = Path(os.path.abspath(output_dir))

    check_ancestry(raw)
    check_ancestry(audit)
    check_ancestry(dest)

    raw = raw.resolve(strict=True)
    audit = audit.resolve(strict=True)
    dest = dest.resolve(strict=False)

    if not raw.is_dir():
        raise ValueError(f"Dataset root must be a directory: {raw}")
    if not audit.is_dir():
        raise ValueError(f"Audit directory must be a directory: {audit}")

    for other, name in ((raw, "dataset root"), (audit, "audit directory")):
        if dest == other or dest.is_relative_to(other) or other.is_relative_to(dest):
            raise ValueError(f"Output must be outside {name} and must not be an ancestor of {name}")

    if dest.exists():
        raise FileExistsError(f"Output directory already exists; refusing overwrite: {dest}")

    return raw, audit, dest


def load_manifest(manifest_path: Path) -> list[dict]:
    check_ancestry(manifest_path.absolute())
    with manifest_path.open("r", newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        required = {
            "id",
            "relative_path",
            "label",
            "source_set",
            "byte_sha256",
            "pixel_sha256",
            "dhash64",
        }
        if not required.issubset(reader.fieldnames or []):
            raise ValueError(f"Manifest missing required columns: {required - set(reader.fieldnames or [])}")

        records = []
        seen_paths = set()
        seen_ids = set()
        for row in reader:
            raw_id = row.get("id", "").strip()
            if not raw_id:
                raise ValueError("Empty manifest id encountered")
            rec_id = int(raw_id)
            if rec_id in seen_ids:
                raise ValueError(f"Duplicate manifest id: {rec_id}")
            seen_ids.add(rec_id)

            relative = (row.get("relative_path") or "").replace("\\", "/").strip()
            if not relative:
                raise ValueError(f"Empty relative path in manifest row id {rec_id}")
            path_obj = Path(relative)
            if path_obj.is_absolute() or path_obj.drive or not path_obj.parts or ".." in path_obj.parts or relative == ".":
                raise ValueError(f"Unsafe relative path in manifest: {relative}")
            if relative in seen_paths:
                raise ValueError(f"Duplicate relative path in manifest: {relative}")
            seen_paths.add(relative)

            row["id"] = rec_id
            row["relative_path"] = relative
            records.append(row)

    return records


def load_old_crossclass_pairs(near_duplicates_path: Path | None) -> set[tuple[str, str]]:
    if near_duplicates_path is None or not near_duplicates_path.is_file():
        return set()
    check_ancestry(near_duplicates_path.absolute())
    pairs = set()
    with near_duplicates_path.open("r", newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        for row in reader:
            if row.get("crossclass") in ("True", "true", "1"):
                pa = row["path_a"].replace("\\", "/")
                pb = row["path_b"].replace("\\", "/")
                pairs.add((min(pa, pb), max(pa, pb)))
    return pairs


def make_pair_id(path_a: str, path_b: str) -> str:
    canonical = f"{min(path_a, path_b)}\t{max(path_a, path_b)}"
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def derive_exact_test_train_cases(records: list[dict]) -> list[ReviewCandidate]:
    groups = defaultdict(list)
    for r in records:
        group_id = r.get("exact_group")
        if group_id:
            groups[group_id].append(r)

    candidates = []
    for group_id, members in sorted(groups.items()):
        sources = {m["source_set"] for m in members}
        if "supplied_test" in sources and "train" in sources:
            test_members = [m for m in members if m["source_set"] == "supplied_test"]
            train_members = [m for m in members if m["source_set"] == "train"]
            for test_m in test_members:
                for train_m in train_members:
                    if test_m["relative_path"] == train_m["relative_path"]:
                        continue
                    if not test_m["byte_sha256"] or test_m["byte_sha256"] != train_m["byte_sha256"]:
                        raise ValueError(f"Inconsistent exact group: {group_id}")
                    pa, pb = sorted([test_m["relative_path"], train_m["relative_path"]])
                    ra = test_m if pa == test_m["relative_path"] else train_m
                    rb = train_m if pb == train_m["relative_path"] else test_m
                    pair_id = make_pair_id(pa, pb)
                    label_a = ra["label"]
                    label_b = rb["label"]
                    label_pair = f"{min(label_a, label_b)} / {max(label_a, label_b)}"
                    candidates.append(
                        ReviewCandidate(
                            pair_id=pair_id,
                            pair_type="exact_test_train_overlap",
                            path_a=pa,
                            path_b=pb,
                            label_a=label_a,
                            label_b=label_b,
                            label_pair=label_pair,
                            source_a=ra["source_set"],
                            source_b=rb["source_set"],
                            byte_sha256_a=ra["byte_sha256"],
                            byte_sha256_b=rb["byte_sha256"],
                            pixel_sha256_a=ra["pixel_sha256"],
                            pixel_sha256_b=rb["pixel_sha256"],
                            dhash64_a=ra.get("dhash64", ""),
                            dhash64_b=rb.get("dhash64", ""),
                            distance=0,
                            thumbnail_mae=0.0,
                            in_old_near_duplicates=False,
                            decision="unresolved",
                            proposed_action="do_not_use_as_independent_test",
                            rationale="Byte-identik antara supplied_test dan train; usulan do_not_use_as_independent_test belum disetujui, belum ada eksklusi yang diterapkan.",
                        )
                    )
    return candidates


def load_verified_thumbnail(dataset_root: Path, record: dict) -> bytes:
    relative = record["relative_path"]
    data, _, changed = read_original(dataset_root, relative)
    actual_byte_sha = hashlib.sha256(data).hexdigest()
    expected_byte_sha = record["byte_sha256"]
    if changed or actual_byte_sha != expected_byte_sha:
        raise ValueError(
            f"Strict byte check failed for {relative}: changed='{changed}', "
            f"expected={expected_byte_sha}, actual={actual_byte_sha}"
        )

    with Image.open(io.BytesIO(data)) as img:
        img.seek(0)
        img.load()
        rgba = img.convert("RGBA")
        thumb = rgba.resize((16, 16), Image.Resampling.LANCZOS)
        return thumb.tobytes()


def verify_raw_byte_integrity(dataset_root: Path, records: list[dict]) -> None:
    for rec in records:
        relative = rec["relative_path"]
        data, _, changed = read_original(dataset_root, relative)
        actual_sha = hashlib.sha256(data).hexdigest()
        expected_sha = rec["byte_sha256"]
        if changed or actual_sha != expected_sha:
            raise ValueError(
                f"Strict byte check failed for {relative}: changed='{changed}', "
                f"expected={expected_sha}, actual={actual_sha}"
            )


def find_crosslabel_near_matches(
    dataset_root: Path,
    records: list[dict],
    old_crossclass_pairs: set[tuple[str, str]],
    *,
    candidate_cap: int = 2_000_000,
    successors: int = 8,
    hamming_threshold: int = 4,
    mae_threshold: float = 8.0,
) -> tuple[list[ReviewCandidate], dict]:
    eligible = [r for r in records if r.get("dhash64")]
    buckets = defaultdict(list)
    for record in eligible:
        val = int(record["dhash64"], 16)
        for band in range(4):
            buckets[(band, (val >> (16 * band)) & 0xFFFF)].append(record)

    possible_bucket_pairs = sum(len(b) * (len(b) - 1) // 2 for b in buckets.values())
    scheduled_bucket_pairs = sum(
        sum(min(successors, len(b) - i - 1) for i in range(len(b))) for b in buckets.values()
    )

    seen = set()
    hamming_pass_pairs = []
    needed_record_ids = set()
    unique_scheduled_count = 0
    cap_exhausted = False

    for key in sorted(buckets.keys()):
        bucket = sorted(buckets[key], key=lambda r: (r["dhash64"], r["relative_path"]))
        for i, first in enumerate(bucket):
            for second in bucket[i + 1 : i + 1 + successors]:
                pair_key = (min(first["id"], second["id"]), max(first["id"], second["id"]))
                if pair_key in seen:
                    continue
                if len(seen) >= candidate_cap:
                    cap_exhausted = True
                    break
                seen.add(pair_key)
                unique_scheduled_count += 1

                if first["pixel_sha256"] == second["pixel_sha256"]:
                    continue

                if first["label"] == second["label"]:
                    continue

                dist = (int(first["dhash64"], 16) ^ int(second["dhash64"], 16)).bit_count()
                if dist <= hamming_threshold:
                    hamming_pass_pairs.append((first, second, dist))
                    needed_record_ids.add(first["id"])
                    needed_record_ids.add(second["id"])

            if len(seen) >= candidate_cap:
                cap_exhausted = True
                break
        if len(seen) >= candidate_cap:
            cap_exhausted = True
            break

    id_to_record = {r["id"]: r for r in records if r["id"] in needed_record_ids}
    thumbnails = {}
    for rec_id, rec in sorted(id_to_record.items(), key=lambda item: item[1]["relative_path"]):
        thumbnails[rec_id] = load_verified_thumbnail(dataset_root, rec)

    candidates = []
    canonical_pairs = []

    for first, second, dist in hamming_pass_pairs:
        a_bytes = thumbnails[first["id"]]
        b_bytes = thumbnails[second["id"]]
        mae = float(
            np.abs(
                np.frombuffer(a_bytes, dtype=np.uint8).astype(np.int16)
                - np.frombuffer(b_bytes, dtype=np.uint8)
            ).mean()
        )
        if mae <= mae_threshold:
            pa, pb = sorted([first["relative_path"], second["relative_path"]])
            ra = first if pa == first["relative_path"] else second
            rb = second if pb == second["relative_path"] else first
            pair_id = make_pair_id(pa, pb)
            label_a = ra["label"]
            label_b = rb["label"]
            label_pair = f"{min(label_a, label_b)} / {max(label_a, label_b)}"
            in_old = (pa, pb) in old_crossclass_pairs

            candidates.append(
                ReviewCandidate(
                    pair_id=pair_id,
                    pair_type="crosslabel_near",
                    path_a=pa,
                    path_b=pb,
                    label_a=label_a,
                    label_b=label_b,
                    label_pair=label_pair,
                    source_a=ra["source_set"],
                    source_b=rb["source_set"],
                    byte_sha256_a=ra["byte_sha256"],
                    byte_sha256_b=rb["byte_sha256"],
                    pixel_sha256_a=ra["pixel_sha256"],
                    pixel_sha256_b=rb["pixel_sha256"],
                    dhash64_a=ra["dhash64"],
                    dhash64_b=rb["dhash64"],
                    distance=dist,
                    thumbnail_mae=mae,
                    in_old_near_duplicates=in_old,
                    decision="unresolved",
                    proposed_action="needs_manual_review",
                    rationale="Kandidat kemiripan heuristik lintas label (Hamming<=4, MAE<=8); dapat dipengaruhi latar belakang, pose, atau pencahayaan; belum ditinjau secara manual.",
                )
            )
            canonical_pairs.append((pa, pb))

    canonical_pairs.sort()
    canonical_text = "\n".join("\t".join(pair) for pair in canonical_pairs)
    sorted_path_pairs_sha256 = hashlib.sha256(canonical_text.encode("utf-8")).hexdigest()

    label_pair_counts = Counter(c.label_pair for c in candidates)
    total_eligible = len(eligible)
    total_possible_eligible_pairs = total_eligible * (total_eligible - 1) // 2

    coverage = {
        "method": "bounded heuristic; no recall guarantee; not exhaustive; candidates require review",
        "candidate_cap": candidate_cap,
        "cap_exhausted": cap_exhausted,
        "successors": successors,
        "bands": 4,
        "band_bits": 16,
        "hamming_threshold": hamming_threshold,
        "thumbnail_mae_threshold": mae_threshold,
        "output_truncated": False,
        "eligible_records": total_eligible,
        "total_possible_eligible_pairs": total_possible_eligible_pairs,
        "bucket_count": len(buckets),
        "bucket_pair_occurrences": possible_bucket_pairs,
        "bounded_pair_occurrences": scheduled_bucket_pairs,
        "unique_scheduled_pairs": unique_scheduled_count,
        "crosslabel_hamming_pairs": len(hamming_pass_pairs),
        "thumbnail_files_verified": len(thumbnails),
        "matching_crosslabel_pairs": len(candidates),
        "sorted_path_pairs_sha256": sorted_path_pairs_sha256,
        "label_pairs": dict(sorted(label_pair_counts.items())),
        "old_crossclass_pairs_checked": len(old_crossclass_pairs),
        "old_crossclass_retained": sum(1 for c in candidates if c.in_old_near_duplicates),
    }

    return candidates, coverage


def compute_relative_url(from_dir: Path, target_file: Path) -> str:
    rel = os.path.relpath(target_file, from_dir).replace("\\", "/")
    return urllib.parse.quote(rel, safe="/:.-_")


def build_paginated_gallery(
    dataset_root: Path,
    output_dir: Path,
    candidates: list[ReviewCandidate],
    coverage: dict,
    exact_count: int,
    page_size: int = 100,
) -> None:
    pages_dir = output_dir / "pages"
    pages_dir.mkdir(parents=True, exist_ok=True)

    total_candidates = len(candidates)
    num_pages = max(1, (total_candidates + page_size - 1) // page_size)

    # Map label pairs to the first page number where they appear
    label_pair_first_page = {}
    label_pair_first_id = {}
    type_first_page = {}
    for idx, c in enumerate(candidates):
        page_num = (idx // page_size) + 1
        if c.label_pair not in label_pair_first_page:
            label_pair_first_page[c.label_pair] = page_num
            label_pair_first_id[c.label_pair] = c.pair_id
        if c.pair_type not in type_first_page:
            type_first_page[c.pair_type] = page_num

    label_pair_counts = Counter(c.label_pair for c in candidates)

    index_html_path = output_dir / "index.html"
    index_cases_slice = candidates[:20]
    preview_items = []
    for c in index_cases_slice:
        preview_items.append(
            {
                "id": c.pair_id,
                "type": c.pair_type,
                "pair": c.label_pair,
                "dist": c.distance,
                "mae": round(c.thumbnail_mae, 3),
                "pa": compute_relative_url(output_dir, dataset_root / c.path_a),
                "pb": compute_relative_url(output_dir, dataset_root / c.path_b),
                "na": Path(c.path_a).name,
                "nb": Path(c.path_b).name,
                "la": c.label_a,
                "lb": c.label_b,
                "sa": c.source_a,
                "sb": c.source_b,
                "dec": c.decision,
            }
        )

    # Build filter navigation sections
    type_links_html = " ".join(
        f'<a href="pages/page_{page_num:04d}.html" class="nav-chip">{html.escape(ptype)} (Hal {page_num})</a>'
        for ptype, page_num in sorted(type_first_page.items())
    )

    label_pairs_rows = []
    for lp, count in sorted(label_pair_counts.items()):
        p_num = label_pair_first_page[lp]
        label_pairs_rows.append(
            f'<tr><td><a href="pages/page_{p_num:04d}.html#case_{label_pair_first_id[lp]}" '
            f'class="lp-link"><strong>{html.escape(lp)}</strong></a></td>'
            f'<td>{count:,} kasus</td><td><a href="pages/page_{p_num:04d}.html">Buka Hal {p_num}</a></td></tr>'
        )

    preview_json = json.dumps(preview_items).replace("<", "\\u003c")
    index_content = f"""<!doctype html>
<html lang="id">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Galeri Peninjauan Dataset ASL</title>
  <style>
    :root {{
      --bg: #f8fafc;
      --card-bg: #ffffff;
      --border: #cbd5e1;
      --text: #0f172a;
      --muted: #64748b;
      --primary: #0284c7;
      --tag-exact: #f59e0b;
      --tag-near: #3b82f6;
    }}
    * {{ box-sizing: border-box; }}
    body {{
      font-family: system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
      margin: 0;
      padding: 24px;
      background: var(--bg);
      color: var(--text);
      line-height: 1.5;
    }}
    .container {{ max-width: 1200px; margin: 0 auto; }}
    h1 {{ font-size: 26px; margin: 0 0 8px 0; color: #0369a1; }}
    .subtitle {{ color: var(--muted); margin-bottom: 24px; }}
    .stats-grid {{
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(220px, 1fr));
      gap: 16px;
      margin-bottom: 24px;
    }}
    .stat-card {{
      background: var(--card-bg);
      padding: 16px;
      border: 1px solid var(--border);
      border-radius: 8px;
    }}
    .stat-num {{ font-size: 24px; font-weight: bold; color: var(--primary); }}
    .stat-label {{ font-size: 14px; color: var(--muted); }}
    .notice {{
      background: #eff6ff;
      border-left: 4px solid var(--primary);
      padding: 14px 16px;
      border-radius: 4px;
      margin-bottom: 24px;
      font-size: 14px;
    }}
    .section-card {{
      background: var(--card-bg);
      padding: 20px;
      border: 1px solid var(--border);
      border-radius: 8px;
      margin-bottom: 24px;
    }}
    .pages-links {{
      display: flex;
      flex-wrap: wrap;
      gap: 8px;
      max-height: 160px;
      overflow-y: auto;
      margin-top: 10px;
    }}
    .pages-links a, .nav-chip {{
      display: inline-block;
      padding: 4px 10px;
      background: #f1f5f9;
      border: 1px solid var(--border);
      border-radius: 4px;
      text-decoration: none;
      color: var(--text);
      font-size: 13px;
    }}
    .pages-links a:hover, .nav-chip:hover {{ background: #e2e8f0; }}
    .filter-table-wrap {{
      max-height: 280px;
      overflow-y: auto;
      border: 1px solid var(--border);
      border-radius: 6px;
      margin-top: 12px;
    }}
    table {{ width: 100%; border-collapse: collapse; font-size: 14px; }}
    th, td {{ padding: 8px 12px; border-bottom: 1px solid #e2e8f0; text-align: left; }}
    th {{ background: #f8fafc; position: sticky; top: 0; }}
    .lp-link {{ color: var(--primary); text-decoration: none; }}
    .lp-link:hover {{ text-decoration: underline; }}
    .pair-card {{
      border: 1px solid var(--border);
      border-radius: 6px;
      padding: 12px;
      margin-bottom: 16px;
      display: flex;
      flex-wrap: wrap;
      gap: 16px;
      align-items: center;
    }}
    .pair-images {{
      display: flex;
      gap: 12px;
    }}
    .img-box {{ text-align: center; font-size: 12px; }}
    .img-box img {{
      width: 140px;
      height: 140px;
      object-fit: cover;
      border: 1px solid var(--border);
      border-radius: 4px;
      display: block;
      margin-bottom: 4px;
    }}
    .pair-info {{ flex: 1; min-width: 260px; font-size: 14px; }}
    .badge {{
      display: inline-block;
      padding: 2px 8px;
      border-radius: 4px;
      font-size: 12px;
      font-weight: 600;
    }}
    .badge-exact {{ background: #fef3c7; color: #92400e; }}
    .badge-near {{ background: #dbeafe; color: #1e40af; }}
    .badge-unresolved {{ background: #f1f5f9; color: #475569; }}
    code {{ background: #f1f5f9; padding: 2px 4px; border-radius: 4px; font-size: 12px; }}
  </style>
</head>
<body>
  <div class="container">
    <h1>Galeri Peninjauan Pasangan Dataset ASL</h1>
    <div class="subtitle">Peninjauan bahan kandidat near-duplicate &amp; overlap test-train tanpa perubahan data raw (Read-Only)</div>

    <div class="notice">
      <strong>Catatan Integritas:</strong> Seluruh {total_candidates:,} pasangan berstatus <code>unresolved</code>.
      Tidak ada pemindahan, penghapusan, penggantian label, split, maupun pelatihan yang dilakukan.
      Gambar dibuka langsung dari direktori dataset secara lokal (tanpa CDN).
    </div>

    <div class="stats-grid">
      <div class="stat-card">
        <div class="stat-num">{coverage['matching_crosslabel_pairs']:,}</div>
        <div class="stat-label">Kandidat Near Lintas Label</div>
      </div>
      <div class="stat-card">
        <div class="stat-num">{exact_count}</div>
        <div class="stat-label">Pasangan Overlap Test-Train (Byte-Identik)</div>
      </div>
      <div class="stat-card">
        <div class="stat-num">{len(coverage['label_pairs'])}</div>
        <div class="stat-label">Kategori Pasangan Label</div>
      </div>
      <div class="stat-card">
        <div class="stat-num">{num_pages:,}</div>
        <div class="stat-label">Halaman Statis ({page_size} kasus/halaman)</div>
      </div>
    </div>

    <div class="section-card">
      <h3 style="margin-top:0;">Navigasi Filter Berdasarkan Tipe Pasangan</h3>
      <div style="display:flex;gap:10px;flex-wrap:wrap;">
        {type_links_html}
      </div>
    </div>

    <div class="section-card">
      <h3 style="margin-top:0;">Navigasi Filter Berdasarkan Kategori Pasangan Label ({len(label_pair_counts)} Kategori)</h3>
      <label for="label-filter">Cari pasangan label</label>
      <input id="label-filter" type="search" placeholder="Contoh: R / U" style="display:block;max-width:100%;padding:8px;margin:8px 0;">
      <div class="filter-table-wrap">
        <table>
          <thead>
            <tr><th>Pasangan Label</th><th>Jumlah Kasus</th><th>Tautan Halaman Awal</th></tr>
          </thead>
          <tbody id="label-pair-rows">
            {"".join(label_pairs_rows)}
          </tbody>
        </table>
      </div>
    </div>

    <div class="section-card">
      <h3 style="margin-top:0;">Indeks Lengkap Seluruh Halaman Statis</h3>
      <div class="pages-links">
        {" ".join(f'<a href="pages/page_{i:04d}.html">Hal {i}</a>' for i in range(1, num_pages + 1))}
      </div>
    </div>

    <div class="section-card">
      <h2>Pratinjau Sampel Awal (20 Pasangan Pertama)</h2>
      <p style="color:var(--muted);font-size:14px;">Buka halaman statis di atas untuk navigasi lengkap seluruh {total_candidates:,} kasus.</p>
      <div id="preview-container"></div>
    </div>
  </div>

  <script>
    document.getElementById('label-filter').addEventListener('input', event => {{
      const query = event.target.value.trim().toLowerCase();
      document.querySelectorAll('#label-pair-rows tr').forEach(row => {{ row.hidden = !row.textContent.toLowerCase().includes(query); }});
    }});
    const previewData = {preview_json};
    const escapeText = value => String(value).replace(/[&<>"']/g, char => ({{'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}})[char]);
    const container = document.getElementById('preview-container');
    previewData.forEach(item => {{
      const div = document.createElement('div');
      div.className = 'pair-card';
      const badgeClass = item.type === 'exact_test_train_overlap' ? 'badge-exact' : 'badge-near';
      div.innerHTML = `
        <div class="pair-images">
          <div class="img-box">
            <a href="${{item.pa}}" target="_blank">
              <img src="${{item.pa}}" loading="lazy" alt="${{escapeText(item.na)}}">
            </a>
            <div><strong>${{escapeText(item.la)}}</strong> (${{escapeText(item.sa)}})</div>
            <code>${{escapeText(item.na)}}</code>
          </div>
          <div class="img-box">
            <a href="${{item.pb}}" target="_blank">
              <img src="${{item.pb}}" loading="lazy" alt="${{escapeText(item.nb)}}">
            </a>
            <div><strong>${{escapeText(item.lb)}}</strong> (${{escapeText(item.sb)}})</div>
            <code>${{escapeText(item.nb)}}</code>
          </div>
        </div>
        <div class="pair-info">
          <div><span class="badge ${{badgeClass}}">${{item.type}}</span> <span class="badge badge-unresolved">${{item.dec}}</span></div>
          <div style="margin-top:6px;"><strong>Pasangan Label:</strong> ${{escapeText(item.pair)}}</div>
          <div><strong>Metrik:</strong> Hamming ${{item.dist}}, RGBA MAE ${{item.mae}}</div>
          <div style="color:var(--muted);font-size:12px;margin-top:4px;">ID: ${{item.id.substring(0, 16)}}...</div>
        </div>
      `;
      container.appendChild(div);
    }});
  </script>
</body>
</html>
"""
    with index_html_path.open("x", encoding="utf-8") as stream:
        stream.write(index_content.replace("</style>", RESPONSIVE_CSS + "</style>"))

    for page_idx in range(num_pages):
        start_idx = page_idx * page_size
        end_idx = min(start_idx + page_size, total_candidates)
        page_candidates = candidates[start_idx:end_idx]
        current_page_num = page_idx + 1

        prev_link = f'<a href="page_{page_idx:04d}.html">&larr; Halaman Sebelumnya</a>' if page_idx > 0 else '<span>&larr; Halaman Sebelumnya</span>'
        next_link = f'<a href="page_{current_page_num + 1:04d}.html">Halaman Selanjutnya &rarr;</a>' if current_page_num < num_pages else '<span>Halaman Selanjutnya &rarr;</span>'

        items_html = []
        for c in page_candidates:
            pa_url = compute_relative_url(pages_dir, dataset_root / c.path_a)
            pb_url = compute_relative_url(pages_dir, dataset_root / c.path_b)
            na = html.escape(Path(c.path_a).name)
            nb = html.escape(Path(c.path_b).name)
            la = html.escape(c.label_a)
            lb = html.escape(c.label_b)
            sa = html.escape(c.source_a)
            sb = html.escape(c.source_b)
            pair_type = html.escape(c.pair_type)
            badge_class = "badge-exact" if c.pair_type == "exact_test_train_overlap" else "badge-near"
            dec = html.escape(c.decision)
            prop = html.escape(c.proposed_action)
            rat = html.escape(c.rationale)
            anchor_id = f"case_{c.pair_id}"

            items_html.append(f"""
    <div class="pair-card" id="{anchor_id}">
      <div class="pair-images">
        <div class="img-box">
          <a href="{pa_url}" target="_blank" title="Klik untuk membuka gambar asli 200x200">
            <img src="{pa_url}" loading="lazy" width="140" height="140" alt="{na}">
          </a>
          <div><strong>{la}</strong> ({sa})</div>
          <code>{na}</code>
        </div>
        <div class="img-box">
          <a href="{pb_url}" target="_blank" title="Klik untuk membuka gambar asli 200x200">
            <img src="{pb_url}" loading="lazy" width="140" height="140" alt="{nb}">
          </a>
          <div><strong>{lb}</strong> ({sb})</div>
          <code>{nb}</code>
        </div>
      </div>
      <div class="pair-info">
        <div>
          <span class="badge {badge_class}">{pair_type}</span>
          <span class="badge badge-unresolved">{dec}</span>
        </div>
        <div style="margin-top:6px;"><strong>Pasangan Label:</strong> {html.escape(c.label_pair)}</div>
        <div><strong>Metrik Kemiripan:</strong> Hamming = {c.distance}, RGBA MAE = {c.thumbnail_mae:.3f}</div>
        <div><strong>Tindakan yang Diusulkan:</strong> <code>{prop}</code></div>
        <div style="font-size:13px;color:#334155;margin-top:4px;"><strong>Alasan:</strong> {rat}</div>
        <div style="color:#64748b;font-size:11px;margin-top:6px;">ID: <code>{c.pair_id}</code></div>
      </div>
    </div>
""")

        page_content = f"""<!doctype html>
<html lang="id">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Galeri Peninjauan - Halaman {current_page_num} dari {num_pages}</title>
  <style>
    body {{
      font-family: system-ui, -apple-system, sans-serif;
      margin: 0;
      padding: 24px;
      background: #f8fafc;
      color: #0f172a;
      line-height: 1.5;
    }}
    .container {{ max-width: 1100px; margin: 0 auto; }}
    .header {{
      display: flex;
      justify-content: space-between;
      align-items: center;
      margin-bottom: 20px;
      flex-wrap: wrap;
      gap: 12px;
    }}
    .nav-bar {{
      display: flex;
      justify-content: space-between;
      margin: 16px 0;
      padding: 10px;
      background: #ffffff;
      border: 1px solid #cbd5e1;
      border-radius: 6px;
    }}
    .nav-bar a {{ color: #0284c7; text-decoration: none; font-weight: 500; }}
    .nav-bar span {{ color: #94a3b8; }}
    .pair-card {{
      background: #ffffff;
      border: 1px solid #cbd5e1;
      border-radius: 8px;
      padding: 16px;
      margin-bottom: 16px;
      display: flex;
      flex-wrap: wrap;
      gap: 20px;
      align-items: center;
    }}
    .pair-images {{ display: flex; gap: 14px; }}
    .img-box {{ text-align: center; font-size: 12px; }}
    .img-box img {{
      width: 140px;
      height: 140px;
      object-fit: cover;
      border: 1px solid #cbd5e1;
      border-radius: 4px;
      display: block;
      margin-bottom: 4px;
    }}
    .pair-info {{ flex: 1; min-width: 280px; font-size: 14px; }}
    .badge {{
      display: inline-block;
      padding: 2px 8px;
      border-radius: 4px;
      font-size: 12px;
      font-weight: 600;
    }}
    .badge-exact {{ background: #fef3c7; color: #92400e; }}
    .badge-near {{ background: #dbeafe; color: #1e40af; }}
    .badge-unresolved {{ background: #f1f5f9; color: #475569; }}
    code {{ background: #f1f5f9; padding: 2px 4px; border-radius: 4px; font-size: 12px; }}
  </style>
</head>
<body>
  <div class="container">
    <div class="header">
      <div>
        <h1 style="font-size:20px;margin:0;">Galeri Pasangan Kandidat: Kasus {start_idx + 1} - {end_idx}</h1>
        <div style="font-size:13px;color:#64748b;">Halaman {current_page_num} dari {num_pages} (Total: {total_candidates:,} kasus)</div>
      </div>
      <div>
        <a href="../index.html" style="color:#0284c7;text-decoration:none;font-weight:bold;">&uarr; Kembali ke Indeks Ringkasan</a>
      </div>
    </div>

    <div class="nav-bar">
      <div>{prev_link}</div>
      <div>Halaman {current_page_num} / {num_pages}</div>
      <div>{next_link}</div>
    </div>

    {"".join(items_html)}

    <div class="nav-bar">
      <div>{prev_link}</div>
      <div>Halaman {current_page_num} / {num_pages}</div>
      <div>{next_link}</div>
    </div>
  </div>
</body>
</html>
"""
        page_file = pages_dir / f"page_{current_page_num:04d}.html"
        with page_file.open("x", encoding="utf-8") as stream:
            stream.write(page_content.replace("</style>", RESPONSIVE_CSS + "</style>"))


def review(
    dataset_root: str | Path,
    audit_dir: str | Path,
    output_dir: str | Path,
    *,
    candidate_cap: int = 2_000_000,
    successors: int = 8,
    hamming_threshold: int = 4,
    mae_threshold: float = 8.0,
    page_size: int = 100,
) -> dict:
    if candidate_cap < 1 or successors < 1 or page_size < 1 or not 0 <= hamming_threshold <= 64 or not 0 <= mae_threshold <= 255:
        raise ValueError("Positive cap, successors and page size required; Hamming 0..64 and MAE 0..255 required")
    raw, audit_path, dest = validate_review_paths(Path(dataset_root), Path(audit_dir), Path(output_dir))

    manifest_file = audit_path / "manifest.csv"
    if not manifest_file.is_file():
        raise FileNotFoundError(f"Manifest not found in audit directory: {manifest_file}")

    manifest_bytes = manifest_file.read_bytes()
    manifest_sha256 = hashlib.sha256(manifest_bytes).hexdigest()

    print("Loading audit manifest...", file=sys.stderr, flush=True)
    records = load_manifest(manifest_file)
    print(f"Loaded {len(records)} records from manifest.", file=sys.stderr, flush=True)

    near_dup_file = audit_path / "near_duplicates.csv"
    near_dup_sha256 = (
        hashlib.sha256(near_dup_file.read_bytes()).hexdigest() if near_dup_file.is_file() else None
    )
    old_crossclass_pairs = load_old_crossclass_pairs(near_dup_file if near_dup_file.is_file() else None)
    print(f"Loaded {len(old_crossclass_pairs)} old cross-class near duplicate pairs.", file=sys.stderr, flush=True)

    print("Deriving exact test-train overlap cases from exact_group...", file=sys.stderr, flush=True)
    exact_candidates = derive_exact_test_train_cases(records)
    print(f"Derived {len(exact_candidates)} exact test-train duplicate cases.", file=sys.stderr, flush=True)

    # Verify raw byte integrity for all exact candidates too
    path_to_rec = {r["relative_path"]: r for r in records}
    exact_records_to_verify = []
    for ec in exact_candidates:
        if ec.path_a in path_to_rec:
            exact_records_to_verify.append(path_to_rec[ec.path_a])
        if ec.path_b in path_to_rec:
            exact_records_to_verify.append(path_to_rec[ec.path_b])
    verify_raw_byte_integrity(raw, exact_records_to_verify)

    print("Reconstructing near-duplicate candidate schedule...", file=sys.stderr, flush=True)
    near_candidates, coverage = find_crosslabel_near_matches(
        raw,
        records,
        old_crossclass_pairs,
        candidate_cap=candidate_cap,
        successors=successors,
        hamming_threshold=hamming_threshold,
        mae_threshold=mae_threshold,
    )
    print(
        f"Near search completed: {coverage['matching_crosslabel_pairs']} cross-label matches across "
        f"{len(coverage['label_pairs'])} label pairs.",
        file=sys.stderr,
        flush=True,
    )

    all_candidates = exact_candidates + near_candidates
    all_candidates.sort(key=lambda c: (c.pair_type != "exact_test_train_overlap", c.label_pair, c.path_a, c.path_b))

    validate_review_paths(raw, audit_path, dest)
    dest.mkdir(parents=True, exist_ok=False)

    candidate_rows = [asdict(c) for c in all_candidates]
    csv_write(dest / "review_candidates.csv", candidate_rows, REVIEW_CANDIDATE_COLUMNS)

    print("Generating paginated static review gallery in Indonesian...", file=sys.stderr, flush=True)
    build_paginated_gallery(raw, dest, all_candidates, coverage, len(exact_candidates), page_size=page_size)

    # Recheck read source hashes after artifact generation
    read_paths = {c.path_a for c in all_candidates} | {c.path_b for c in all_candidates}
    verify_raw_byte_integrity(raw, [path_to_rec[path] for path in sorted(read_paths)])

    summary = {
        "schema_version": 1,
        "status": "complete",
        "environment": {
            "interpreter": sys.executable,
            "python_version": sys.version,
            "platform": sys.platform,
            "system": platform.platform(),
            "numpy_version": np.__version__,
            "pillow_version": Image.__version__,
        },
        "inputs": {
            "dataset_root": str(raw),
            "audit_dir": str(audit_path),
            "manifest_file": "manifest.csv",
            "manifest_sha256": manifest_sha256,
            "manifest_records": len(records),
            "near_duplicates_file": "near_duplicates.csv" if near_dup_file.is_file() else None,
            "near_duplicates_sha256": near_dup_sha256,
        },
        "output_dir": str(dest),
        "exact_test_train_pairs": len(exact_candidates),
        "coverage": coverage,
        "total_review_candidates": len(all_candidates),
        "parameters": dict(candidate_cap=candidate_cap, successors=successors, hamming_threshold=hamming_threshold, mae_threshold=mae_threshold, page_size=page_size),
        "argv": sys.argv,
        "post_generation_candidate_sources_rechecked": len(read_paths),
        "review_vocabulary": {
            "unresolved": "Belum diputuskan; status awal seluruh kandidat.",
            "keep_source_labels": "Reviewer menilai kedua label sumber layak dipertahankan.",
            "suspected_mislabel": "Dugaan salah label, belum menjadi perintah relabel.",
            "needs_expert_review": "Gambar ambigu, detail tidak cukup, atau reviewer tidak sepakat.",
            "confirmed_related_samples": "Reviewer menemukan hubungan visual untuk dipertimbangkan pada split nanti.",
            "confirmed_exact_overlap": "Bukti byte-identik, terpisah dari keputusan semantik.",
            "do_not_use_as_independent_test": "Usulan untuk 28 salinan supplied_test; belum disetujui, belum ada eksklusi diterapkan.",
        },
        "preservation_evidence": (
            "Strict image bytechecks against manifest byte_sha256 passed for every source read during review "
            "(both near-duplicate candidates and exact test-train duplicate pairs). "
            "Point-in-time read checks cannot detect concurrent changes or subsequent modifications; "
            "parent performs full raw snapshot before and after independently."
        ),
    }

    with (dest / "summary.json").open("x", encoding="utf-8") as stream:
        json.dump(summary, stream, ensure_ascii=True, indent=2)

    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Read-only dataset review preparation: reconstructs bounded near-duplicate schedule without output truncation and links test-train exact duplicates."
    )
    parser.add_argument("--dataset-root", required=True, type=Path, help="Path to raw dataset directory")
    parser.add_argument("--audit", required=True, type=Path, help="Path to inspection/audit directory containing manifest.csv")
    parser.add_argument("--output", required=True, type=Path, help="Path to output directory for review artifacts")
    parser.add_argument("--candidate-cap", type=int, default=2_000_000, help="Global cap on unique scheduled pairs")
    parser.add_argument("--successors", type=int, default=8, help="Number of bucket successors to check")
    parser.add_argument("--hamming-threshold", type=int, default=4, help="Maximum dHash Hamming distance")
    parser.add_argument("--mae-threshold", type=float, default=8.0, help="Maximum 16x16 RGBA thumbnail MAE")
    parser.add_argument("--page-size", type=int, default=100, help="Number of candidate pairs per static HTML page")

    args = parser.parse_args(argv)
    try:
        result = review(
            args.dataset_root,
            args.audit,
            args.output,
            candidate_cap=args.candidate_cap,
            successors=args.successors,
            hamming_threshold=args.hamming_threshold,
            mae_threshold=args.mae_threshold,
            page_size=args.page_size,
        )
        print(
            f"Review preparation complete. Total candidates: {result['total_review_candidates']}. Exit 0",
            file=sys.stderr,
            flush=True,
        )
        return 0
    except (OSError, ValueError, MemoryError) as exc:
        print(f"Review preparation refused or failed: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
