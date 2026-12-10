from __future__ import annotations

import re
import zipfile
from collections import Counter
from pathlib import Path

from src.v3.common import CLASS_NAMES, LETTER_IDS

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp"}
LETTERS = {CLASS_NAMES[i] for i in LETTER_IDS}
_NAME_PREFIX = re.compile(r"^([A-Za-z])(?:[_\-\s]?\d+)?$")


def _letter_for(path: Path, root: Path) -> str | None:
    for part in (*reversed(path.relative_to(root).parent.parts), path.stem):
        match = _NAME_PREFIX.match(part)
        if match and match.group(1).upper() in LETTERS:
            return match.group(1).upper()
    return None


_SIGNER = re.compile(r"^(P\d+)_")


def signer_of(path: str) -> str:
    match = _SIGNER.match(Path(path).name)
    return match.group(1) if match else "unknown"


def locate_asl_hg(data_root: Path, scratch: Path) -> Path | None:
    """Folder holding ASL-HG images: an extracted directory, or the zip extracted into `scratch`."""
    base = data_root / "archive" / "external" / "asl_hg"
    if not base.exists():
        return None
    zips = sorted(base.rglob("ASL_Raw_Images.zip"))
    has_images = any(p.suffix.lower() in IMAGE_SUFFIXES for p in base.rglob("*") if p.is_file())
    if has_images:
        return base
    if not zips:
        return None
    target = scratch / "asl_hg_raw"
    if not target.exists():
        with zipfile.ZipFile(zips[0]) as zf:
            names = zf.namelist()
            print(f"ASL-HG zip layout sample ({len(names)} members): {names[:8]}")
            zf.extractall(target)
    return target


def list_asl_hg(root: Path) -> tuple[list[tuple[str, int]], Counter]:
    """(path, class_id) for the 24 shared letters; Counter of top-level folder names that were not matched."""
    items, unmatched = [], Counter()
    for path in sorted(root.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in IMAGE_SUFFIXES:
            continue
        letter = _letter_for(path, root)
        if letter is None:
            unmatched[path.relative_to(root).parts[0]] += 1
        else:
            items.append((str(path), CLASS_NAMES.index(letter)))
    return items, unmatched
