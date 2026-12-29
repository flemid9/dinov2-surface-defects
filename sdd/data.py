import argparse
from dataclasses import dataclass
import hashlib
import io
import json
import os
from pathlib import Path
import pickle
import re
import shutil
from urllib.request import urlopen
from zipfile import ZipFile
from zlib import crc32

import numpy as np
from PIL import Image

URL = "https://data.vicos.si/datasets/KSDD/KolektorSDD2.zip"
ARCHIVE_SHA256 = "edcdb486809b24f1d17b785e30c52fafc5999554dd5fe18ddf77b61ceb6f36a8"
OFFICIAL = {"train": (2331, 246), "test": (1004, 110)}


@dataclass(frozen=True)
class Sample:
    split: str
    image: Path
    mask: Path
    sha256: str
    size: tuple[int, int]
    label: bool

    @property
    def key(self):
        return f"{self.split}/{self.image.name}"


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def catalog(root):
    samples, problems, extra_copies = [], [], []
    for split in OFFICIAL:
        folder = root / split
        if not folder.is_dir():
            raise FileNotFoundError(f"Missing official split: {folder}")
        images, masks = {}, {}
        for path in sorted(folder.glob("*.png")):
            match = re.fullmatch(r"(\d+)(_GT)?", path.stem)
            if match:
                (masks if match[2] else images)[match[1]] = path
                continue
            copy = re.fullmatch(r"(\d+(?:_GT)?) \(copy\)", path.stem)
            canonical = folder / f"{copy[1]}.png" if copy else None
            sha = digest(path)
            if canonical and canonical.is_file() and sha == digest(canonical):
                extra_copies.append({"copy": f"{split}/{path.name}", "canonical": f"{split}/{canonical.name}",
                                     "sha256": sha})
            else:
                problems.append(f"{split}/{path.name}: unexpected filename or nonidentical copy")
        for stem in sorted(images.keys() ^ masks.keys()):
            problems.append(f"{split}/{stem}: image or mask missing")
        for stem, path in images.items():
            if stem not in masks:
                continue
            with Image.open(path) as image, Image.open(masks[stem]) as mask:
                if image.size != mask.size:
                    problems.append(f"{split}/{stem}: image {image.size} != mask {mask.size}")
                counts = mask.convert("L").histogram()
                if any(counts[1:255]):
                    problems.append(f"{split}/{stem}: mask has nonbinary pixels")
                samples.append(Sample(split, path, masks[stem], digest(path), image.size, bool(counts[255])))
    return samples, problems, extra_copies


def audit(samples, problems, extra_copies=(), independent_labels=None, reference_source=None, reference_notes=()):
    by_hash = {}
    for sample in samples:
        by_hash.setdefault(sample.sha256, []).append(sample)
    duplicates = [
        {"sha256": sha, "files": [s.key for s in group],
         "cross_split": len({s.split for s in group}) > 1,
         "label_conflict": len({s.label for s in group}) > 1}
        for sha, group in by_hash.items() if len(group) > 1
    ]
    counts = {}
    for split, (total, positives) in OFFICIAL.items():
        subset = [s for s in samples if s.split == split]
        found = sum(s.label for s in subset)
        counts[split] = {
            "images": len(subset), "positive": found, "negative": len(subset) - found,
            "empty_masks": len(subset) - found, "expected_positive": positives,
            "unaccounted_positives": max(0, positives - found),
        }
        if (len(subset), found) != (total, positives):
            problems = [*problems, f"{split}: official totals {(total, positives)} != observed {(len(subset), found)}"]
    empty_positives = mask_on_negatives = None
    checked = 0
    if independent_labels is not None:
        by_key = {s.key: s for s in samples}
        if not isinstance(independent_labels, dict):
            raise ValueError("Reference labels must be a JSON object keyed by split/filename.png")
        for key, label in independent_labels.items():
            if label not in ("GOOD", "BAD"):
                raise ValueError(f"Invalid reference label for {key}: {label!r}")
            if key not in by_key:
                problems = [*problems, f"{key}: reference label for an image that is not in the dataset"]
        known = {k: v for k, v in independent_labels.items() if k in by_key}
        checked = len(known)
        empty_positives = sorted(k for k, v in known.items() if v == "BAD" and not by_key[k].label)
        mask_on_negatives = sorted(k for k, v in known.items() if v == "GOOD" and by_key[k].label)
        problems = [*problems, *(f"{k}: reference BAD but mask is empty" for k in empty_positives),
                    *(f"{k}: reference GOOD but mask is non-empty" for k in mask_on_negatives)]
    problems = [*problems, *reference_notes]
    return {"splits": counts, "problems": problems, "duplicate_hashes": duplicates,
            "excluded_package_copies": list(extra_copies),
            "reference_labels": {
                "source": reference_source, "images_checked": checked,
                "reference_positive": sum(v == "BAD" for v in (independent_labels or {}).values()),
                "empty_masks_on_reference_positives": empty_positives,
                "nonempty_masks_on_reference_negatives": mask_on_negatives,
            },
            "empty_positive_check": "Per-image check against independent references where available; "
                                    "images without a reference are covered only by the official per-split positive counts."}


class _PlainUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        raise pickle.UnpicklingError(f"Refusing to load {module}.{name} from a split file")


def official_references(root, samples):
    """Per-image GOOD/BAD references from the release's weak-supervision split file.

    In split_weakly_0.pyb every training image is listed as (id, has_pixel_labels); with zero
    segmented positives, exactly the defective training images are flagged False. This is
    independent of the mask pixels, so it can expose positives whose masks are empty. The test
    list carries no class information (every entry is True).
    """
    path = root / "split_weakly_0.pyb"
    if not path.is_file():
        return None, [f"{path.name} not found; per-image reference check skipped"]
    loaded = _PlainUnpickler(io.BytesIO(path.read_bytes())).load()
    if not (isinstance(loaded, (list, tuple)) and len(loaded) == 2 and all(
            isinstance(e, (list, tuple)) and len(e) == 2 and isinstance(e[0], int) and isinstance(e[1], bool)
            for part in loaded for e in part)):
        raise ValueError(f"Unexpected structure in {path}")
    notes = []
    for split, part in zip(OFFICIAL, loaded):
        listed = {i for i, _ in part}
        found = {int(s.image.stem) for s in samples if s.split == split}
        if listed != found:
            notes.append(f"{split}: {path.name} lists {len(listed - found)} missing and omits {len(found - listed)} images")
    references = {f"train/{i}.png": "GOOD" if segmented else "BAD" for i, segmented in loaded[0]}
    return references, notes


def save_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def read_rgb(path, size=None):
    with Image.open(path) as image:
        image = image.convert("RGB")
        return image.resize(size, Image.Resampling.BICUBIC) if size else image


def coverage(sample, width, height, correction=None):
    with Image.open(sample.mask) as mask:
        mask = mask.convert("L")
    if correction:
        if correction["label"] == "GOOD":
            mask = Image.new("L", sample.size)
        elif "box" in correction:
            mask = Image.new("L", sample.size)
            x, y, w, h = correction["box"]
            mask.paste(255, (x, y, x + w, y + h))
    resized = mask.convert("F").resize((width, height), Image.Resampling.BOX)
    pixels = np.asarray(resized) / 255
    return pixels.reshape(height // 14, 14, width // 14, 14).mean(axis=(1, 3))


def download(data):
    data.mkdir(parents=True, exist_ok=True)
    archive = data / "KolektorSDD2.zip"
    if not archive.exists():
        partial = archive.with_suffix(".zip.part")
        with urlopen(URL, timeout=120) as response, partial.open("wb") as target:
            shutil.copyfileobj(response, target)
        if digest(partial) != ARCHIVE_SHA256:
            raise ValueError(f"Dataset archive checksum differs from the expected release: {partial}")
        partial.replace(archive)
    if digest(archive) != ARCHIVE_SHA256:
        raise ValueError(f"Dataset archive checksum differs from the expected release: {archive}")
    with ZipFile(archive) as source:
        for entry in source.infolist():
            target = (data / entry.filename).resolve()
            if not target.is_relative_to(data.resolve()):
                raise ValueError(f"Unsafe archive path: {entry.filename}")
            if entry.is_dir():
                target.mkdir(parents=True, exist_ok=True)
                continue
            if target.is_file() and target.stat().st_size == entry.file_size:
                if crc32(target.read_bytes()) == entry.CRC:
                    continue
            target.parent.mkdir(parents=True, exist_ok=True)
            partial = target.with_suffix(f"{target.suffix}.{os.getpid()}.part")
            try:
                with source.open(entry) as src, partial.open("wb") as dest:
                    shutil.copyfileobj(src, dest)
                partial.replace(target)
            finally:
                partial.unlink(missing_ok=True)
    print(f"Dataset ready: {data}")


def run_audit(root, extra_labels=None):
    samples, problems, copies = catalog(root)
    references, notes = official_references(root, samples)
    sources = ["split_weakly_0.pyb (train)"] if references is not None else []
    if extra_labels:
        references = {**(references or {}), **extra_labels}
        sources.append("user-supplied --labels")
    report = audit(samples, problems, copies, references, " + ".join(sources) or None, notes)
    return samples, report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("download", "audit"))
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--report", type=Path, default=Path("runs/data-quality.json"))
    parser.add_argument("--labels", type=Path, help="Optional independent JSON mapping of split/image.png to GOOD or BAD")
    args = parser.parse_args()
    if args.action == "download":
        download(args.data)
    else:
        labels = json.loads(args.labels.read_text(encoding="utf-8")) if args.labels else None
        if args.labels and not isinstance(labels, dict):
            parser.error("--labels must contain a JSON object")
        result = run_audit(args.data, labels)[1]
        save_json(args.report, result)
        print(args.report)
        if result["problems"]:
            raise SystemExit("Data audit found problems; see report.")


if __name__ == "__main__":
    main()
