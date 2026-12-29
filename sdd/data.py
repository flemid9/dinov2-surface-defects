import argparse
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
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


def audit(samples, problems, extra_copies=(), independent_labels=None):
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
    empty_positives = None
    if independent_labels is not None:
        by_key = {s.key: s for s in samples}
        if not isinstance(independent_labels, dict):
            raise ValueError("Reference labels must be a JSON object keyed by split/filename.png")
        for key, label in independent_labels.items():
            if key not in by_key or label not in ("GOOD", "BAD"):
                raise ValueError(f"Unknown image or invalid reference label: {key}")
        empty_positives = sorted(key for key, label in independent_labels.items()
                                 if label == "BAD" and not by_key[key].label)
        problems = [*problems, *(f"{key}: reference BAD with empty mask" for key in empty_positives)]
    return {"splits": counts, "problems": problems, "duplicate_hashes": duplicates,
            "excluded_package_copies": list(extra_copies), "empty_masks_on_reference_positives": empty_positives,
            "independent_reference_count": len(independent_labels) if independent_labels is not None else 0,
            "empty_positive_check": "Without independent per-image labels, official positive counts only check for a net discrepancy."}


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
        result = audit(*catalog(args.data), independent_labels=labels)
        save_json(args.report, result)
        print(args.report)
        if result["problems"]:
            raise SystemExit("Data audit found problems; see report.")


if __name__ == "__main__":
    main()
