from datetime import datetime
import json


def validate(row, sample):
    if not isinstance(row, dict):
        raise ValueError("Annotation must be a JSON object")
    if sample.split != "train" or row.get("image") != sample.key or row.get("sha256") != sample.sha256:
        raise ValueError("Annotation must match a training image and its SHA-256")
    if not isinstance(row.get("annotator"), str) or not row["annotator"].strip():
        raise ValueError("Annotator is required")
    try:
        timestamp = datetime.fromisoformat(row.get("timestamp", ""))
    except (TypeError, ValueError) as error:
        raise ValueError("Timestamp must be ISO 8601 with a timezone") from error
    if timestamp.utcoffset() is None:
        raise ValueError("Timestamp must include a timezone")
    label, box = row.get("label"), row.get("box")
    note = row.get("note", "")
    if not isinstance(note, str) or label not in (None, "GOOD", "BAD") or (label is None and not note.strip()):
        raise ValueError("Supply a note, GOOD, or BAD")
    if label == "BAD" and not sample.label and box is None:
        raise ValueError("Changing GOOD to BAD requires a defect box")
    if box is not None:
        if label != "BAD" or not isinstance(box, list) or len(box) != 4 or any(type(v) is not int for v in box):
            raise ValueError("A box requires BAD and four integer coordinates")
        x, y, w, h = box
        width, height = sample.size
        if x < 0 or y < 0 or w < 1 or h < 1 or x + w > width or y + h > height:
            raise ValueError("Defect box is outside the original image")


def load(path, samples):
    train = {s.key: s for s in samples if s.split == "train"}
    heldout = {s.sha256 for s in samples if s.split == "test"}
    corrections = {}
    with path.open(encoding="utf-8") as handle:
        for line_num, line in enumerate(handle, 1):
            try:
                row = json.loads(line)
                sample = train.get(row.get("image")) if isinstance(row, dict) else None
                if sample is None or sample.sha256 in heldout:
                    raise ValueError("Not a training-only image")
                validate(row, sample)
                if row.get("label") is not None:
                    corrections[sample.key] = row
            except ValueError as error:
                raise ValueError(f"{path}:{line_num}: {error}") from error
    return corrections
